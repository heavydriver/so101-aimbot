"""Threaded perception / mouse-control pipeline.

A perception thread grabs frames as fast as it can. For each frame it first
publishes a cheap "is the crosshair on purple" check, then the full target
detection. A control thread consumes only frames captured after the arm last
stopped moving: an on-target frame is clicked immediately, anything else is
planned and moved toward. The click press and every settled move wake the
perception thread so the next frame is grabbed right away.
"""

from __future__ import annotations

import dataclasses
import math
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Protocol

import cv2
import numpy as np
from numpy.typing import NDArray


from so101_aimbot.config import load_config
from so101_aimbot.eval.session import SessionInfo
from so101_aimbot.control.arm import ArmController
from so101_aimbot.control.mouse import MouseController
from so101_aimbot.perception.detect import (
    center_cursor,
    center_on_target,
    detect_cursor,
    detect_targets,
)
from so101_aimbot.perception.preprocess import find_game_corners, warp_game_region
from so101_aimbot.perception.select import select_nearest_target
from so101_aimbot.planning.calibrate import pixel_delta_to_mouse_mm
from so101_aimbot.types import (
    CursorState,
    FrameBundle,
    MouseCommand,
    PerceptionResult,
    Target,
    Snapshot
)

CLICK_TOLERANCE_MM = 2.0


class FrameSource(Protocol):
    def read_latest(self, *, drain: int = ...) -> NDArray[np.uint8]: ...

    def release(self) -> None: ...


@dataclass(slots=True)
class PipelineStep:
    """Everything produced from one camera frame."""

    frames: FrameBundle
    perception: PerceptionResult
    command: MouseCommand | None


@dataclass(slots=True)
class RunStats:
    """Counters and timing totals the control thread reports on exit."""

    started_at: float = dataclasses.field(default_factory=time.perf_counter)
    clicks: int = 0
    center_clicks: int = 0
    moves: int = 0
    suspect_misclicks: int = 0
    latency_s: float = 0.0
    traj_s: float = 0.0
    settle_s: float = 0.0

    def summary(self) -> str:
        elapsed = time.perf_counter() - self.started_at
        moves = max(self.moves, 1)
        return (
            f"[stats] {elapsed:.1f}s  clicks={self.clicks} "
            f"({self.clicks / max(elapsed, 1e-9):.2f}/s, center={self.center_clicks}, "
            f"suspect misses={self.suspect_misclicks})  "
            f"moves={self.moves} ({self.moves / max(self.clicks, 1):.2f}/click)  "
            f"avg per move: frame age={1e3 * self.latency_s / moves:.0f}ms "
            f"traj={1e3 * self.traj_s / moves:.0f}ms "
            f"settle={1e3 * self.settle_s / moves:.0f}ms"
        )


class SharedState:
    """Latest snapshot plus the timing marks both workers coordinate on."""

    def __init__(self, session_info: SessionInfo | None = None) -> None:
        self.session_info = session_info
        self._cond = threading.Condition()
        self._latest: Snapshot | None = None
        self.kick = threading.Event()
        self.stop = threading.Event()
        self.motion_done_at = 0.0
        self.last_click_at = -math.inf
        self.error: BaseException | None = None

    def publish(self, snapshot: Snapshot) -> None:
        with self._cond:
            new_seq = not self.self._latest is None or not self._latest.seq == snapshot.seq
            self._latest = snapshot
            self.session_info.snapshots.append[self._latest]
            self._cond.notify_all()

    def latest(self) -> Snapshot | None:
        with self._cond:
            return self._latest

    def wait_for(
        self,
        *,
        after: float,
        min_seq: int = 0,
        full: bool = False,
        timeout: float | None = None,
    ) -> Snapshot | None:
        """Block until a snapshot captured at or after ``after`` is available.

        Returns None on stop or timeout.
        """
        deadline = None if timeout is None else time.perf_counter() + timeout
        with self._cond:
            while not self.stop.is_set():
                snap = self._latest
                if (
                    snap is not None
                    and snap.captured_at >= after
                    and snap.seq >= min_seq
                    and (not full or snap.perception is not None)
                ):
                    return snap
                wait_s = 0.1
                if deadline is not None:
                    remaining = deadline - time.perf_counter()
                    if remaining <= 0.0:
                        return None
                    wait_s = min(wait_s, remaining)
                self._cond.wait(wait_s)
        return None

    def fail(self, error: BaseException) -> None:
        if self.error is None:
            self.error = error
        self.stop.set()
        self.kick.set()
        with self._cond:
            self._cond.notify_all()


class Pipeline:
    """Perceive targets and drive the mouse toward them.

    ``start`` runs perception and control on separate threads. ``run_once``
    is the synchronous one-frame helper used by tests and offline scripts.
    """

    def __init__(
        self,
        session_info: SessionInfo,
        arm: ArmController | None = None,
        mouse: MouseController | None = None,
        *,
        perception_config: dict[str, Any],
        robot_config: dict[str, Any] | None = None,
        mouse_config: dict[str, Any] | None = None,
        actuate: bool = False,
    ) -> None:
        self.session_info = session_info
        self.perception_config = perception_config
        self.robot_config = robot_config
        self.mouse_config = mouse_config
        self.mouse = mouse
        if self.mouse is None and arm is not None:
            self.mouse = MouseController(arm, robot_config=self.robot_config, mouse_config=self.mouse_config)

        self.actuate = bool(actuate)
        if self.actuate and self.mouse is None:
            raise ValueError("actuate=True requires a mouse controller or arm")

        self._corners: NDArray[np.float32] | None = None
        self.shared = SharedState(session_info=session_info)
        self._threads: list[threading.Thread] = []

    # ------------------------------------------------------------------ perception

    def perceive(self, frame: NDArray[np.uint8]) -> tuple[FrameBundle, PerceptionResult]:
        """Detect targets, locate the cursor, then choose the nearest target."""
        warp = bool(self.perception_config.get("perspective_warp", True))
        warped: NDArray[np.uint8] | None = None
        work = frame
        if warp:
            if self._corners is None:
                self._corners = find_game_corners(frame, config=self.perception_config)
            if self._corners is not None:
                size = (
                    int(self.perception_config.get("warp_width", 960)),
                    int(self.perception_config.get("warp_height", 540)),
                )
                warped = warp_game_region(frame, self._corners, size=size)
                work = warped

        cfg = self.perception_config
        scale = float(cfg.get("detect_scale", 1.0))
        small = work
        if 0.0 < scale < 1.0:
            small = cv2.resize(work, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        sx = work.shape[1] / small.shape[1]
        sy = work.shape[0] / small.shape[0]
        
        cursor: CursorState | None
        if cfg.get("cursor_mode", "detect") == "center":
            cursor = center_cursor(work, config=cfg)
        else:
            cursor = detect_cursor(small, config=cfg)
            if cursor is not None:
                cursor = CursorState(x=cursor.x * sx, y=cursor.y * sy)
        
        #targets
        offset_x = float(cfg.get("target_offset_x", 0.0))
        offset_y = float(cfg.get("target_offset_y", 0.0))
        
        fov = float(self.mouse_config.get("in_game_fov", 80))
        pixel_theta_x_ratio = fov / work.shape[1] 
        pixel_theta_y_ratio = pixel_theta_x_ratio #assume degree movements are based on horizontal FOV for now
        
        targets = [
            Target(
                x=t.x * sx + offset_x,
                y=t.y * sy + offset_y,
                theta_x= ((t.x * sx + offset_x) - cursor.x) * pixel_theta_x_ratio,
                theta_y= ((t.y * sy + offset_y) - cursor.y) * pixel_theta_y_ratio,
                confidence=t.confidence,
                radius_px=t.radius_px * sy,
            )
            for t in detect_targets(small, config=cfg)
        ]


        selected = select_nearest_target(targets, cursor)

        return (
            FrameBundle(raw=frame, warped=warped),
            PerceptionResult(targets=targets, cursor=cursor, selected=selected),
        )

    def quick_on_target(self, frame: NDArray[np.uint8]) -> bool:
        """Cheap center-patch check; only valid when the cursor is the center."""
        if self.perception_config.get("cursor_mode", "detect") != "center":
            return False
        if bool(self.perception_config.get("perspective_warp", True)):
            return False
        return center_on_target(frame, config=self.perception_config)

    # ------------------------------------------------------------------ planning

    def plan_perception(self, perception: PerceptionResult) -> MouseCommand | None:
        """Convert target-minus-cursor pixels into mouse-pad millimetres."""
        command = self.plan_mouse_command(perception.cursor, perception.selected)
        if command is not None and (
            abs(command.dx) <= CLICK_TOLERANCE_MM and abs(command.dy) <= CLICK_TOLERANCE_MM
        ):
            command.click = True
        return command

    def plan(self, frame: NDArray[np.uint8]) -> MouseCommand | None:
        """Plan from a frame without moving the robot."""
        _, perception = self.perceive(frame)
        self.shared.latest()
        return self.plan_perception(perception)

    def plan_mouse_command(
        self,
        cursor: CursorState | None,
        target: Target | None,
    ) -> MouseCommand | None:
        """Move toward `target`; click only when the observed cursor is inside it."""
        if cursor is None or target is None:
            return None
        
        dpi =  int(self.mouse_config.get("cursor_dpi", 800))
        dpmm = dpi / 25.4 
        degree_per_mouse_count = float(self.mouse_config.get("in_game_degree_per_mouse_count", 0.033))
        
        dx_mm = target.theta_x / degree_per_mouse_count / dpmm
        dy_mm = target.theta_y / degree_per_mouse_count / dpmm
        
        dx_px = target.x - cursor.x
        dy_px = target.y - cursor.y
        # dx_mm, dy_mm = pixel_delta_to_mouse_mm(dx_px, dy_px)
        
        cursor_is_inside = math.hypot(dx_px, dy_px) <= target.radius_px
        return MouseCommand(dx=dx_mm, dy=dy_mm, click=cursor_is_inside)

    # ------------------------------------------------------------------ control

    def execute(
        self,
        command: MouseCommand,
        *,
        on_pressed: Callable[[], None] | None = None,
    ) -> None:
        command.executed_at = time.perf_counter();
        self.shared.latest().commands.append(command)
        """Move, wait for the controller to settle, and then click."""
        if not self.actuate:
            return


        if self.mouse is None:
            raise RuntimeError("No mouse controller is configured")


        # MouseCommand is already expressed in the controller's pad axes.
        # move_xy_mm is synchronous and waits for the arm to settle.
        if abs(command.dx) > 1e-9 or abs(command.dy) > 1e-9:
            self.mouse.move_xy_mm(-command.dy, -command.dx)


        if self.mouse_config.get("virtual_click", False):
            return

        # This is deliberately after the blocking move.
        if command.click:
            self.mouse.click(on_pressed=on_pressed)


    def run_once(self, frame: NDArray[np.uint8]) -> PipelineStep:
        """Process and, when enabled, execute one target from one frame."""
        frames, perception = self.perceive(frame)
        command = self.plan_perception(perception)
        if command is not None:
            self.execute(command)

        return PipelineStep(frames=frames, perception=perception, command=command)

    def tick(self, frame: NDArray[np.uint8]) -> MouseCommand | None:
        """Compatibility wrapper returning only the generated command."""
        return self.run_once(frame).command

    # ------------------------------------------------------------------ threads

    def start(self, camera_factory: Callable[[], FrameSource]) -> None:
        """Start the perception and control threads.

        The camera is built inside the perception thread because display
        capture handles are thread-local.
        """
        if self._threads:
            raise RuntimeError("Pipeline already started")
        self.shared = SharedState()
        self._threads = [
            PerceptionWorker(self, camera_factory),
            ControlWorker(self),
        ]
        for thread in self._threads:
            thread.start()

    def stop(self) -> None:
        self.shared.stop.set()
        self.shared.kick.set()

    def join(self, timeout: float | None = None) -> None:
        deadline = None if timeout is None else time.perf_counter() + timeout
        for thread in self._threads:
            remaining = None if deadline is None else max(0.0, deadline - time.perf_counter())
            thread.join(remaining)
        self._threads = []

    @property
    def running(self) -> bool:
        return bool(self._threads) and not self.shared.stop.is_set()

    def latest(self) -> Snapshot | None:
        return self.shared.latest()

    def raise_if_failed(self) -> None:
        if self.shared.error is not None:
            raise self.shared.error

    def end_session(self) -> None:
        if self.session_info is not None:
            if self.mouse is not None:
                self.session_info.mouse_move_to_commands = self.mouse.move_to_commands
            self.session_info.end_session()



class PerceptionWorker(threading.Thread):
    """Free-running frame grab, quick center check, then full detection."""

    def __init__(self, pipeline: Pipeline, camera_factory: Callable[[], FrameSource]) -> None:
        super().__init__(name="perception", daemon=True)
        self.pipeline = pipeline
        self.camera_factory = camera_factory

    def run(self) -> None:
        shared = self.pipeline.shared
        camera: FrameSource | None = None
        try:
            camera = self.camera_factory()
            seq = 0
            while not shared.stop.is_set():
                shared.kick.clear()
                captured_at = time.perf_counter()
                frame = camera.read_latest(drain=1)
                seq += 1
                snap = Snapshot(
                    seq=seq,
                    captured_at=captured_at,
                    frame=frame,
                    on_target=self.pipeline.quick_on_target(frame),
                )
                shared.publish(snap)
                if shared.kick.is_set():
                    # The arm finished moving or clicked after this frame was
                    # grabbed, so full detection on it would be stale.
                    continue
                _, perception = self.pipeline.perceive(frame)
                shared.publish(dataclasses.replace(snap, perception=perception))
        except BaseException as error:  # noqa: BLE001
            shared.fail(error)
        finally:
            if camera is not None:
                camera.release()


class ControlWorker(threading.Thread):
    """Owns the arm and handles one target at a time.

    For each target: move toward it, then make up to ``max_corrections``
    correction moves (each planned from a fresh frame) until the crosshair is
    on it, then click, then pick the next target.
    """

    def __init__(self, pipeline: Pipeline) -> None:
        super().__init__(name="control", daemon=True)
        self.pipeline = pipeline
        cfg = pipeline.perception_config
        # Display latency: frames grabbed sooner than this after the arm stops
        # can still show the cursor where it was mid-move.
        self.frame_delay_s = float(cfg.get("frame_delay_s", 0.03))
        self.max_corrections = int(cfg.get("max_corrections", 2))
        self._min_seq = 0
        self._just_clicked = False
        self.stats = RunStats()

    def run(self) -> None:
        self.stats = RunStats()
        try:
            while not self.pipeline.shared.stop.is_set():
                self._step()
        except BaseException as error:  # noqa: BLE001
            self.pipeline.shared.fail(error)
        finally:
            self.pipeline.shared.session_info.session_run_stats = self.stats.summary()
            print(self.stats.summary())

    def _step(self) -> None:
        # Right after a click the hit sphere can still be on screen, so the
        # quick center check would click it again.
        snap = self._look(allow_quick=not self._just_clicked)
        if snap is None:
            return
        if snap.on_target and not self._just_clicked:
            self._click("center on target")
            return

        perception = snap.perception
        assert perception is not None
        if self._just_clicked:
            self._just_clicked = False
            filtered = _without_center_targets(perception)
            if len(filtered.targets) < len(perception.targets):
                self.stats.suspect_misclicks += 1
            perception = filtered

        command = self.pipeline.plan_perception(perception)
        if command is None:
            return
        self._move(command, perception, snap, label="target")

        for _ in range(self.max_corrections):
            if command.click:
                break
            snap = self._look(allow_quick=True)
            if snap is None:
                return
            if snap.on_target:
                break
            assert snap.perception is not None
            command = self.pipeline.plan_perception(snap.perception)
            if command is None:
                # The target vanished (timed out or was hit); start over.
                return
            self._move(command, snap.perception, snap, label="  correct")

        self._click("after move")

    def _look(self, *, allow_quick: bool) -> Snapshot | None:
        """Wait for a frame grabbed after the arm settled and the display caught up.

        Returns the quick snapshot when ``allow_quick`` and it is on target,
        otherwise waits for full detection of that frame or a later one.
        """
        shared = self.pipeline.shared
        after = shared.motion_done_at + self.frame_delay_s
        snap = shared.wait_for(after=after, min_seq=self._min_seq)
        if snap is None:
            return None
        if not (allow_quick and snap.on_target) and snap.perception is None:
            snap = shared.wait_for(after=after, min_seq=snap.seq, full=True)
            if snap is None:
                return None
        self._min_seq = snap.seq + 1
        return snap

    def _move(
        self,
        command: MouseCommand,
        perception: PerceptionResult,
        snap: Snapshot,
        *,
        label: str,
    ) -> None:
        cursor = perception.cursor
        target = perception.selected
        assert cursor is not None and target is not None
        latency_s = time.perf_counter() - snap.captured_at
        print(
            f"{label} "
            f"px=({target.x - cursor.x:+.1f}, {target.y - cursor.y:+.1f}) "
            f"mm=({command.dx:+.2f}, {command.dy:+.2f})"
            f"  age={1e3 * latency_s:.0f}ms"
        )
        self.pipeline.execute(MouseCommand(dx=command.dx, dy=command.dy))
        shared = self.pipeline.shared
        shared.motion_done_at = time.perf_counter()
        shared.kick.set()
        mouse = self.pipeline.mouse
        if self.pipeline.actuate and mouse is not None:
            self.stats.moves += 1
            self.stats.latency_s += latency_s
            self.stats.traj_s += mouse.last_traj_s
            self.stats.settle_s += mouse.last_settle_s

    def _click(self, reason: str) -> None:
        self.pipeline.execute(
            MouseCommand(dx=0.0, dy=0.0, click=True),
            on_pressed=self._on_pressed,
        )
        self.stats.clicks += 1
        if reason == "center on target":
            self.stats.center_clicks += 1
        print(f"click ({reason})")

    def _on_pressed(self) -> None:
        shared = self.pipeline.shared
        now = time.perf_counter()
        shared.last_click_at = now
        shared.motion_done_at = now
        self._just_clicked = True
        shared.kick.set()


def _without_center_targets(perception: PerceptionResult) -> PerceptionResult:
    cursor = perception.cursor
    if cursor is None:
        return perception
    targets = [
        target
        for target in perception.targets
        if math.hypot(target.x - cursor.x, target.y - cursor.y) > target.radius_px
    ]
    return PerceptionResult(
        targets=targets,
        cursor=cursor,
        selected=select_nearest_target(targets, cursor),
    )
