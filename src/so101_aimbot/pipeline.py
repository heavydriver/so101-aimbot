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
from so101_aimbot.planning.trajectory import plan_mouse_command
from so101_aimbot.types import (
    CursorState,
    FrameBundle,
    MouseCommand,
    PerceptionResult,
    Target,
)

class FrameSource(Protocol):
    def read_latest(self, *, drain: int = ...) -> NDArray[np.uint8]: ...

    def release(self) -> None: ...


@dataclass(slots=True)
class PipelineStep:
    """Everything produced from one camera frame."""

    frames: FrameBundle
    perception: PerceptionResult
    command: MouseCommand | None


@dataclass(frozen=True, slots=True)
class Snapshot:
    """One captured frame and what perception has learned about it so far.

    The quick on-target result is published first with ``perception=None``;
    the same ``seq`` is republished once full detection finishes.
    """

    seq: int
    captured_at: float
    frame: NDArray[np.uint8]
    on_target: bool
    perception: PerceptionResult | None = None


@dataclass(slots=True)
class RunStats:
    """Counters and timing totals the control thread reports on exit."""

    started_at: float = dataclasses.field(default_factory=time.perf_counter)
    clicks: int = 0
    center_clicks: int = 0
    moves: int = 0
    aborted: int = 0
    suspect_misclicks: int = 0
    latency_s: float = 0.0
    traj_s: float = 0.0
    settle_s: float = 0.0
    last_click_at: float | None = None
    click_interval_s: float = 0.0
    click_intervals: int = 0

    def record_click(self, now: float) -> None:
        if self.last_click_at is not None:
            self.click_interval_s += now - self.last_click_at
            self.click_intervals += 1
        self.last_click_at = now
        self.clicks += 1

    def summary(self) -> str:
        elapsed = time.perf_counter() - self.started_at
        moves = max(self.moves, 1)
        c2c = (
            f", {1e3 * self.click_interval_s / self.click_intervals:.0f}ms click-to-click"
            if self.click_intervals > 0
            else ""
        )
        return (
            f"[stats] {elapsed:.1f}s  clicks={self.clicks} "
            f"({self.clicks / max(elapsed, 1e-9):.2f}/s{c2c}, center={self.center_clicks}, "
            f"aborted={self.aborted}, suspect misses={self.suspect_misclicks})  "
            f"moves={self.moves} ({self.moves / max(self.clicks, 1):.2f}/click)  "
            f"avg per move: frame age={1e3 * self.latency_s / moves:.0f}ms "
            f"traj={1e3 * self.traj_s / moves:.0f}ms "
            f"settle={1e3 * self.settle_s / moves:.0f}ms"
        )


class SharedState:
    """Latest snapshot plus the timing marks both workers coordinate on."""

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._latest: Snapshot | None = None
        self.kick = threading.Event()
        self.stop = threading.Event()
        self.motion_done_at = 0.0
        self.last_click_at = -math.inf
        self.error: BaseException | None = None

    def publish(self, snapshot: Snapshot) -> None:
        with self._cond:
            self._latest = snapshot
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
        arm: ArmController | None = None,
        mouse: MouseController | None = None,
        *,
        perception_config: dict[str, Any] | None = None,
        robot_config: dict[str, Any] | None = None,
        actuate: bool = False,
    ) -> None:
        self.perception_config = (
            perception_config if perception_config is not None else load_config("perception")
        )
        self.robot_config = (
            robot_config if robot_config is not None else load_config("robot")
        )
        self.mouse = mouse
        if self.mouse is None and arm is not None:
            self.mouse = MouseController(arm, config=self.robot_config)

        self.actuate = bool(actuate)
        if self.actuate and self.mouse is None:
            raise ValueError("actuate=True requires a mouse controller or arm")

        self._corners: NDArray[np.float32] | None = None
        self.shared = SharedState()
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

        offset_x = float(cfg.get("target_offset_x", 0.0))
        offset_y = float(cfg.get("target_offset_y", 0.0))
        targets = [
            Target(
                x=t.x * sx + offset_x,
                y=t.y * sy + offset_y,
                confidence=t.confidence,
                radius_px=t.radius_px * sy,
            )
            for t in detect_targets(small, config=cfg)
        ]
        cursor: CursorState | None
        if cfg.get("cursor_mode", "detect") == "center":
            cursor = center_cursor(work, config=cfg)
        else:
            cursor = detect_cursor(small, config=cfg)
            if cursor is not None:
                cursor = CursorState(x=cursor.x * sx, y=cursor.y * sy)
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
        click_radius_ratio = float(self.perception_config.get("click_radius_ratio", 0.8))
        command = plan_mouse_command(
            perception.cursor,
            perception.selected,
            click_radius_ratio=click_radius_ratio,
        )
        if command is None or command.click:
            return command

        assert perception.cursor is not None and perception.selected is not None
        dx_px = abs(perception.selected.x - perception.cursor.x)
        dy_px = abs(perception.selected.y - perception.cursor.y)

        cfg = self.robot_config
        click_within_px = float(cfg.get("click_within_px", 0.0))
        if dx_px < click_within_px and dy_px < click_within_px:
            return MouseCommand(dx=0.0, dy=0.0, click=True)

        # Short horizontal moves tend to undershoot, so they are boosted.
        short_move_px = float(cfg.get("short_move_px", 0.0))
        short_move_gain = float(cfg.get("short_move_gain", 1.0))
        if dx_px < short_move_px:
            command.dx *= short_move_gain
        return command

    def plan(self, frame: NDArray[np.uint8]) -> MouseCommand | None:
        """Plan from a frame without moving the robot."""
        _, perception = self.perceive(frame)
        return self.plan_perception(perception)

    # ------------------------------------------------------------------ control

    def execute(
        self,
        command: MouseCommand,
        *,
        on_pressed: Callable[[], None] | None = None,
    ) -> None:
        """Move, wait for the controller to settle, and then click."""
        if not self.actuate:
            return
        if self.mouse is None:
            raise RuntimeError("No mouse controller is configured")

        # Screen right is mouse-left negative and screen down is mouse-forward
        # negative. move_mouse_mm is synchronous and waits for the arm to settle.
        if abs(command.dx) > 1e-9 or abs(command.dy) > 1e-9:
            self.mouse.move_mouse_mm(-command.dy, -command.dx)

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
        # A correction is only planned once two consecutive frames agree on the
        # cursor-to-target offset; otherwise the display is still catching up.
        self.stable_tol_px = float(cfg.get("stable_tol_px", 6.0))
        self.max_stable_frames = int(cfg.get("max_stable_frames", 4))
        # After a click the game spawns a replacement target; wait up to this
        # long for the target count to recover before picking the nearest one.
        self.respawn_wait_s = float(cfg.get("respawn_wait_s", 0.2))
        self._min_seq = 0
        self._just_clicked = False
        self._target_count = 0
        self._respawn_expect = 0
        self.stats = RunStats()

    def run(self) -> None:
        self.stats = RunStats()
        try:
            while not self.pipeline.shared.stop.is_set():
                self._step()
        except BaseException as error:  # noqa: BLE001
            self.pipeline.shared.fail(error)
        finally:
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
            if len(_without_center_targets(perception).targets) < len(perception.targets):
                self.stats.suspect_misclicks += 1
            perception = self._await_respawn(perception)
            if perception is None:
                return

        command = self.pipeline.plan_perception(perception)
        if command is None:
            return
        if command.click:
            self._click("already on target")
            return
        self._move(command, perception, snap, label="target")

        # Always verify on a fresh post-move frame before clicking. Never click
        # blindly after exhausting corrections.
        for attempt in range(self.max_corrections + 1):
            snap = self._look_stable()
            if snap is None:
                return
            if snap.on_target:
                self._click("verified on target")
                return
            assert snap.perception is not None
            command = self.pipeline.plan_perception(snap.perception)
            if command is None:
                # The target vanished (timed out or was hit); start over.
                return
            if command.click:
                self._click("verified inside core")
                return
            if attempt >= self.max_corrections:
                self.stats.aborted += 1
                print("abort (off target after move)")
                return
            self._move(command, snap.perception, snap, label="  correct")

    def _await_respawn(self, perception: PerceptionResult) -> PerceptionResult | None:
        """Read frames until the clicked target's replacement has spawned.

        Targets under the crosshair are ignored, since the hit sphere can
        linger. Gives up after ``respawn_wait_s`` and uses the latest frame.
        """
        deadline = self.pipeline.shared.last_click_at + self.respawn_wait_s
        while True:
            filtered = _without_center_targets(perception)
            if len(filtered.targets) >= self._respawn_expect or time.perf_counter() >= deadline:
                self._target_count = len(filtered.targets)
                return filtered
            snap = self._look(allow_quick=False)
            if snap is None:
                return None
            assert snap.perception is not None
            perception = snap.perception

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
        if snap.perception is not None and not self._just_clicked:
            self._target_count = len(snap.perception.targets)
        return snap

    def _look_stable(self) -> Snapshot | None:
        """Like ``_look``, but wait until the cursor offset stops changing.

        An on-target frame returns at once. Otherwise up to
        ``max_stable_frames`` later frames are read until two in a row agree,
        so a frame still showing the pre-move cursor never drives a correction.
        """
        snap = self._look(allow_quick=True)
        for _ in range(self.max_stable_frames):
            if snap is None or snap.on_target:
                return snap
            nxt = self._look(allow_quick=True)
            if nxt is None or nxt.on_target:
                return nxt
            if _offsets_agree(snap.perception, nxt.perception, self.stable_tol_px):
                return nxt
            snap = nxt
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
        self.pipeline.execute(MouseCommand(dx=command.dx, dy=command.dy))
        shared = self.pipeline.shared
        shared.motion_done_at = time.perf_counter()
        shared.kick.set()
        mouse = self.pipeline.mouse
        rehomed = bool(getattr(mouse, "last_rehomed", False))
        print(
            f"{label} "
            f"px=({target.x - cursor.x:+.1f}, {target.y - cursor.y:+.1f}) "
            f"mm=({command.dx:+.2f}, {command.dy:+.2f})"
            f"  age={1e3 * latency_s:.0f}ms"
            f"{'  rehomed' if rehomed else ''}"
        )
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
        self.stats.record_click(time.perf_counter())
        if reason == "center on target":
            self.stats.center_clicks += 1
        print(f"click ({reason})")

    def _on_pressed(self) -> None:
        shared = self.pipeline.shared
        now = time.perf_counter()
        shared.last_click_at = now
        shared.motion_done_at = now
        self._just_clicked = True
        self._respawn_expect = self._target_count
        shared.kick.set()


def _offsets_agree(
    a: PerceptionResult | None,
    b: PerceptionResult | None,
    tol_px: float,
) -> bool:
    """True when both frames put the selected target at the same cursor offset.

    A missing cursor or target counts as agreement so the caller acts on it.
    """
    if a is None or b is None:
        return True
    if a.cursor is None or a.selected is None or b.cursor is None or b.selected is None:
        return True
    adx = a.selected.x - a.cursor.x
    ady = a.selected.y - a.cursor.y
    bdx = b.selected.x - b.cursor.x
    bdy = b.selected.y - b.cursor.y
    return math.hypot(adx - bdx, ady - bdy) <= tol_px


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
