"""Click the checkbox, the chosen tiles, and Verify with the SO-101 mouse."""

from __future__ import annotations

import math
import time
from typing import Any, Callable, Protocol

import numpy as np
from numpy.typing import NDArray

from so101_aimbot.captcha.cursor import locate_cursor
from so101_aimbot.captcha.decide import Decision
from so101_aimbot.captcha.settings import resolve_config
from so101_aimbot.captcha.widget import (
    Challenge,
    Rect,
    contains_inset,
    crop,
    find_challenge,
    find_checkbox,
)
from so101_aimbot.planning.calibrate import pixel_delta_to_mouse_mm
from so101_aimbot.types import CursorState, MouseCommand


class Mouse(Protocol):
    def move_xy_mm(self, dx_mm: float, dy_mm: float) -> None: ...

    def click(self, *, on_pressed: Callable[[], None] | None = None) -> None: ...


class Grab(Protocol):
    def __call__(self) -> tuple[NDArray[np.uint8], CursorState | None]: ...


class Decider(Protocol):
    def __call__(
        self,
        header: NDArray[np.uint8],
        grid: NDArray[np.uint8],
        cells: list[Rect],
        origin: tuple[int, int],
    ) -> Decision: ...


class CaptchaRunner:
    """One captcha: checkbox if needed, then tiles, then Verify.

    Each step grabs a frame, and either moves by the cursor-to-target offset
    or clicks when the hotspot is inside the box. Tile choice is asked once.
    """

    def __init__(
        self,
        mouse: Mouse,
        grab: Grab,
        decider: Decider,
        *,
        config: dict[str, Any] | None = None,
    ) -> None:
        self.mouse = mouse
        self.grab = grab
        self.decider = decider
        self.config = resolve_config(config)
        self.frame: NDArray[np.uint8] | None = None
        self.cursor: CursorState | None = None
        self.challenge: Challenge | None = None
        self.checkbox: Rect | None = None
        self.target: tuple[str, Rect] | None = None
        self.decision: Decision | None = None
        self.queue: list[tuple[str, Rect]] = []
        self.status = ""
        self.solved = False
        self.failed = False
        self._moves_on_target = 0
        self._checkbox_at = -math.inf

    @property
    def finished(self) -> bool:
        return self.solved or self.failed

    def raise_if_failed(self) -> None:
        if self.failed:
            raise RuntimeError(self.status or "captcha solve failed")

    def step(self) -> str:
        """Grab, perceive, and take at most one move or click."""
        if self.finished:
            return self.status

        frame, os_hotspot = self.grab()
        self.frame = frame
        self.cursor = locate_cursor(frame, hotspot=os_hotspot, config=self.config)

        if self.decision is None:
            panel = find_challenge(frame, config=self.config)
            if panel is None:
                return self._checkbox_step()
            self.challenge = panel
            self.checkbox = None
            self._decide(frame, panel)

        if self.cursor is None:
            return self._set_status("no cursor")
        if not self.queue:
            self.solved = True
            return self._set_status("done")

        label, rect = self.queue[0]
        self.target = (label, rect)
        status = self._aim(self.cursor, rect, label)
        if status == "clicked":
            self.queue.pop(0)
            self._moves_on_target = 0
            if not self.queue:
                self.solved = True
                return self._set_status("done")
        return self._set_status(status)

    def _decide(self, frame: NDArray[np.uint8], panel: Challenge) -> None:
        model = self.config["model"]
        print(f"asking {model}")
        decision = self.decider(
            crop(frame, panel.header),
            crop(frame, panel.grid),
            panel.cells,
            (panel.grid.x, panel.grid.y),
        )
        self.decision = decision
        print(f"object={decision.object_name} cells={decision.cells}")
        queue: list[tuple[str, Rect]] = []
        count = len(panel.cells)
        for index in decision.cells:
            if 1 <= index <= count:
                queue.append((f"tile {index}", panel.cells[index - 1]))
        queue.append(("verify", panel.verify))
        self.queue = queue
        self._moves_on_target = 0

    def _checkbox_step(self) -> str:
        self.challenge = None
        self.target = None
        wait_s = float(self.config["checkbox_wait_s"])
        if time.perf_counter() - self._checkbox_at < wait_s:
            return self._set_status("waiting for challenge")
        checkbox = None if self.frame is None else find_checkbox(self.frame, config=self.config)
        self.checkbox = checkbox
        if checkbox is None:
            return self._set_status("waiting")
        if self.cursor is None:
            return self._set_status("no cursor")
        self.target = ("checkbox", checkbox)
        status = self._aim(self.cursor, checkbox, "checkbox")
        if status == "clicked":
            self._checkbox_at = time.perf_counter()
            self._moves_on_target = 0
        return self._set_status(status)

    def _aim(self, cursor: CursorState, rect: Rect, label: str) -> str:
        command = plan_aim(cursor, rect, inset_px=float(self.config["click_inset_px"]))
        if command.click:
            print(f"click ({label})")
            self.mouse.click()
            return "clicked"

        limit = int(self.config["max_corrections"])
        if self._moves_on_target > limit:
            return f"cursor never reached {label}"

        cx, cy = rect.center
        print(
            f"{label} "
            f"px=({cx - cursor.x:+.1f}, {cy - cursor.y:+.1f}) "
            f"mm=({command.dx:+.2f}, {command.dy:+.2f})"
        )
        # Same axis swap as Pipeline.execute: pad x is -dy, pad y is -dx.
        self.mouse.move_xy_mm(-command.dy, -command.dx)
        self._moves_on_target += 1
        delay_s = float(self.config["frame_delay_s"])
        if delay_s > 0.0:
            time.sleep(delay_s)
        return "moved"

    def _set_status(self, status: str) -> str:
        if status != self.status and status not in ("moved", "clicked"):
            print(status)
        if status.startswith("cursor never reached"):
            self.failed = True
        elif status in ("waiting", "waiting for challenge", "no cursor"):
            time.sleep(0.05)
        self.status = status
        return status


def plan_aim(cursor: CursorState, rect: Rect, *, inset_px: float) -> MouseCommand:
    """Pixel error to the box center, in the same millimetres Gridshot uses.

    `click` is set only when the hotspot is inside the box, inset from the edge.
    """
    if contains_inset(rect, cursor.x, cursor.y, inset_px):
        return MouseCommand(dx=0.0, dy=0.0, click=True)
    cx, cy = rect.center
    dx_mm, dy_mm = pixel_delta_to_mouse_mm(cx - cursor.x, cy - cursor.y)
    return MouseCommand(dx=dx_mm, dy=dy_mm, click=False)
