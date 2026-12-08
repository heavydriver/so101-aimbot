"""Shared contracts between perception, planning, and control."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True, slots=True)
class Target:
    """A detected circular target in ROI/screen pixel coordinates."""

    x: float
    y: float
    confidence: float = 1.0
    radius_px: float = 0.0


@dataclass(frozen=True, slots=True)
class CursorState:
    """Detected mouse cursor position in ROI/screen pixel coordinates."""

    x: float
    y: float
    debug: dict[str, object] = field(default_factory=dict)


@dataclass(slots=True)
class FrameBundle:
    """Raw camera frame plus optional warped game ROI."""

    raw: NDArray[np.uint8]
    warped: NDArray[np.uint8] | None = None


@dataclass(frozen=False, slots=True)
class MouseCommand:
    """Relative mouse motion on the pad, plus optional click."""

    dx: float
    dy: float
    executed_at: float = -1
    click: bool = False


@dataclass(slots=True)
class PerceptionResult:
    """One perception tick: targets, cursor, and selected goal."""

    targets: list[Target] = field(default_factory=list)
    cursor: CursorState | None = None
    selected: Target | None = None
    
    debug: dict[str, object] = field(default_factory=dict)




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


# @dataclass(frozen=True, slots=True)
class Snapshot:
    """One captured frame and what perception has learned about it so far.

    The quick on-target result is published first with ``perception=None``;
    the same ``seq`` is republished once full detection finishes.
    """

    seq: int
    captured_at: float = -1
    frame: NDArray[np.uint8]
    on_target: bool = False
    perception: PerceptionResult | None = None
    commands: list[MouseCommand] = [] #command(s) issued for this 
    perceive_completed_at: float = -1
    plan_completed_at: float = -1

