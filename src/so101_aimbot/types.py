"""Shared contracts between perception, planning, and control."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True, slots=True)
class Target:
    """A detected circular target in ROI/screen pixel coordinates. Theta values indicate angles to project ray from center based on FOV"""

    x: float
    y: float
    theta_x: float = -9999
    theta_y: float = -9999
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
    theta_x_to_target: float = -9999
    theta_y_to_target: float = -9999
    debug: dict[str, object] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class MouseMoveToCommand:
    x_mm: float = 0
    y_mm: float = 0
    z_mm: float = 0
    relative_to_home: bool = False
    shoulder_pan_current: float = -9999
    shoulder_lift_current: float = -9999
    elbow_flex_current: float = -9999
    wrist_flex_current: float = -9999
    shoulder_pan_target: float = -9999
    shoulder_lift_target: float = -9999
    elbow_flex_target: float = -9999
    wrist_flex_target: float = -9999
    shoulder_pan_command: float = -9999
    shoulder_lift_command: float = -9999
    elbow_flex_command: float = -9999
    wrist_flex_command: float = -9999
    command_time: float = -1
    dt_s: float = -1
    traj_s: float = -1
    settle_s: float = -1
    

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

