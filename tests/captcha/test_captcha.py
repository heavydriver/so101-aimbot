"""Synthetic frames for the captcha cursor, the grid, and the click decision."""

from __future__ import annotations

import json

import cv2
import numpy as np
import pytest

from so101_aimbot.captcha.cursor import locate_cursor
from so101_aimbot.captcha.decide import Decision, decide_tiles, parse_decision
from so101_aimbot.captcha.runner import CaptchaRunner, plan_aim
from so101_aimbot.captcha.widget import Rect, find_challenge, find_checkbox
from so101_aimbot.planning.calibrate import pixel_delta_to_mouse_mm
from so101_aimbot.types import CursorState

# #FF00BF in BGR, and the challenge header blue #1A73E8 in BGR.
MAGENTA = (191, 0, 255)
BLUE = (232, 115, 26)
CURSOR_RADIUS = 12


def test_large_magenta_blob_yields_a_hotspot_and_a_speck_does_not() -> None:
    large = np.full((300, 400, 3), 30, dtype=np.uint8)
    cv2.circle(large, (180, 120), 20, MAGENTA, thickness=-1)

    cursor = locate_cursor(large)
    assert cursor is not None
    assert abs(cursor.x - 180) <= 3
    assert abs(cursor.y - 120) <= 3

    covered = locate_cursor(large, hotspot=CursorState(x=180, y=120))
    assert covered is not None
    assert (covered.x, covered.y) == (180, 120)
    assert locate_cursor(large, hotspot=CursorState(x=10, y=10)) is None

    # The live #FF00BF pointer is a small filled mark with the hotspot on the tip.
    pointer = np.full((80, 80, 3), 40, dtype=np.uint8)
    cv2.circle(pointer, (30, 36), 6, MAGENTA, thickness=-1)
    tip = locate_cursor(pointer, hotspot=CursorState(x=30, y=28))
    assert tip is not None
    assert (tip.x, tip.y) == (30, 28)

    speck = np.full((300, 400, 3), 30, dtype=np.uint8)
    cv2.circle(speck, (50, 50), 2, MAGENTA, thickness=-1)
    assert locate_cursor(speck) is None


def test_challenge_splits_into_16_cells_and_a_verify_button() -> None:
    frame = draw_challenge()
    challenge = find_challenge(frame)
    assert challenge is not None
    assert len(challenge.cells) == 16

    first = challenge.cells[0].center
    second = challenge.cells[1].center
    below = challenge.cells[4].center
    assert abs(first[0] - 150) <= 8
    assert abs(first[1] - 142) <= 8
    assert second[0] > first[0] + 40
    assert abs(second[1] - first[1]) <= 8
    assert below[1] > first[1] + 40
    assert abs(below[0] - first[0]) <= 8

    verify = challenge.verify.center
    assert abs(verify[0] - 425) <= 8
    assert abs(verify[1] - 446) <= 8
    assert challenge.verify.y >= challenge.grid.y + challenge.grid.h - 4


def test_checkbox_is_the_hollow_square() -> None:
    frame = np.full((240, 420, 3), 255, dtype=np.uint8)
    cv2.rectangle(frame, (80, 90), (108, 118), (150, 150, 150), thickness=2)

    rect = find_checkbox(frame)
    assert rect is not None
    cx, cy = rect.center
    assert abs(cx - 94) <= 8
    assert abs(cy - 104) <= 8


def test_plan_aim_uses_gridshot_scale_and_clicks_only_inside() -> None:
    rect = Rect(100, 100, 80, 80)
    outside = plan_aim(CursorState(x=40, y=50), rect, inset_px=8)
    dx_mm, dy_mm = pixel_delta_to_mouse_mm(140 - 40, 140 - 50)
    assert outside.click is False
    assert outside.dx == pytest.approx(dx_mm)
    assert outside.dy == pytest.approx(dy_mm)

    assert plan_aim(CursorState(x=107, y=140), rect, inset_px=8).click is False
    assert plan_aim(CursorState(x=108, y=140), rect, inset_px=8).click is True
    assert plan_aim(CursorState(x=140, y=140), rect, inset_px=8).click is True


def test_runner_moves_then_clicks_the_selected_cell_and_verify() -> None:
    clean = draw_challenge()
    panel = find_challenge(clean)
    assert panel is not None
    start = locate_cursor(draw_challenge((40, 40)))
    assert start is not None
    cell = panel.cells[0]
    dx_mm, dy_mm = pixel_delta_to_mouse_mm(cell.center[0] - start.x, cell.center[1] - start.y)

    phase = {"n": 0}
    cell_xy = (int(round(cell.center[0])), int(round(cell.center[1])))
    verify_xy = (int(round(panel.verify.center[0])), int(round(panel.verify.center[1])))

    def grab():
        n = phase["n"]
        if n <= 0:
            return draw_challenge((40, 40)), None
        if n == 1:
            return draw_challenge(cell_xy), None
        return draw_challenge(verify_xy), None

    class FakeMouse:
        def __init__(self) -> None:
            self.moves: list[tuple[float, float]] = []
            self.events: list[str] = []

        def move_xy_mm(self, dx: float, dy: float) -> None:
            self.events.append("move")
            self.moves.append((dx, dy))
            phase["n"] = 1

        def click(self, on_pressed: object = None) -> None:
            self.events.append("click")
            phase["n"] += 1

    calls = {"n": 0}

    def decider(header, grid, cells, origin):
        calls["n"] += 1
        assert len(cells) == 16
        assert header.size > 0 and grid.size > 0
        return Decision(object_name="lion", cells=[1])

    mouse = FakeMouse()
    runner = CaptchaRunner(
        mouse,
        grab,
        decider,
        config={"frame_delay_s": 0},
    )
    for _ in range(8):
        runner.step()
        if runner.finished:
            break

    assert runner.solved
    assert not runner.failed
    assert calls["n"] == 1
    assert mouse.events == ["move", "click", "click"]
    assert mouse.moves[0][0] == pytest.approx(-dy_mm)
    assert mouse.moves[0][1] == pytest.approx(-dx_mm)


def test_parse_decision_reads_object_and_cells() -> None:
    decision = parse_decision('note\n{"object": "lion", "cells": [6, 6, 0, 11]}')
    assert decision.object_name == "lion"
    assert decision.cells == [6, 11]

    fenced = parse_decision('```json\n{"object": "bus", "cells": [4]}\n```')
    assert fenced.object_name == "bus"
    assert fenced.cells == [4]


def test_decide_retries_bad_json_once() -> None:
    header = np.zeros((24, 48, 3), dtype=np.uint8)
    grid = np.zeros((40, 40, 3), dtype=np.uint8)
    cells = [Rect(0, 0, 20, 20), Rect(20, 0, 20, 20)]
    calls = {"n": 0}

    class _Body:
        def __init__(self, payload: dict) -> None:
            self._raw = json.dumps(payload).encode("utf-8")

        def read(self) -> bytes:
            return self._raw

        def __enter__(self) -> _Body:
            return self

        def __exit__(self, *_args: object) -> bool:
            return False

    def opener(request: object, timeout: float = 0) -> _Body:
        calls["n"] += 1
        if calls["n"] == 1:
            return _Body({"message": {"content": "nope"}})
        return _Body({"message": {"content": '{"object": "lion", "cells": [2, 3]}'}})

    decision = decide_tiles(
        header,
        grid,
        cells,
        grid_origin=(0, 0),
        opener=opener,
    )
    assert calls["n"] == 2
    assert decision.object_name == "lion"
    assert decision.cells == [2, 3]


def draw_challenge(cursor: tuple[int, int] | None = None) -> np.ndarray:
    """A blue header, a 4×4 photo, a white footer, and a Verify button."""
    frame = np.full((560, 700, 3), (230, 230, 230), dtype=np.uint8)
    cv2.rectangle(frame, (100, 50), (500, 102), BLUE, thickness=-1)
    cv2.rectangle(frame, (100, 102), (500, 422), (40, 90, 50), thickness=-1)
    for x in (200, 300, 400):
        cv2.line(frame, (x, 102), (x, 422), (255, 255, 255), thickness=3)
    for y in (182, 262, 342):
        cv2.line(frame, (100, y), (500, y), (255, 255, 255), thickness=3)
    cv2.rectangle(frame, (100, 422), (500, 470), (255, 255, 255), thickness=-1)
    cv2.rectangle(frame, (370, 430), (480, 462), BLUE, thickness=-1)
    if cursor is not None:
        cv2.circle(frame, cursor, CURSOR_RADIUS, MAGENTA, thickness=-1)
    return frame
