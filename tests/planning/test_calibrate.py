"""Unit tests for mouse-to-cursor scaling."""

from __future__ import annotations

import math

import pytest

from so101_aimbot.planning.calibrate import (
    MouseCursorCalibration,
    cursor_px_per_inch_from_travel,
    focal_px_from_fov,
    load_mouse_calibration,
    pixel_delta_to_mouse_mm,
    px_per_mm_from_inch,
    set_cursor_px_per_inch,
    set_cursor_scale_from_travel,
)


def test_one_inch_of_mouse_travel_is_800_cursor_pixels() -> None:
    assert px_per_mm_from_inch(800) == pytest.approx(800 / 25.4)


def test_pixel_delta_to_mouse_mm_uses_axis_scales() -> None:
    calibration = MouseCursorCalibration(px_per_mm_x=20.0, px_per_mm_y=10.0)
    assert pixel_delta_to_mouse_mm(
        40.0, -20.0, calibration
    ) == pytest.approx((2.0, -2.0))


def test_focal_length_from_80_degree_fov() -> None:
    assert focal_px_from_fov(80.0, 1588) == pytest.approx(946.2, abs=0.1)


def test_perspective_matches_linear_for_small_offsets() -> None:
    linear = MouseCursorCalibration(px_per_mm_x=10.0, px_per_mm_y=10.0)
    persp = MouseCursorCalibration(px_per_mm_x=10.0, px_per_mm_y=10.0, focal_px=946.2)
    assert pixel_delta_to_mouse_mm(10.0, -10.0, persp) == pytest.approx(
        pixel_delta_to_mouse_mm(10.0, -10.0, linear), rel=1e-3
    )


def test_perspective_shortens_long_moves() -> None:
    cal = MouseCursorCalibration(px_per_mm_x=10.0, px_per_mm_y=10.0, focal_px=946.2)
    dx_mm, dy_mm = pixel_delta_to_mouse_mm(500.0, 0.0, cal)
    assert dx_mm == pytest.approx(946.2 * math.atan(500.0 / 946.2) / 10.0)
    assert dx_mm / 50.0 == pytest.approx(0.92, abs=0.005)
    assert dy_mm == 0.0
    # Pitch is measured after the yaw, against the longer slanted ray.
    _, dy_mm = pixel_delta_to_mouse_mm(500.0, 100.0, cal)
    assert dy_mm == pytest.approx(
        946.2 * math.atan2(100.0, math.hypot(946.2, 500.0)) / 10.0
    )


def test_config_enables_perspective(tmp_path) -> None:
    path = tmp_path / "mouse.yaml"
    path.write_text("cursor_px_per_inch: 254\nhfov_deg: 80\ngame_width_px: 1588\n")
    cal = load_mouse_calibration(path)
    assert cal.focal_px == pytest.approx(focal_px_from_fov(80.0, 1588))
    path.write_text("cursor_px_per_inch: 254\n")
    assert load_mouse_calibration(path).focal_px is None


def test_rewriting_gain_keeps_fov_keys(tmp_path) -> None:
    path = tmp_path / "mouse.yaml"
    path.write_text("cursor_px_per_inch: 254\nhfov_deg: 80\ngame_width_px: 1588\n")
    set_cursor_px_per_inch(230, 220, mouse_yaml=path)
    assert load_mouse_calibration(path).focal_px is not None


def test_travel_measurement_converts_to_pixels_per_inch() -> None:
    assert cursor_px_per_inch_from_travel(25.4, 800) == pytest.approx(800)
    assert cursor_px_per_inch_from_travel(12.7, -400) == pytest.approx(800)


@pytest.mark.parametrize(
    ("cursor_px_per_inch",),
    [(0,), (-1,)],
)
def test_px_per_mm_from_inch_rejects_non_positive(cursor_px_per_inch: float) -> None:
    with pytest.raises(ValueError):
        px_per_mm_from_inch(cursor_px_per_inch)


def test_set_cursor_scale_from_travel_round_trips(tmp_path) -> None:
    path = tmp_path / "mouse.yaml"
    calibration = set_cursor_scale_from_travel(25.4, 800, mouse_yaml=path)
    loaded = load_mouse_calibration(path)
    assert calibration.px_per_mm_x == pytest.approx(800 / 25.4)
    assert loaded.px_per_mm_x == pytest.approx(calibration.px_per_mm_x)
    assert loaded.px_per_mm_y == pytest.approx(calibration.px_per_mm_y)
    text = path.read_text()
    assert "game_width" not in text
    assert "warp" not in text


def test_set_cursor_px_per_inch_can_differ_by_axis(tmp_path) -> None:
    path = tmp_path / "mouse.yaml"
    set_cursor_px_per_inch(800, 400, mouse_yaml=path)
    loaded = load_mouse_calibration(path)
    assert loaded.px_per_mm_x == pytest.approx(800 / 25.4)
    assert loaded.px_per_mm_y == pytest.approx(400 / 25.4)
