"""Find the checkbox, the image grid, and the Verify button in a frame."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

from so101_aimbot.captcha.settings import resolve_config


@dataclass(frozen=True, slots=True)
class Rect:
    """Axis-aligned box in frame pixels. `x` and `y` are the top-left."""

    x: int
    y: int
    w: int
    h: int

    @property
    def center(self) -> tuple[float, float]:
        return self.x + self.w / 2.0, self.y + self.h / 2.0


@dataclass(frozen=True, slots=True)
class Challenge:
    """One open image challenge: header, the photo cells, and Verify."""

    header: Rect
    grid: Rect
    cells: list[Rect]
    verify: Rect


def find_challenge(
    frame: NDArray[np.uint8],
    *,
    config: dict[str, Any] | None = None,
) -> Challenge | None:
    """Locate a blue-header challenge panel and split its photo into cells.

    Grid lines are used when a full set of them is visible. Otherwise the photo
    is split into the configured rows and columns (4×4).
    """
    cfg = resolve_config(config)
    blues = _blue_rects(frame, cfg)
    header = _pick_header(blues, cfg)
    if header is None:
        return None
    verify = _pick_verify(blues, header)
    if verify is None:
        return None

    top = header.y + header.h
    bottom = _photo_bottom(frame, header.x, top, header.w, verify.y)
    grid = Rect(header.x, top, header.w, max(0, bottom - top))
    if grid.w < 40 or grid.h < 40:
        return None

    rows = int(cfg["grid_rows"])
    cols = int(cfg["grid_cols"])
    cells = _split_grid(
        frame,
        grid,
        rows=rows,
        cols=cols,
        min_fraction=float(cfg["grid_line_min_fraction"]),
    )
    if len(cells) != rows * cols:
        return None
    return Challenge(header=header, grid=grid, cells=cells, verify=verify)


def find_checkbox(
    frame: NDArray[np.uint8],
    *,
    config: dict[str, Any] | None = None,
) -> Rect | None:
    """Return the hollow 'I'm not a robot' square, or None.

    The square has a light interior and a bright label area to its right.
    """
    cfg = resolve_config(config)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 40, 140)
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8))
    contours, _hierarchy = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

    min_side = int(cfg["checkbox_min_px"])
    max_side = int(cfg["checkbox_max_px"])
    height, width = gray.shape
    best: tuple[float, Rect] | None = None
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if w < min_side or h < min_side or w > max_side or h > max_side:
            continue
        if abs(w - h) > max(4, int(0.25 * max(w, h))):
            continue
        pad = max(2, min(w, h) // 6)
        if w <= 2 * pad or h <= 2 * pad:
            continue
        interior = gray[y + pad : y + h - pad, x + pad : x + w - pad]
        if interior.size == 0 or float(interior.mean()) < 170:
            continue
        right_x = x + w + 4
        right_w = min(140, width - right_x)
        if right_w < 30:
            continue
        label = gray[y : y + h, right_x : right_x + right_w]
        if float(label.mean()) < 150:
            continue
        score = float(label.mean()) + float(right_w)
        rect = Rect(int(x), int(y), int(w), int(h))
        if best is None or score > best[0]:
            best = (score, rect)
    return None if best is None else best[1]


def crop(frame: NDArray[np.uint8], rect: Rect) -> NDArray[np.uint8]:
    """Crop `rect`, clamped to the frame."""
    height, width = frame.shape[:2]
    x0 = min(width, max(0, rect.x))
    y0 = min(height, max(0, rect.y))
    x1 = min(width, max(x0, rect.x + rect.w))
    y1 = min(height, max(y0, rect.y + rect.h))
    return frame[y0:y1, x0:x1]


def contains_inset(rect: Rect, x: float, y: float, inset_px: float) -> bool:
    """True when `(x, y)` is inside `rect`, away from the border.

    The margin shrinks for a small box so the inner region never disappears.
    """
    margin = min(float(inset_px), rect.w * 0.25, rect.h * 0.25)
    margin = max(0.0, margin)
    return (
        rect.x + margin <= x <= rect.x + rect.w - margin
        and rect.y + margin <= y <= rect.y + rect.h - margin
    )


def _blue_rects(frame: NDArray[np.uint8], cfg: dict[str, Any]) -> list[Rect]:
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    lower = np.array(cfg["header_hsv_lower"], dtype=np.uint8)
    upper = np.array(cfg["header_hsv_upper"], dtype=np.uint8)
    mask = cv2.inRange(hsv, lower, upper)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (21, 7))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    contours, _hierarchy = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    rects: list[Rect] = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if w * h < 400:
            continue
        rects.append(Rect(int(x), int(y), int(w), int(h)))
    return rects


def _pick_header(rects: list[Rect], cfg: dict[str, Any]) -> Rect | None:
    min_width = int(cfg["header_min_width_px"])
    min_aspect = float(cfg["header_min_aspect"])
    headers = [
        rect
        for rect in rects
        if rect.w >= min_width and 28 <= rect.h <= 140 and rect.w / rect.h >= min_aspect
    ]
    if not headers:
        return None
    return max(headers, key=lambda rect: rect.w * rect.h)


def _pick_verify(rects: list[Rect], header: Rect) -> Rect | None:
    header_right = header.x + header.w
    candidates: list[Rect] = []
    for rect in rects:
        if rect is header or (rect.x == header.x and rect.y == header.y and rect.w == header.w):
            continue
        if rect.y < header.y + header.h - 4:
            continue
        if rect.w > header.w * 0.7 or rect.w < 36 or rect.h < 16:
            continue
        if rect.h > header.h * 1.8:
            continue
        if abs((rect.x + rect.w) - header_right) > 48:
            continue
        candidates.append(rect)
    if not candidates:
        return None
    return max(candidates, key=lambda rect: rect.w * rect.h)


def _photo_bottom(frame: NDArray[np.uint8], x: int, y: int, w: int, verify_y: int) -> int:
    """Drop a white footer sitting between the photo and the Verify button."""
    height, width = frame.shape[:2]
    y1 = min(height, max(y, verify_y))
    x0 = min(width, max(0, x))
    x1 = min(width, max(x0, x + w))
    y0 = min(height, max(0, y))
    if y1 - y0 < 8 or x1 <= x0:
        return y1
    crop = frame[y0:y1, x0:x1]
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    white = (hsv[:, :, 1] < 45) & (hsv[:, :, 2] > 205)
    fraction = white.mean(axis=1)
    bottom = len(fraction)
    index = bottom - 1
    while index >= 0 and float(fraction[index]) >= 0.8:
        bottom = index
        index -= 1
    if len(fraction) - bottom < 4:
        return y1
    trimmed = y0 + bottom
    # Keep at least the top half; a bright sky is not a footer.
    return max(trimmed, y0 + (y1 - y0) // 2)


def _split_grid(
    frame: NDArray[np.uint8],
    grid: Rect,
    *,
    rows: int,
    cols: int,
    min_fraction: float,
) -> list[Rect]:
    photo = crop(frame, grid)
    if photo.size == 0:
        return []
    height, width = photo.shape[:2]
    hsv = cv2.cvtColor(photo, cv2.COLOR_BGR2HSV)
    white = (hsv[:, :, 1] < 45) & (hsv[:, :, 2] > 205)
    col_fraction = white.mean(axis=0)
    row_fraction = white.mean(axis=1)
    xs = _internal_peaks(col_fraction, min_fraction, min_sep=0.6 * width / cols)
    ys = _internal_peaks(row_fraction, min_fraction, min_sep=0.6 * height / rows)
    x_bounds = _bounds(width, cols, xs)
    y_bounds = _bounds(height, rows, ys)
    cells: list[Rect] = []
    for row in range(rows):
        for col in range(cols):
            x0 = x_bounds[col]
            y0 = y_bounds[row]
            cells.append(
                Rect(
                    grid.x + x0,
                    grid.y + y0,
                    x_bounds[col + 1] - x0,
                    y_bounds[row + 1] - y0,
                )
            )
    return cells


def _internal_peaks(score: NDArray[np.floating[Any]], min_fraction: float, min_sep: float) -> list[int]:
    length = int(score.shape[0])
    peaks = _line_peaks(score, min_fraction, min_sep)
    return [peak for peak in peaks if 3 < peak < length - 3]


def _line_peaks(score: NDArray[np.floating[Any]], min_fraction: float, min_sep: float) -> list[int]:
    hits = np.flatnonzero(np.asarray(score) >= min_fraction)
    if hits.size == 0:
        return []
    groups: list[list[int]] = [[int(hits[0])]]
    for value in hits[1:]:
        value = int(value)
        if value - groups[-1][-1] <= 2:
            groups[-1].append(value)
        else:
            groups.append([value])
    centers = [int(round(sum(group) / len(group))) for group in groups]
    kept: list[int] = []
    for center in centers:
        if not kept or center - kept[-1] >= min_sep:
            kept.append(center)
    return kept


def _bounds(length: int, parts: int, peaks: list[int]) -> list[int]:
    if len(peaks) == parts - 1:
        return [0, *peaks, length]
    return [int(round(index * length / parts)) for index in range(parts + 1)]
