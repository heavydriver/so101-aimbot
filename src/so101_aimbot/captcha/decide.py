"""Ask a local vision model which numbered cells match the captcha."""

from __future__ import annotations

import base64
import json
import re
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Callable

import cv2
import numpy as np
from numpy.typing import NDArray

from so101_aimbot.captcha.settings import resolve_config
from so101_aimbot.captcha.widget import Rect

_PROMPT = (
    "The first image is a captcha instruction. The second image is a {rows} by {cols} "
    "photo grid. Each cell is numbered in row-major order, starting at 1 in the top-left. "
    "Select every cell that contains any part of the requested object. "
    'Reply with JSON only: {{"object": "<object name>", "cells": [1, 2]}}. '
    "Use an empty list when no cell matches."
)


@dataclass(frozen=True, slots=True)
class Decision:
    """What the model says to click. `cells` is 1-based and row-major."""

    object_name: str
    cells: list[int]


def decide_tiles(
    header: NDArray[np.uint8],
    grid: NDArray[np.uint8],
    cells: list[Rect],
    *,
    grid_origin: tuple[int, int],
    config: dict[str, Any] | None = None,
    opener: Callable[..., Any] = urllib.request.urlopen,
) -> Decision:
    """Send the header and a numbered grid. Retry once if the JSON is unusable."""
    cfg = resolve_config(config)
    stamped = _fit(stamp_numbers(grid, cells, grid_origin))
    header_jpg = _fit(header)
    last: Exception | None = None
    for _attempt in range(2):
        try:
            text = _query(header_jpg, stamped, cells, cfg, opener)
            return parse_decision(text)
        except (json.JSONDecodeError, ValueError, KeyError, urllib.error.URLError, TimeoutError) as error:
            last = error
    assert last is not None
    raise RuntimeError(f"captcha model did not return tile JSON: {last}") from last


def parse_decision(text: str) -> Decision:
    """Pull `{"object", "cells"}` out of a model reply.

    Cell numbers are 1-based. Zeros, duplicates, and unusable values are dropped
    or rejected so a garbled reply can be retried.
    """
    data = _extract_json(text)
    raw = data.get("cells")
    if not isinstance(raw, list):
        raise ValueError("decision JSON needs a cells list")
    cells: list[int] = []
    for item in raw:
        value = _as_cell(item)
        if value > 0 and value not in cells:
            cells.append(value)
    name = data.get("object", data.get("prompt", ""))
    if not isinstance(name, str):
        name = str(name)
    return Decision(object_name=name.strip(), cells=cells)


def stamp_numbers(
    grid: NDArray[np.uint8],
    cells: list[Rect],
    origin: tuple[int, int],
) -> NDArray[np.uint8]:
    """Burn 1-based indices into the corner of each cell."""
    view = grid.copy()
    ox, oy = origin
    height, width = view.shape[:2]
    for number, cell in enumerate(cells, start=1):
        x = int(round(cell.x - ox)) + 6
        y = int(round(cell.y - oy)) + 22
        if not (0 <= x < width and 0 <= y < height):
            continue
        label = str(number)
        origin_px = (x, y)
        cv2.putText(view, label, origin_px, cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(view, label, origin_px, cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1, cv2.LINE_AA)
    return view


def _query(
    header: NDArray[np.uint8],
    grid: NDArray[np.uint8],
    cells: list[Rect],
    cfg: dict[str, Any],
    opener: Callable[..., Any],
) -> str:
    cols = max(1, int(cfg["grid_cols"]))
    rows = max(1, len(cells) // cols) if cells else int(cfg["grid_rows"])
    body = {
        "model": str(cfg["model"]),
        "stream": False,
        "format": "json",
        "options": {"temperature": 0},
        "messages": [
            {
                "role": "user",
                "content": _PROMPT.format(rows=rows, cols=cols),
                "images": [_jpeg_b64(header), _jpeg_b64(grid)],
            }
        ],
    }
    request = urllib.request.Request(
        str(cfg["model_url"]),
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    timeout = float(cfg["request_timeout_s"])
    with opener(request, timeout=timeout) as response:
        payload = json.loads(response.read().decode("utf-8"))
    if isinstance(payload.get("message"), dict) and "content" in payload["message"]:
        content = payload["message"]["content"]
    elif "response" in payload:
        content = payload["response"]
    else:
        raise KeyError("model response has no message content")
    if not isinstance(content, str) or not content.strip():
        raise ValueError("model response content is empty")
    return content


def _extract_json(text: str) -> dict[str, Any]:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?", "", cleaned, count=1).strip()
        cleaned = re.sub(r"```$", "", cleaned).strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("no JSON object in model output")
    data = json.loads(cleaned[start : end + 1])
    if not isinstance(data, dict):
        raise ValueError("model JSON must be an object")
    return data


def _as_cell(item: object) -> int:
    if isinstance(item, bool) or item is None:
        raise ValueError("cell index is not a number")
    if isinstance(item, float):
        if not item.is_integer():
            raise ValueError("cell index is not a whole number")
        return int(item)
    if isinstance(item, int):
        return item
    if isinstance(item, str) and re.fullmatch(r"-?\d+", item.strip()):
        return int(item.strip())
    raise ValueError("cell index is not a number")


def _fit(image: NDArray[np.uint8], max_side: int = 768) -> NDArray[np.uint8]:
    height, width = image.shape[:2]
    longest = max(height, width, 1)
    if longest <= max_side:
        return image
    scale = max_side / float(longest)
    size = (max(1, int(round(width * scale))), max(1, int(round(height * scale))))
    return cv2.resize(image, size, interpolation=cv2.INTER_AREA)


def _jpeg_b64(image: NDArray[np.uint8]) -> str:
    ok, encoded = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    if not ok:
        raise ValueError("could not encode captcha image")
    return base64.b64encode(encoded.tobytes()).decode("ascii")
