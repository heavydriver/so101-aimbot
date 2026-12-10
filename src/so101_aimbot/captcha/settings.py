"""Defaults for the captcha runner. YAML overrides these key by key."""

from __future__ import annotations

from typing import Any

DEFAULTS: dict[str, Any] = {
    "cursor_hsv_lower": [145, 100, 100],
    "cursor_hsv_upper": [175, 255, 255],
    "min_cursor_area_px": 40,
    "cursor_cover_margin_px": 12,
    "header_hsv_lower": [95, 80, 80],
    "header_hsv_upper": [125, 255, 255],
    "header_min_width_px": 160,
    "header_min_aspect": 4.0,
    "grid_rows": 4,
    "grid_cols": 4,
    "grid_line_min_fraction": 0.55,
    "checkbox_min_px": 16,
    "checkbox_max_px": 90,
    "checkbox_wait_s": 2.0,
    "click_inset_px": 8,
    "max_corrections": 3,
    "frame_delay_s": 0.05,
    "model_url": "http://127.0.0.1:11434/api/chat",
    "model": "gemma3:4b",
    "request_timeout_s": 120,
}


def resolve_config(config: dict[str, Any] | None) -> dict[str, Any]:
    """Return defaults with `config` applied on top. Nested lists are not merged."""
    merged = dict(DEFAULTS)
    if config:
        merged.update(config)
    return merged
