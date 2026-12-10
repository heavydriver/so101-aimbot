"""Screen captcha solver driven by the SO-101 mouse."""

from so101_aimbot.captcha.cursor import grab_with_cursor, locate_cursor, paint_system_cursor
from so101_aimbot.captcha.decide import Decision, decide_tiles, parse_decision
from so101_aimbot.captcha.runner import CaptchaRunner, plan_aim
from so101_aimbot.captcha.widget import Challenge, Rect, find_challenge, find_checkbox

__all__ = [
    "CaptchaRunner",
    "Challenge",
    "Decision",
    "Rect",
    "decide_tiles",
    "find_challenge",
    "find_checkbox",
    "grab_with_cursor",
    "locate_cursor",
    "paint_system_cursor",
    "parse_decision",
    "plan_aim",
]
