"""Run the threaded SO-101 aimbot: perception and arm control in parallel."""

from __future__ import annotations

# temporary work around
import argparse
import os
import threading
import time

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import cv2
import numpy as np
from numpy.typing import NDArray
from pynput import keyboard

from so101_aimbot.config import load_config
from so101_aimbot.control import ArmController, MouseController
from so101_aimbot.perception import Camera
from so101_aimbot.pipeline import Pipeline, Snapshot

WINDOW_NAME = "perception"


def wait_for_enter() -> None:
    print("Robot homed. Press Enter to start...")

    def on_press(key: keyboard.Key | keyboard.KeyCode | None) -> bool | None:
        if key == keyboard.Key.enter:
            return False
        return None

    with keyboard.Listener(on_press=on_press) as listener:
        listener.join()


def draw_overlay(snap: Snapshot, config: dict) -> NDArray[np.uint8]:
    view = snap.frame.copy()
    height, width = view.shape[:2]
    scale = height / float(config.get("reference_height", 540))
    half = int(round(float(config.get("center_check_half_px", 12)) * scale))
    cx = int(round(width / 2.0 + float(config.get("cursor_offset_x", 0.0))))
    cy = int(round(height / 2.0 + float(config.get("cursor_offset_y", 0.0))))
    color = (0, 255, 0) if snap.on_target else (0, 0, 255)
    cv2.rectangle(view, (cx - half, cy - half), (cx + half, cy + half), color, 2)
    if snap.perception is not None and snap.perception.selected is not None:
        target = snap.perception.selected
        cv2.circle(
            view,
            (int(round(target.x)), int(round(target.y))),
            max(3, int(round(target.radius_px))),
            (0, 255, 255),
            2,
        )
    return view


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the threaded SO-101 aimbot.")
    parser.add_argument(
        "--no-display",
        action="store_true",
        help="Disable the OpenCV preview window to minimize CPU/GIL overhead.",
    )
    parser.add_argument(
        "--preview-fps",
        type=float,
        default=15.0,
        help="Max FPS for the OpenCV preview window (default: 15).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    robot_config = load_config("robot")
    arm = ArmController(config=robot_config)
    mouse = MouseController(arm, config=robot_config)
    pipeline: Pipeline | None = None

    try:
        mouse.connect()
        arm.home()
        wait_for_enter()
        pipeline = Pipeline(
            mouse=mouse,
            robot_config=robot_config,
            actuate=True,
        )
        pipeline.start(camera_factory=Camera)

        quit_event = threading.Event()

        def on_quit_press(key: keyboard.Key | keyboard.KeyCode | None) -> None:
            if isinstance(key, keyboard.KeyCode) and key.char == "q":
                quit_event.set()

        quit_listener = keyboard.Listener(on_press=on_quit_press)
        quit_listener.start()

        shown_seq = -1
        shown_full = False
        min_frame_interval = (
            1.0 / max(args.preview_fps, 1.0) if not args.no_display else 0.0
        )
        last_shown_at = 0.0
        while pipeline.running and not quit_event.is_set():
            if args.no_display:
                time.sleep(0.02)
                continue
            now = time.perf_counter()
            if now - last_shown_at >= min_frame_interval:
                snap = pipeline.latest()
                if snap is not None and (
                    snap.seq != shown_seq
                    or (snap.perception is not None and not shown_full)
                ):
                    shown_seq = snap.seq
                    shown_full = snap.perception is not None
                    last_shown_at = now
                    cv2.imshow(
                        WINDOW_NAME,
                        draw_overlay(snap, pipeline.perception_config),
                    )
            cv2.waitKey(1)
        quit_listener.stop()
        pipeline.raise_if_failed()
    except KeyboardInterrupt:
        pass
    finally:
        if pipeline is not None:
            pipeline.stop()
            # The control thread finishes its current move before exiting;
            # the perception thread releases the camera itself.
            pipeline.join(timeout=10.0)
        arm.disconnect()
        if not args.no_display:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
