"""Run the threaded SO-101 aimbot: perception and arm control in parallel."""

from __future__ import annotations

# temporary work around
import os
import threading

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import cv2
import numpy as np
from numpy.typing import NDArray
from pynput import keyboard

from so101_aimbot.config import load_config
from so101_aimbot.control import ArmController, MouseController
from so101_aimbot.perception import Camera
from so101_aimbot.pipeline import Pipeline, Snapshot
from so101_aimbot.eval import SessionInfo

WINDOW_NAME = "SO-101 Aimbot"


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
    if(config.get(cursor_mode := "cursor_mode", "detect") == "detect"):
        if snap.perception is not None and snap.perception.cursor is not None:
            cursor = snap.perception.cursor
            cv2.drawMarker(
                view,
                (int(round(cursor.x)), int(round(cursor.y))),
                (0, 0, 255),
                cv2.MARKER_CROSS,
                24,
                2,
            )
    else:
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


def main() -> None:
    robot_config = load_config("robot")
    mouse_config = load_config("mouse")
    arm = ArmController(config=robot_config)
    mouse = MouseController(arm, robot_config=robot_config, mouse_config=mouse_config)
    pipeline: Pipeline | None = None
    actuate = not bool(robot_config.get("dry_run"), False);
    session_type = "run_aimbot"
    if(not actuate)
        session_type = "dry_run"

    session_info = SessionInfo(session_type=session_type)
    try:
        mouse.connect()
        arm.home()
        wait_for_enter()
        pipeline = Pipeline(
            mouse=mouse,
            robot_config=robot_config,
            actuate=actuate,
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
        while pipeline.running and not quit_event.is_set():
            snap = pipeline.latest()
            if snap is not None and (
                snap.seq != shown_seq
                or (snap.perception is not None and not shown_full)
            ):
                shown_seq = snap.seq
                shown_full = snap.perception is not None
                cv2.imshow(WINDOW_NAME, draw_overlay(snap, pipeline.perception_config))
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
        SessionInfo.end_session()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
