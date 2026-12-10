"""Solve the Street Captcha on the display monitor with the SO-101 mouse.

The debug window is placed at the top-left of the primary monitor. Keep the
captcha on the monitor in configs/camera.yaml so this window does not cover it.
Press q to stop.
"""

from __future__ import annotations

import threading

import cv2
import numpy as np
from numpy.typing import NDArray
from pynput import keyboard

from so101_aimbot.captcha.cursor import ensure_dpi_aware, grab_with_cursor
from so101_aimbot.captcha.decide import decide_tiles
from so101_aimbot.captcha.runner import CaptchaRunner
from so101_aimbot.captcha.widget import Rect
from so101_aimbot.config import load_config
from so101_aimbot.control import ArmController, MouseController
from so101_aimbot.perception import Camera

WINDOW_NAME = "captcha"


def wait_for_enter() -> None:
    print("Robot homed. Press Enter to start...")

    def on_press(key: keyboard.Key | keyboard.KeyCode | None) -> bool | None:
        if key == keyboard.Key.enter:
            return False
        return None

    with keyboard.Listener(on_press=on_press) as listener:
        listener.join()


def draw_overlay(runner: CaptchaRunner) -> NDArray[np.uint8]:
    assert runner.frame is not None
    view = runner.frame.copy()
    challenge = runner.challenge
    chosen = set(runner.decision.cells) if runner.decision is not None else set()
    if challenge is not None:
        _box(view, challenge.header, (255, 160, 0), 2)
        for index, cell in enumerate(challenge.cells, start=1):
            color = (0, 200, 0) if index in chosen else (170, 170, 170)
            _box(view, cell, color, 1)
        _box(view, challenge.verify, (255, 80, 0), 2)
    if runner.checkbox is not None:
        _box(view, runner.checkbox, (0, 200, 255), 2)
    if runner.target is not None:
        _box(view, runner.target[1], (0, 255, 255), 2)
    if runner.cursor is not None:
        point = (int(round(runner.cursor.x)), int(round(runner.cursor.y)))
        cv2.drawMarker(view, point, (255, 0, 255), cv2.MARKER_CROSS, 28, 2)
    label = runner.status or "looking"
    if runner.decision is not None and runner.decision.object_name:
        label = f"{label}  {runner.decision.object_name}"
    cv2.putText(view, label, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    return view


def _box(view: NDArray[np.uint8], rect: Rect, color: tuple[int, int, int], thickness: int) -> None:
    cv2.rectangle(
        view,
        (rect.x, rect.y),
        (rect.x + rect.w, rect.y + rect.h),
        color,
        thickness,
    )


def main() -> None:
    ensure_dpi_aware()
    robot_config = load_config("robot")
    captcha_config = load_config("captcha")
    arm = ArmController(config=robot_config)
    mouse = MouseController(arm, config=robot_config)
    camera: Camera | None = None

    try:
        mouse.connect()
        arm.home()
        wait_for_enter()
        camera = Camera()
        opened = camera

        def decider(
            header: NDArray[np.uint8],
            grid: NDArray[np.uint8],
            cells: list[Rect],
            origin: tuple[int, int],
        ):
            return decide_tiles(
                header,
                grid,
                cells,
                grid_origin=origin,
                config=captcha_config,
            )

        runner = CaptchaRunner(
            mouse=mouse,
            grab=lambda: grab_with_cursor(opened),
            decider=decider,
            config=captcha_config,
        )
        quit_event = threading.Event()

        def on_quit_press(key: keyboard.Key | keyboard.KeyCode | None) -> None:
            if isinstance(key, keyboard.KeyCode) and key.char == "q":
                quit_event.set()

        quit_listener = keyboard.Listener(on_press=on_quit_press)
        quit_listener.start()
        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
        cv2.moveWindow(WINDOW_NAME, 0, 0)

        while not runner.finished and not quit_event.is_set():
            runner.step()
            if runner.frame is not None:
                cv2.imshow(WINDOW_NAME, draw_overlay(runner))
            if cv2.waitKey(1) & 0xFF == ord("q"):
                quit_event.set()
                break
        quit_listener.stop()
        if not quit_event.is_set():
            runner.raise_if_failed()
    except KeyboardInterrupt:
        pass
    finally:
        if camera is not None:
            camera.release()
        arm.disconnect()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
