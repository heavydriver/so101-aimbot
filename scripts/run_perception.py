"""Debug viewer for the screen camera / clip (perception only)."""

from __future__ import annotations

import cv2
import numpy as np

from so101_aimbot.config import load_config
from so101_aimbot.perception import Camera
from so101_aimbot.pipeline import Pipeline
from so101_aimbot.types import PerceptionResult, MouseCommand
from so101_aimbot.eval.session import SessionInfo

def main() -> None:
    cam = Camera()
    session_info = SessionInfo(session_type="run_perception")
    perception_config = load_config("perception")
    mouse_config = load_config("mouse")
    pipeline = Pipeline(
        session_info=session_info,
        perception_config=perception_config,
        mouse_config=mouse_config,
        actuate=False)
    
    
        
    try:
        while True:
            frame = cam.read()
            bundle, result = pipeline.perceive(frame)
            planned_command = pipeline.plan_perception(result)
            
            raw = frame.copy()
            if pipeline._corners is not None:
                quad = pipeline._corners.astype(np.int32).reshape(-1, 1, 2)
                cv2.polylines(raw, [quad], True, (0, 255, 0), 2)

            view = bundle.warped if bundle.warped is not None else raw
            overlay = _draw_result(view, result, planned_command)
            # cv2.imshow("camera", raw)
            cv2.imshow("perception", overlay)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        pipeline.end_session()
        cam.release()
        cv2.destroyAllWindows()


def _draw_result(frame: np.ndarray, result: PerceptionResult, planned_command: MouseCommand) -> np.ndarray:
    view = frame.copy()
    extra_labels = []
    for target in result.targets:
        center = (int(round(target.x)), int(round(target.y)))
        color = (0, 255, 255) if result.selected is target else (0, 255, 0)
        radius = max(1, int(round(target.radius_px)))
        cv2.circle(view, center, radius, color, 2)
        extra_labels.append(f"x:{target.x} y:{target.y} theta_x: {target.theta_x} theta_y: {target.theta_y} ")
    if result.cursor is not None:
        cursor = (int(round(result.cursor.x)), int(round(result.cursor.y)))
        cv2.drawMarker(view, cursor, (0, 0, 255), cv2.MARKER_CROSS, 24, 2)
        if planned_command is not None:
            extra_labels.append(f"dx: {planned_command.dx}  dy: {planned_command.dy}    click: {planned_command.click} at: {planned_command.executed_at}")
            command_target = (round(result.cursor.x + planned_command.dx), round(result.cursor.y + planned_command.dy))
            cv2.drawMarker(view, command_target, (255,0,0), cv2.MARKER_DIAMOND, 12,2)
    label = f"targets {len(result.targets)}"
    if result.cursor is not None:
        label += f"  cursor ({result.cursor.x:.0f}, {result.cursor.y:.0f})"
        if(result.cursor.debug):
            for key, value in result.cursor.debug.items():
                cv2.putText(view, f" {key} {value}", (12, 48 + 20 * list(result.cursor.debug.keys()).index(key)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(
        view, label, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2
    )
    lineCount = 0
    for extra_label in extra_labels:
        lineCount += 1
        cv2.putText(
            view, extra_label, (12, 28 + (20*lineCount)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255,240,240), 1
            )
    return view


if __name__ == "__main__":
    main()
