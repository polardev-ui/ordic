import cv2
import numpy as np
from typing import Dict, Any, List


class Visualizer:
    def __init__(self, frame_width: int, frame_height: int):
        self.frame_width = frame_width
        self.frame_height = frame_height

    def visualize_fingertips(self, frame: np.ndarray, hand_data: Dict[str, Any], radius: int = 8, color: tuple = (0, 255, 0)) -> np.ndarray:
        output_frame = frame.copy()

        for hand in hand_data.get("hands", []):
            finger_positions = hand.get("finger_positions", {})

            for finger_name, finger_data in finger_positions.items():
                x = int(finger_data["x"] * self.frame_width)
                y = int(finger_data["y"] * self.frame_height)

                cv2.circle(output_frame, (x, y), radius, color, -1)
                cv2.putText(
                    output_frame,
                    finger_name,
                    (x + 10, y + 5),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    color,
                    1,
                )

        return output_frame

    def visualize_hand_skeleton(self, frame: np.ndarray, hand_data: Dict[str, Any], color: tuple = (0, 255, 0), thickness: int = 2) -> np.ndarray:
        output_frame = frame.copy()

        connections = [
            (0, 1), (1, 2), (2, 3), (3, 4),
            (0, 5), (5, 6), (6, 7), (7, 8),
            (0, 9), (9, 10), (10, 11), (11, 12),
            (0, 13), (13, 14), (14, 15), (15, 16),
            (0, 17), (17, 18), (18, 19), (19, 20),
        ]

        for hand in hand_data.get("hands", []):
            landmarks = hand.get("landmarks", [])

            for start_idx, end_idx in connections:
                if start_idx < len(landmarks) and end_idx < len(landmarks):
                    start = landmarks[start_idx]
                    end = landmarks[end_idx]

                    start_x = int(start["x"] * self.frame_width)
                    start_y = int(start["y"] * self.frame_height)
                    end_x = int(end["x"] * self.frame_width)
                    end_y = int(end["y"] * self.frame_height)

                    cv2.line(output_frame, (start_x, start_y), (end_x, end_y), color, thickness)

            for landmark in landmarks:
                x = int(landmark["x"] * self.frame_width)
                y = int(landmark["y"] * self.frame_height)
                cv2.circle(output_frame, (x, y), 4, (255, 0, 0), -1)

        return output_frame

    def visualize_hand_mesh(self, frame: np.ndarray, hand_data: Dict[str, Any], color: tuple = (200, 200, 200), fill_alpha: float = 0.3) -> np.ndarray:
        output_frame = frame.copy()

        for hand in hand_data.get("hands", []):
            landmarks = hand.get("landmarks", [])

            if len(landmarks) >= 21:
                points = []
                for landmark in landmarks:
                    x = int(landmark["x"] * self.frame_width)
                    y = int(landmark["y"] * self.frame_height)
                    points.append([x, y])

                points = np.array(points, dtype=np.int32)

                overlay = output_frame.copy()
                cv2.fillPoly(overlay, [points[[0, 1, 2, 3, 4]]], color)
                cv2.fillPoly(overlay, [points[[0, 5, 6, 7, 8]]], color)
                cv2.fillPoly(overlay, [points[[0, 9, 10, 11, 12]]], color)
                cv2.fillPoly(overlay, [points[[0, 13, 14, 15, 16]]], color)
                cv2.fillPoly(overlay, [points[[0, 17, 18, 19, 20]]], color)

                output_frame = cv2.addWeighted(overlay, fill_alpha, output_frame, 1 - fill_alpha, 0)

        return output_frame

    def visualize_combined(self, frame: np.ndarray, hand_data: Dict[str, Any]) -> np.ndarray:
        output_frame = frame.copy()
        output_frame = self.visualize_hand_mesh(output_frame, hand_data, color=(100, 100, 200), fill_alpha=0.2)
        output_frame = self.visualize_hand_skeleton(output_frame, hand_data, color=(0, 255, 0), thickness=2)
        output_frame = self.visualize_fingertips(output_frame, hand_data, radius=6, color=(255, 0, 0))
        return output_frame

    def draw_hand_info(self, frame: np.ndarray, hand_data: Dict[str, Any]) -> np.ndarray:
        output_frame = frame.copy()
        y_offset = 30

        cv2.putText(
            output_frame,
            f"Hands Detected: {hand_data['hands_detected']}",
            (10, y_offset),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
        )

        for hand_idx, hand in enumerate(hand_data.get("hands", [])):
            y_offset += 30
            cv2.putText(
                output_frame,
                f"{hand['hand_label']} Hand | Conf: {hand['confidence']:.2f}",
                (10, y_offset),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                1,
            )

        return output_frame

    def draw_mode_text(self, frame: np.ndarray, mode: str) -> np.ndarray:
        output_frame = frame.copy()
        cv2.putText(
            output_frame,
            f"Mode: {mode}",
            (10, frame.shape[0] - 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
        )
        return output_frame
