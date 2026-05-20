import cv2
import numpy as np
from typing import Dict, List, Tuple, Optional
import warnings


_yolo_available = False
try:
    from ultralytics import YOLOWorld
    _yolo_available = True
except ImportError as e:
    warnings.warn(f"YOLO-World not available ({e}), will use OpenCV fallback")


class HandTracker:
    def __init__(self, max_hands: int = 2, min_detection_confidence: float = 0.35, min_tracking_confidence: float = 0.5):
        self.max_hands = max_hands
        self.min_detection_confidence = min_detection_confidence
        self.min_tracking_confidence = min_tracking_confidence
        self.use_yolo = False
        self._yolo_model = None
        self.backend_name = "opencv-contour"
        
        if _yolo_available:
            try:
                import ssl
                ssl._create_default_https_context = ssl._create_unverified_context
                self._yolo_model = YOLOWorld('yolov8s-world.pt')
                self._yolo_model.set_classes(['hand'])
                self.backend_name = "yolov8-world-hand"
                self.use_yolo = True
            except Exception as e:
                warnings.warn(f"Could not initialize YOLO-World: {type(e).__name__}: {e}, using OpenCV fallback")
                self.use_yolo = False
        
        self.landmark_names = [
            "WRIST",
            "THUMB_CMC", "THUMB_MCP", "THUMB_IP", "THUMB_TIP",
            "INDEX_FINGER_MCP", "INDEX_FINGER_PIP", "INDEX_FINGER_DIP", "INDEX_FINGER_TIP",
            "MIDDLE_FINGER_MCP", "MIDDLE_FINGER_PIP", "MIDDLE_FINGER_DIP", "MIDDLE_FINGER_TIP",
            "RING_FINGER_MCP", "RING_FINGER_PIP", "RING_FINGER_DIP", "RING_FINGER_TIP",
            "PINKY_MCP", "PINKY_PIP", "PINKY_DIP", "PINKY_TIP",
        ]

    def process_frame(self, frame: np.ndarray) -> Dict:
        hand_data = {
            "hands": [],
            "frame_width": frame.shape[1],
            "frame_height": frame.shape[0],
            "hands_detected": 0,
        }

        if self.use_yolo and self._yolo_model is not None:
            detections = self._detect_hands_yolo(frame)
        else:
            detections = self._detect_hands_opencv(frame)

        hand_data["hands_detected"] = len(detections)
        for hand_idx, detection in enumerate(detections):
            hand_data["hands"].append(self._build_hand_info(frame, hand_idx, detection))

        return hand_data

    def _detect_hands_yolo(self, frame: np.ndarray) -> List[Dict]:
        try:
            result = self._yolo_model(frame, verbose=False)
            detections: List[Dict] = []

            if not result:
                return []

            prediction = result[0]
            boxes = prediction.boxes
            if boxes is None or len(boxes.xyxy) == 0:
                return []

            for hand_idx in range(min(len(boxes.xyxy), self.max_hands)):
                bbox_xyxy = boxes.xyxy[hand_idx]
                bbox = bbox_xyxy.cpu().numpy() if hasattr(bbox_xyxy, 'cpu') else np.asarray(bbox_xyxy)
                confidence = float(boxes.conf[hand_idx].item() if hasattr(boxes.conf[hand_idx], 'item') else boxes.conf[hand_idx])
                if confidence < self.min_detection_confidence:
                    continue

                landmarks = self._bbox_to_landmarks(bbox, frame)

                detections.append(
                    {
                        "confidence": confidence,
                        "landmarks": landmarks,
                        "bbox": tuple(map(float, bbox.tolist())),
                    }
                )

            return detections
        except Exception as e:
            warnings.warn(f"YOLO inference error: {type(e).__name__}: {e}, falling back to OpenCV")
            self.use_yolo = False
            return self._detect_hands_opencv(frame)

    def _bbox_to_landmarks(self, bbox: np.ndarray, frame: np.ndarray) -> List[Dict]:
        frame_height, frame_width = frame.shape[:2]
        x1, y1, x2, y2 = [float(v) for v in bbox.tolist()]
        width = max(1.0, x2 - x1)
        height = max(1.0, y2 - y1)

        def to_landmark(index: int, name: str, x: float, y: float, visibility: float = 1.0) -> Dict:
            return {
                "index": index,
                "name": name,
                "x": float(np.clip(x / frame_width, 0.0, 1.0)),
                "y": float(np.clip(y / frame_height, 0.0, 1.0)),
                "z": 0.0,
                "visibility": visibility,
            }

        wrist_x = x1 + width * 0.50
        wrist_y = y2
        palm_y = y1 + height * 0.68
        tip_y = y1 + height * 0.18

        finger_xs = [
            x1 + width * 0.15,
            x1 + width * 0.32,
            x1 + width * 0.50,
            x1 + width * 0.68,
            x1 + width * 0.85,
        ]
        mcp_y = y1 + height * 0.62
        pip_y = y1 + height * 0.48
        dip_y = y1 + height * 0.33

        landmarks = [to_landmark(0, self.landmark_names[0], wrist_x, wrist_y)]

        finger_groups = [
            [
                (1, self.landmark_names[1], x1 + width * 0.42, palm_y),
                (2, self.landmark_names[2], x1 + width * 0.35, y1 + height * 0.52),
                (3, self.landmark_names[3], x1 + width * 0.28, y1 + height * 0.38),
                (4, self.landmark_names[4], x1 + width * 0.22, tip_y),
            ],
            [
                (5, self.landmark_names[5], finger_xs[1], mcp_y),
                (6, self.landmark_names[6], finger_xs[1], pip_y),
                (7, self.landmark_names[7], finger_xs[1], dip_y),
                (8, self.landmark_names[8], finger_xs[1], tip_y),
            ],
            [
                (9, self.landmark_names[9], finger_xs[2], mcp_y),
                (10, self.landmark_names[10], finger_xs[2], pip_y),
                (11, self.landmark_names[11], finger_xs[2], dip_y),
                (12, self.landmark_names[12], finger_xs[2], tip_y),
            ],
            [
                (13, self.landmark_names[13], finger_xs[3], mcp_y),
                (14, self.landmark_names[14], finger_xs[3], pip_y),
                (15, self.landmark_names[15], finger_xs[3], dip_y),
                (16, self.landmark_names[16], finger_xs[3], tip_y),
            ],
            [
                (17, self.landmark_names[17], finger_xs[4], mcp_y),
                (18, self.landmark_names[18], finger_xs[4], pip_y),
                (19, self.landmark_names[19], finger_xs[4], dip_y),
                (20, self.landmark_names[20], finger_xs[4], tip_y),
            ],
        ]

        for finger in finger_groups:
            for index, name, x, y in finger:
                landmarks.append(to_landmark(index, name, x, y))

        landmarks.sort(key=lambda item: item["index"])
        return landmarks

    def _detect_hands_opencv(self, frame: np.ndarray) -> List[Dict]:
        skin_mask = self._build_skin_mask(frame)
        if skin_mask is None:
            return []

        contours = self._find_contours(skin_mask)
        if not contours:
            return []

        frame_area = float(frame.shape[0] * frame.shape[1])
        min_area = max(1200.0, frame_area * 0.006)
        detections: List[Dict] = []

        for contour in sorted(contours, key=cv2.contourArea, reverse=True):
            area = float(cv2.contourArea(contour))
            if area < min_area:
                continue

            hull = cv2.convexHull(contour)
            hull_area = float(cv2.contourArea(hull)) if len(hull) >= 3 else area
            solidity = area / hull_area if hull_area > 0 else 0.0
            bbox = cv2.boundingRect(contour)
            extent = area / float(bbox[2] * bbox[3]) if bbox[2] and bbox[3] else 0.0

            confidence = self._estimate_confidence(area, frame_area, solidity, extent)
            if confidence < self.min_detection_confidence:
                continue

            landmarks = self._estimate_landmarks(frame, contour, hull, confidence)
            if landmarks is None:
                continue

            detections.append(
                {
                    "contour": contour,
                    "bbox": bbox,
                    "confidence": confidence,
                    "landmarks": landmarks,
                }
            )

            if len(detections) >= self.max_hands:
                break

        return detections

    def _build_skin_mask(self, frame: np.ndarray) -> Optional[np.ndarray]:
        blurred = cv2.GaussianBlur(frame, (7, 7), 0)
        hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)
        ycrcb = cv2.cvtColor(blurred, cv2.COLOR_BGR2YCrCb)

        hsv_mask = cv2.inRange(hsv, (0, 20, 45), (50, 180, 255))
        ycrcb_mask = cv2.inRange(ycrcb, (0, 133, 77), (255, 173, 127))
        skin_mask = cv2.bitwise_and(hsv_mask, ycrcb_mask)

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        skin_mask = cv2.morphologyEx(skin_mask, cv2.MORPH_OPEN, kernel, iterations=1)
        skin_mask = cv2.morphologyEx(skin_mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        skin_mask = cv2.dilate(skin_mask, kernel, iterations=1)
        return skin_mask

    def _find_contours(self, mask: np.ndarray) -> List[np.ndarray]:
        contours_info = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if len(contours_info) == 2:
            contours = contours_info[0]
        else:
            contours = contours_info[1]
        return contours

    def _estimate_confidence(self, area: float, frame_area: float, solidity: float, extent: float) -> float:
        area_score = min(1.0, area / (frame_area * 0.04))
        solidity_score = float(np.clip(solidity, 0.0, 1.0))
        extent_score = float(np.clip(extent, 0.0, 1.0))
        confidence = 0.22 + (0.46 * area_score) + (0.20 * solidity_score) + (0.12 * extent_score)
        return float(np.clip(confidence, 0.0, 0.99))

    def _estimate_landmarks(self, frame: np.ndarray, contour: np.ndarray, hull: np.ndarray, confidence: float) -> Optional[List[Dict]]:
        centroid = self._contour_centroid(contour)
        if centroid is None:
            return None

        wrist_point = self._find_wrist_point(contour)
        candidates = self._collect_fingertip_candidates(contour, hull, centroid, wrist_point)
        if len(candidates) < 5:
            candidates = self._merge_candidates(candidates, self._rank_contour_points(contour, centroid, wrist_point))

        if len(candidates) < 5:
            return None

        selected_tips = sorted(candidates[:5], key=lambda point: point[0])
        landmarks = self._build_landmark_chain(frame, wrist_point, centroid, selected_tips)
        return landmarks if len(landmarks) == 21 else None

    def _contour_centroid(self, contour: np.ndarray) -> Optional[Tuple[float, float]]:
        moments = cv2.moments(contour)
        if moments["m00"] == 0:
            return None
        return float(moments["m10"] / moments["m00"]), float(moments["m01"] / moments["m00"])

    def _find_wrist_point(self, contour: np.ndarray) -> Tuple[float, float]:
        bottom_index = int(np.argmax(contour[:, :, 1]))
        bottom_point = contour[bottom_index][0]
        return float(bottom_point[0]), float(bottom_point[1])

    def _collect_fingertip_candidates(
        self,
        contour: np.ndarray,
        hull: np.ndarray,
        centroid: Tuple[float, float],
        wrist_point: Tuple[float, float],
    ) -> List[Tuple[float, float]]:
        candidates: List[Tuple[float, float]] = []
        hull_points = hull.reshape(-1, 2)
        centroid_x, centroid_y = centroid

        for x, y in hull_points:
            x_f = float(x)
            y_f = float(y)
            distance = float(np.hypot(x_f - centroid_x, y_f - centroid_y))
            height_bonus = max(0.0, centroid_y - y_f)
            candidates.append((distance + (height_bonus * 0.6), (x_f, y_f)))

        hull_indices = cv2.convexHull(contour, returnPoints=False)
        if hull_indices is not None and len(hull_indices) > 3:
            defects = cv2.convexityDefects(contour, hull_indices)
            if defects is not None:
                for start_idx, end_idx, far_idx, depth in defects[:, 0]:
                    if depth < 1800:
                        continue

                    for point in (contour[start_idx][0], contour[end_idx][0], contour[far_idx][0]):
                        x_f = float(point[0])
                        y_f = float(point[1])
                        distance = float(np.hypot(x_f - centroid_x, y_f - centroid_y))
                        if y_f < wrist_point[1] - 5:
                            candidates.append((distance + 20.0, (x_f, y_f)))

        return [point for _, point in sorted(candidates, key=lambda item: item[0], reverse=True)]

    def _rank_contour_points(
        self,
        contour: np.ndarray,
        centroid: Tuple[float, float],
        wrist_point: Tuple[float, float],
    ) -> List[Tuple[float, float]]:
        centroid_x, centroid_y = centroid
        ranked: List[Tuple[float, float]] = []

        for point in contour[:, 0, :]:
            x_f = float(point[0])
            y_f = float(point[1])
            distance = float(np.hypot(x_f - centroid_x, y_f - centroid_y))
            score = distance + max(0.0, centroid_y - y_f) * 0.4 + max(0.0, wrist_point[1] - y_f) * 0.1
            ranked.append((score, (x_f, y_f)))

        ranked.sort(key=lambda item: item[0], reverse=True)
        return [point for _, point in ranked]

    def _merge_candidates(
        self,
        primary: List[Tuple[float, float]],
        secondary: List[Tuple[float, float]],
    ) -> List[Tuple[float, float]]:
        merged = list(primary)

        def is_duplicate(candidate: Tuple[float, float]) -> bool:
            return any(np.hypot(candidate[0] - point[0], candidate[1] - point[1]) < 18.0 for point in merged)

        for point in secondary:
            if not is_duplicate(point):
                merged.append(point)
            if len(merged) >= 8:
                break

        return merged

    def _build_landmark_chain(
        self,
        frame: np.ndarray,
        wrist_point: Tuple[float, float],
        centroid: Tuple[float, float],
        tips: List[Tuple[float, float]],
    ) -> List[Dict]:
        frame_width = float(frame.shape[1])
        frame_height = float(frame.shape[0])
        wrist = np.array(wrist_point, dtype=np.float32)
        centroid_point = np.array(centroid, dtype=np.float32)
        landmarks: List[Dict] = []

        landmarks.append(self._make_landmark(0, self.landmark_names[0], wrist, frame_width, frame_height, 0.0))

        fractions = [0.25, 0.5, 0.75, 1.0]
        for finger_index, tip_point in enumerate(tips):
            tip = np.array(tip_point, dtype=np.float32)
            base = wrist * 0.65 + centroid_point * 0.35
            direction = tip - base

            start_index = 1 + (finger_index * 4)
            for offset, fraction in enumerate(fractions):
                landmark_index = start_index + offset
                if landmark_index >= len(self.landmark_names):
                    continue

                point = base + (direction * fraction)
                z_value = float(-np.linalg.norm(point - centroid_point) / max(frame_width, frame_height))
                landmarks.append(self._make_landmark(landmark_index, self.landmark_names[landmark_index], point, frame_width, frame_height, z_value))

        return landmarks

    def _make_landmark(
        self,
        landmark_index: int,
        landmark_name: str,
        point: np.ndarray,
        frame_width: float,
        frame_height: float,
        z_value: float,
    ) -> Dict:
        return {
            "index": landmark_index,
            "name": landmark_name,
            "x": float(np.clip(point[0] / frame_width, 0.0, 1.0)),
            "y": float(np.clip(point[1] / frame_height, 0.0, 1.0)),
            "z": z_value,
            "visibility": 1.0,
        }

    def _build_hand_info(self, frame: np.ndarray, hand_idx: int, detection: Dict) -> Dict:
        landmarks = detection["landmarks"]
        return {
            "hand_id": hand_idx,
            "hand_label": "Hand",
            "confidence": detection["confidence"],
            "landmarks": landmarks,
            "finger_positions": self._extract_finger_tips(landmarks),
            "hand_center": self._calculate_hand_center(landmarks),
            "hand_size": self._calculate_hand_size(landmarks),
        }

    def _extract_finger_tips(self, landmarks: List[Dict]) -> Dict:
        if len(landmarks) < 21:
            return {}

        return {
            "THUMB": landmarks[4],
            "INDEX": landmarks[8],
            "MIDDLE": landmarks[12],
            "RING": landmarks[16],
            "PINKY": landmarks[20],
        }

    def _calculate_hand_center(self, landmarks: List[Dict]) -> Dict:
        x_coords = [landmark["x"] for landmark in landmarks]
        y_coords = [landmark["y"] for landmark in landmarks]
        z_coords = [landmark["z"] for landmark in landmarks]

        return {
            "x": float(np.mean(x_coords)),
            "y": float(np.mean(y_coords)),
            "z": float(np.mean(z_coords)),
        }

    def _calculate_hand_size(self, landmarks: List[Dict]) -> float:
        x_coords = [landmark["x"] for landmark in landmarks]
        y_coords = [landmark["y"] for landmark in landmarks]

        width = max(x_coords) - min(x_coords)
        height = max(y_coords) - min(y_coords)
        return float(np.sqrt(width**2 + height**2))

    def get_hand_connections(self) -> List[Tuple[int, int]]:
        return [
            (0, 1), (1, 2), (2, 3), (3, 4),
            (0, 5), (5, 6), (6, 7), (7, 8),
            (0, 9), (9, 10), (10, 11), (11, 12),
            (0, 13), (13, 14), (14, 15), (15, 16),
            (0, 17), (17, 18), (18, 19), (19, 20),
        ]

    def close(self):
        self._yolo_model = None
        return None