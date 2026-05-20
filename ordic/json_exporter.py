import json
from typing import Dict, Any
from datetime import datetime


class JSONExporter:
    def __init__(self):
        self.data_buffer = []

    def export_frame_data(self, hand_data: Dict[str, Any], include_timestamp: bool = True) -> str:
        export_data = hand_data.copy()

        if include_timestamp:
            export_data["timestamp"] = datetime.now().isoformat()

        return json.dumps(export_data, indent=2)

    def export_frame_data_compact(self, hand_data: Dict[str, Any], include_timestamp: bool = True) -> str:
        export_data = hand_data.copy()

        if include_timestamp:
            export_data["timestamp"] = datetime.now().isoformat()

        return json.dumps(export_data)

    def buffer_frame(self, hand_data: Dict[str, Any]):
        frame_data = hand_data.copy()
        frame_data["timestamp"] = datetime.now().isoformat()
        self.data_buffer.append(frame_data)

    def export_buffer_to_file(self, filepath: str):
        with open(filepath, 'w') as f:
            json.dump(self.data_buffer, f, indent=2)

    def get_buffer(self) -> list:
        return self.data_buffer

    def clear_buffer(self):
        self.data_buffer = []

    def export_hand_landmarks_only(self, hand_data: Dict[str, Any]) -> Dict:
        simplified = {
            "hands_detected": hand_data["hands_detected"],
            "timestamp": datetime.now().isoformat(),
            "hands": []
        }

        for hand in hand_data.get("hands", []):
            hand_entry = {
                "hand_label": hand["hand_label"],
                "confidence": hand["confidence"],
                "landmarks": hand["landmarks"],
                "finger_positions": hand["finger_positions"],
            }
            simplified["hands"].append(hand_entry)

        return simplified
