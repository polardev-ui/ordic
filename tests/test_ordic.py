import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from ordic import HandTracker, JSONExporter


def test_hand_tracker_initialization():
    tracker = HandTracker()
    assert tracker.max_hands == 2
    tracker.close()
    print("✓ HandTracker initialization test passed")


def test_hand_tracker_connections():
    tracker = HandTracker()
    connections = tracker.get_hand_connections()
    assert len(connections) == 20
    assert connections[0] == (0, 1)
    tracker.close()
    print("✓ Hand connections test passed")


def test_json_exporter_initialization():
    exporter = JSONExporter()
    assert len(exporter.get_buffer()) == 0
    print("✓ JSONExporter initialization test passed")


def test_json_exporter_buffer():
    exporter = JSONExporter()
    mock_data = {
        "hands": [],
        "hands_detected": 0,
        "frame_width": 640,
        "frame_height": 480
    }
    
    exporter.buffer_frame(mock_data)
    assert len(exporter.get_buffer()) == 1
    
    exporter.buffer_frame(mock_data)
    assert len(exporter.get_buffer()) == 2
    
    exporter.clear_buffer()
    assert len(exporter.get_buffer()) == 0
    print("✓ JSONExporter buffer test passed")


def test_json_export_format():
    exporter = JSONExporter()
    mock_data = {
        "hands": [],
        "hands_detected": 0,
        "frame_width": 640,
        "frame_height": 480
    }
    
    json_str = exporter.export_frame_data_compact(mock_data, include_timestamp=False)
    assert "hands_detected" in json_str
    assert "frame_width" in json_str
    print("✓ JSON export format test passed")


def test_landmark_names():
    tracker = HandTracker()
    assert len(tracker.landmark_names) == 21
    assert tracker.landmark_names[0] == "WRIST"
    assert tracker.landmark_names[4] == "THUMB_TIP"
    tracker.close()
    print("✓ Landmark names test passed")


if __name__ == "__main__":
    print("\n" + "="*60)
    print("ORDIC Unit Tests")
    print("="*60 + "\n")
    
    try:
        test_hand_tracker_initialization()
        test_hand_tracker_connections()
        test_json_exporter_initialization()
        test_json_exporter_buffer()
        test_json_export_format()
        test_landmark_names()
        
        print("\n" + "="*60)
        print("All tests passed! ✓")
        print("="*60 + "\n")
        
    except AssertionError as e:
        print(f"\n✗ Test failed: {e}")
        sys.exit(1)
    except Exception as e:
        print(f"\n✗ Unexpected error: {e}")
        sys.exit(1)
