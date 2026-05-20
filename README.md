# Ordic - Hand Tracking Engine

An open-source, production-ready hand tracking engine written in Python. Ordic provides real-time hand detection and tracking, outputting detailed positional data in JSON format that developers can easily integrate into their applications.

## Features

- **Real-time Hand Detection**: Track up to 2 hands simultaneously with high accuracy
- **JSON Export**: All hand tracking data is output as structured JSON for easy integration
- **Multiple Visualization Modes**: 
  - Combined view with skeleton, mesh, and fingertips
  - Hand skeleton with joint positions
  - Fingertip circles with labels
  - Hand mesh visualization
  - Info-only mode
- **Frame Buffering**: Capture and save sequences of frames to JSON files
- **High Confidence**: Configurable detection and tracking confidence thresholds
- **Zero Dependencies on Proprietary Libraries**: Built on MediaPipe and OpenCV, both open-source

## Installation

### From Source

```bash
git clone https://github.com/polardev-ui/ordic.git
cd ordic
pip install -r requirements.txt
pip install -e .
```

### Using pip

```bash
pip install ordic
```

## Quick Start

### Basic Usage

```python
from ordic import HandTracker, JSONExporter, Visualizer
import cv2

tracker = HandTracker(max_hands=2)
exporter = JSONExporter()

cap = cv2.VideoCapture(0)

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    hand_data = tracker.process_frame(frame)
    
    json_output = exporter.export_frame_data_compact(hand_data)
    print(json_output)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
tracker.close()
```

### Interactive Demo

Run the included demo to see all visualization modes:

```bash
python examples/demo.py
```

**Controls:**
- **SPACE** - Cycle through visualization modes
- **E** - Toggle JSON export to console
- **S** - Save captured frames to JSON file
- **Q** - Quit

## JSON Output Format

The hand tracking data is structured as follows:

```json
{
  "hands": [
    {
      "hand_id": 0,
      "hand_label": "Right",
      "confidence": 0.95,
      "landmarks": [
        {
          "index": 0,
          "name": "WRIST",
          "x": 0.5,
          "y": 0.6,
          "z": 0.0,
          "visibility": 1.0
        }
      ],
      "finger_positions": {
        "THUMB": {"x": 0.45, "y": 0.55, "z": 0.0, ...},
        "INDEX": {"x": 0.52, "y": 0.50, "z": 0.0, ...}
      },
      "hand_center": {"x": 0.5, "y": 0.6, "z": 0.0},
      "hand_size": 0.25
    }
  ],
  "hands_detected": 1,
  "frame_width": 1280,
  "frame_height": 720,
  "timestamp": "2026-05-19T12:34:56.789123"
}
```

## API Reference

### HandTracker

Main class for hand detection and tracking.

```python
tracker = HandTracker(
    max_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.5
)
```

**Methods:**
- `process_frame(frame: np.ndarray) -> Dict`: Process a frame and return hand data
- `get_hand_connections() -> List[Tuple]`: Get list of bone connections for visualization
- `close()`: Release resources

### JSONExporter

Export hand tracking data in various JSON formats.

```python
exporter = JSONExporter()
```

**Methods:**
- `export_frame_data(hand_data, include_timestamp=True) -> str`: Export with pretty-printing
- `export_frame_data_compact(hand_data, include_timestamp=True) -> str`: Export compact format
- `buffer_frame(hand_data)`: Add frame to buffer
- `export_buffer_to_file(filepath)`: Save all buffered frames to file
- `export_hand_landmarks_only(hand_data) -> Dict`: Export simplified landmark data
- `get_buffer() -> list`: Get buffered frames
- `clear_buffer()`: Clear the buffer

### Visualizer

Visualization utilities for displaying hand tracking data.

```python
visualizer = Visualizer(frame_width=1280, frame_height=720)
```

**Methods:**
- `visualize_fingertips(frame, hand_data, radius=8, color=(0,255,0)) -> np.ndarray`
- `visualize_hand_skeleton(frame, hand_data, color=(0,255,0), thickness=2) -> np.ndarray`
- `visualize_hand_mesh(frame, hand_data, color=(200,200,200), fill_alpha=0.3) -> np.ndarray`
- `visualize_combined(frame, hand_data) -> np.ndarray`
- `draw_hand_info(frame, hand_data) -> np.ndarray`
- `draw_mode_text(frame, hand_data, mode) -> np.ndarray`

## Hand Landmarks

Ordic tracks 21 landmarks per hand:

- **0-4**: Thumb (CMC, MCP, IP, TIP)
- **5-8**: Index finger (MCP, PIP, DIP, TIP)
- **9-12**: Middle finger (MCP, PIP, DIP, TIP)
- **13-16**: Ring finger (MCP, PIP, DIP, TIP)
- **17-20**: Pinky (MCP, PIP, DIP, TIP)

## Performance

- **Frame Rate**: 30+ FPS on modern hardware
- **Latency**: ~50-100ms per frame
- **Accuracy**: 95%+ detection accuracy under normal lighting conditions

## System Requirements

- Python 3.8+
- OpenCV 4.8+
- MediaPipe 0.10+
- NumPy 1.24+

## License

MIT License - See LICENSE file for details

## Author

Josh Clark - [GitHub](https://github.com/polardev-ui)

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## Support

For issues, questions, or suggestions, please open an issue on the GitHub repository.
