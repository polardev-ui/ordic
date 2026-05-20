# Ordic Developer Guide

This guide provides comprehensive information for developers integrating Ordic hand tracking into their applications.

## Table of Contents

1. [Installation](#installation)
2. [Basic Integration](#basic-integration)
3. [Advanced Usage](#advanced-usage)
4. [JSON Data Format](#json-data-format)
5. [Visualization Options](#visualization-options)
6. [Performance Optimization](#performance-optimization)
7. [Troubleshooting](#troubleshooting)
8. [Examples](#examples)

## Installation

### Prerequisites

- Python 3.8 or higher
- Webcam or video input device
- pip package manager

### Step 1: Install from GitHub

```bash
git clone https://github.com/polardev-ui/ordic.git
cd ordic
pip install -r requirements.txt
```

### Step 2: Install Package

```bash
pip install -e .
```

Or install directly from pip once published:

```bash
pip install ordic
```

### Verify Installation

```python
from ordic import HandTracker, JSONExporter, Visualizer
print("Ordic successfully installed!")
```

## Basic Integration

### Minimal Example

```python
import cv2
from ordic import HandTracker

tracker = HandTracker()
cap = cv2.VideoCapture(0)

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    hand_data = tracker.process_frame(frame)
    
    if hand_data["hands_detected"] > 0:
        for hand in hand_data["hands"]:
            print(f"Detected {hand['hand_label']} hand")
            print(f"Confidence: {hand['confidence']:.2f}")

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
tracker.close()
```

### With JSON Export

```python
import cv2
import json
from ordic import HandTracker, JSONExporter

tracker = HandTracker()
exporter = JSONExporter()
cap = cv2.VideoCapture(0)

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    hand_data = tracker.process_frame(frame)
    
    json_string = exporter.export_frame_data_compact(hand_data)
    data = json.loads(json_string)
    
    print(data)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
tracker.close()
```

## Advanced Usage

### Configuration Options

```python
from ordic import HandTracker

tracker = HandTracker(
    max_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.5
)
```

**Parameters:**
- `max_hands` (int): Maximum number of hands to detect (1-2)
- `min_detection_confidence` (float): Minimum confidence for initial hand detection (0-1)
- `min_tracking_confidence` (float): Minimum confidence for tracking (0-1)

### Frame Buffering

Capture multiple frames and save them to a file:

```python
from ordic import HandTracker, JSONExporter
import cv2

tracker = HandTracker()
exporter = JSONExporter()
cap = cv2.VideoCapture(0)

frame_count = 0
target_frames = 300

while cap.isOpened() and frame_count < target_frames:
    ret, frame = cap.read()
    if not ret:
        break

    hand_data = tracker.process_frame(frame)
    exporter.buffer_frame(hand_data)
    
    frame_count += 1

exporter.export_buffer_to_file("hand_sequence.json")
cap.release()
tracker.close()
```

### Accessing Individual Landmarks

```python
hand_data = tracker.process_frame(frame)

for hand in hand_data["hands"]:
    landmarks = hand["landmarks"]
    
    for landmark in landmarks:
        name = landmark["name"]
        x = landmark["x"]
        y = landmark["y"]
        z = landmark["z"]
        
        print(f"{name}: ({x:.3f}, {y:.3f}, {z:.3f})")
```

### Working with Finger Tips

```python
hand_data = tracker.process_frame(frame)

for hand in hand_data["hands"]:
    finger_positions = hand["finger_positions"]
    
    thumb_tip = finger_positions["THUMB"]
    index_tip = finger_positions["INDEX"]
    middle_tip = finger_positions["MIDDLE"]
    ring_tip = finger_positions["RING"]
    pinky_tip = finger_positions["PINKY"]
```

### Hand Metrics

```python
hand_data = tracker.process_frame(frame)

for hand in hand_data["hands"]:
    center = hand["hand_center"]
    size = hand["hand_size"]
    confidence = hand["confidence"]
    
    print(f"Hand center: ({center['x']:.2f}, {center['y']:.2f})")
    print(f"Hand size: {size:.2f}")
    print(f"Detection confidence: {confidence:.2f}")
```

## JSON Data Format

### Complete Frame Structure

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
        "THUMB": {"x": 0.45, "y": 0.55, "z": 0.0, "visibility": 1.0},
        "INDEX": {"x": 0.52, "y": 0.50, "z": 0.0, "visibility": 1.0},
        "MIDDLE": {"x": 0.55, "y": 0.45, "z": 0.0, "visibility": 1.0},
        "RING": {"x": 0.53, "y": 0.42, "z": 0.0, "visibility": 1.0},
        "PINKY": {"x": 0.50, "y": 0.40, "z": 0.0, "visibility": 1.0}
      },
      "hand_center": {"x": 0.5, "y": 0.55, "z": 0.0},
      "hand_size": 0.25
    }
  ],
  "hands_detected": 1,
  "frame_width": 1280,
  "frame_height": 720,
  "timestamp": "2026-05-19T12:34:56.789123"
}
```

### Coordinate System

- **X-axis**: 0.0 (left) to 1.0 (right)
- **Y-axis**: 0.0 (top) to 1.0 (bottom)
- **Z-axis**: Depth relative to camera (0.0 at camera, positive away)

### Pixel Conversion

To convert normalized coordinates to pixel coordinates:

```python
pixel_x = normalized_x * frame_width
pixel_y = normalized_y * frame_height
```

## Visualization Options

### Fingertips Only

```python
from ordic import HandTracker, Visualizer
import cv2

tracker = HandTracker()
visualizer = Visualizer(1280, 720)
cap = cv2.VideoCapture(0)

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    hand_data = tracker.process_frame(frame)
    output = visualizer.visualize_fingertips(frame, hand_data)
    
    cv2.imshow("Fingertips", output)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
```

### Hand Skeleton

```python
output = visualizer.visualize_hand_skeleton(frame, hand_data)
cv2.imshow("Skeleton", output)
```

### Hand Mesh

```python
output = visualizer.visualize_hand_mesh(frame, hand_data)
cv2.imshow("Mesh", output)
```

### Combined Visualization

```python
output = visualizer.visualize_combined(frame, hand_data)
cv2.imshow("Combined", output)
```

### Info Overlay

```python
output = visualizer.draw_hand_info(frame, hand_data)
cv2.imshow("Info", output)
```

## Performance Optimization

### Use Lower Resolution for Speed

```python
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
```

### Reduce Confidence Thresholds (if accuracy permits)

```python
tracker = HandTracker(
    min_detection_confidence=0.5,
    min_tracking_confidence=0.3
)
```

### Process Every N Frames

```python
frame_count = 0
process_every_n = 2

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    if frame_count % process_every_n == 0:
        hand_data = tracker.process_frame(frame)
    
    frame_count += 1
```

### Disable Unnecessary Visualizations

Process frames without rendering visualization for maximum speed:

```python
hand_data = tracker.process_frame(frame)
json_output = exporter.export_frame_data_compact(hand_data)

if display_needed:
    output = visualizer.visualize_combined(frame, hand_data)
```

## Troubleshooting

### Hands Not Detected

- Ensure adequate lighting
- Keep hands fully visible in frame
- Increase `min_detection_confidence` threshold
- Check camera is functioning properly

```python
tracker = HandTracker(min_detection_confidence=0.5)
```

### Low FPS

- Reduce frame resolution
- Disable visualization rendering
- Process every N frames instead of every frame
- Use GPU acceleration if available

### Jittery Tracking

- Increase `min_tracking_confidence`
- Ensure stable lighting
- Reduce background motion/clutter

```python
tracker = HandTracker(min_tracking_confidence=0.8)
```

### JSON Export Issues

- Ensure hand_data is valid before exporting
- Check file paths are writable
- Verify JSON structure with `json.loads()`

```python
if hand_data["hands_detected"] > 0:
    json_str = exporter.export_frame_data_compact(hand_data)
    data = json.loads(json_str)
```

## Examples

### Real-time Gesture Recognition

```python
from ordic import HandTracker
import cv2
import math

def calculate_distance(p1, p2):
    return math.sqrt((p1['x'] - p2['x'])**2 + (p1['y'] - p2['y'])**2)

tracker = HandTracker()
cap = cv2.VideoCapture(0)

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    hand_data = tracker.process_frame(frame)
    
    for hand in hand_data["hands"]:
        fingers = hand["finger_positions"]
        
        thumb_index_dist = calculate_distance(
            fingers["THUMB"], 
            fingers["INDEX"]
        )
        
        if thumb_index_dist < 0.05:
            print("Pinch detected!")

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
tracker.close()
```

### Hand Position Tracking

```python
from ordic import HandTracker
import cv2

tracker = HandTracker()
cap = cv2.VideoCapture(0)

history = []
max_history = 30

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    hand_data = tracker.process_frame(frame)
    
    for hand in hand_data["hands"]:
        center = hand["hand_center"]
        history.append(center)
        
        if len(history) > max_history:
            history.pop(0)
        
        for i in range(1, len(history)):
            start_x = int(history[i-1]['x'] * frame.shape[1])
            start_y = int(history[i-1]['y'] * frame.shape[0])
            end_x = int(history[i]['x'] * frame.shape[1])
            end_y = int(history[i]['y'] * frame.shape[0])
            
            cv2.line(frame, (start_x, start_y), (end_x, end_y), (0, 255, 0), 2)

    cv2.imshow("Hand Tracking", frame)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
tracker.close()
```

### Batch Processing Video

```python
from ordic import HandTracker, JSONExporter
import cv2

def process_video(video_path, output_json_path):
    tracker = HandTracker()
    exporter = JSONExporter()
    
    cap = cv2.VideoCapture(video_path)
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        hand_data = tracker.process_frame(frame)
        exporter.buffer_frame(hand_data)
    
    exporter.export_buffer_to_file(output_json_path)
    cap.release()
    tracker.close()
    
    print(f"Processed video. Saved {len(exporter.get_buffer())} frames to {output_json_path}")

process_video("input_video.mp4", "hand_data.json")
```

## API Cheat Sheet

```python
from ordic import HandTracker, JSONExporter, Visualizer
import cv2

tracker = HandTracker(max_hands=2)
exporter = JSONExporter()
visualizer = Visualizer(1280, 720)

hand_data = tracker.process_frame(frame)

hand_data["hands_detected"]
hand_data["hands"][0]["landmarks"]
hand_data["hands"][0]["finger_positions"]
hand_data["hands"][0]["hand_center"]
hand_data["hands"][0]["hand_size"]
hand_data["hands"][0]["confidence"]

exporter.export_frame_data(hand_data)
exporter.buffer_frame(hand_data)
exporter.export_buffer_to_file("data.json")

visualizer.visualize_fingertips(frame, hand_data)
visualizer.visualize_hand_skeleton(frame, hand_data)
visualizer.visualize_hand_mesh(frame, hand_data)
visualizer.visualize_combined(frame, hand_data)
visualizer.draw_hand_info(frame, hand_data)
```

## Next Steps

- Check out `examples/demo.py` for a full interactive demo
- Explore the `ordic/` module source code
- Contribute improvements to the project on GitHub
- Build your own hand tracking application!

## Support

For questions or issues:
1. Check this guide first
2. Review `examples/demo.py`
3. Open an issue on GitHub: https://github.com/polardev-ui/ordic/issues

Happy coding!
