import sys
import cv2
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from ordic import HandTracker, JSONExporter, Visualizer


def main():
    tracker = HandTracker(max_hands=2, min_detection_confidence=0.5, min_tracking_confidence=0.5)
    exporter = JSONExporter()
    
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    mode = 0
    modes = ["Combined", "Skeleton", "Fingertips", "Mesh", "Info Only"]
    export_mode = False

    print("\n" + "="*60)
    print("ORDIC Hand Tracking Engine")
    print("="*60)
    print("\nControls:")
    print("  SPACE - Cycle through visualization modes")
    print("  E     - Toggle JSON export to console")
    print("  S     - Save frame data to JSON file")
    print("  Q     - Quit")
    print("\nVisualization Modes:")
    for i, m in enumerate(modes):
        print(f"  {i}: {m}")
    print("="*60 + "\n")

    frame_count = 0
    saved_frames = []

    try:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)
            hand_data = tracker.process_frame(frame)

            visualizer = Visualizer(frame.shape[1], frame.shape[0])
            output_frame = frame.copy()

            if hand_data["hands_detected"] > 0:
                if modes[mode] == "Combined":
                    output_frame = visualizer.visualize_combined(output_frame, hand_data)
                elif modes[mode] == "Skeleton":
                    output_frame = visualizer.visualize_hand_skeleton(output_frame, hand_data)
                elif modes[mode] == "Fingertips":
                    output_frame = visualizer.visualize_fingertips(output_frame, hand_data)
                elif modes[mode] == "Mesh":
                    output_frame = visualizer.visualize_hand_mesh(output_frame, hand_data)

                if export_mode:
                    print(f"\n[Frame {frame_count}]")
                    print(json.dumps(exporter.export_frame_data_compact(hand_data), indent=2))

                exporter.buffer_frame(hand_data)
                saved_frames.append(hand_data)

            output_frame = visualizer.draw_hand_info(output_frame, hand_data)

            output_frame = visualizer.draw_mode_text(output_frame, modes[mode])
            cv2.imshow("Ordic Hand Tracker", output_frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord(' '):
                mode = (mode + 1) % len(modes)
                print(f"Switched to mode: {modes[mode]}")
            elif key == ord('e'):
                export_mode = not export_mode
                print(f"Export mode: {'ON' if export_mode else 'OFF'}")
            elif key == ord('s'):
                output_file = f"hand_tracking_data_{frame_count}.json"
                exporter.export_buffer_to_file(output_file)
                print(f"Saved {len(exporter.get_buffer())} frames to {output_file}")
            elif ord('1') <= key <= ord('5'):
                mode = key - ord('1')
                print(f"Switched to mode: {modes[mode]}")

            frame_count += 1

    finally:
        cap.release()
        cv2.destroyAllWindows()
        tracker.close()

        print(f"\n{'='*60}")
        print(f"Session Complete - Processed {frame_count} frames")
        print(f"Total hands detected: {len(saved_frames)}")
        print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
