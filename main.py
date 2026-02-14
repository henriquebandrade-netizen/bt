import cv2
import argparse
import supervision as sv
from src.ingestor import VideoIngestor
from src.detector import ObjectDetector
from src.tracker import ObjectTracker
from src.game_engine import GameEngine
from src.visualizer import Visualizer
from src.utils import load_config, save_config

CONFIG_PATH = "config/court_config.json"

def main():
    parser = argparse.ArgumentParser(description="Smart Beach Tennis System")
    parser.add_argument("--source", type=str, default="0", help="Video source (0 for webcam or file path)")
    parser.add_argument("--calibrate", action="store_true", help="Enter calibration mode before starting")
    args = parser.parse_args()

    # Load config
    config = load_config(CONFIG_PATH)
    court_points = config.get("court_points", [])

    print(f"Loaded court points: {court_points}")

    # Initialize Modules
    source = 0 if args.source == "0" else args.source
    try:
        source = int(source)
    except ValueError:
        pass

    ingestor = VideoIngestor(source=source).start()
    detector = ObjectDetector(model_path="yolov8n.pt")
    tracker = ObjectTracker()
    
    # Pass initial points
    engine = GameEngine(court_points)
    visualizer = Visualizer(court_points)

    if args.calibrate:
        print("Entering Calibration Mode...")
        # Read one frame for calibration
        frame = ingestor.read()
        if frame is not None:
            new_points = visualizer.interactive_calibration(frame)
            if new_points:
                print(f"New calibration saved: {new_points}")
                court_points = new_points
                engine.update_court(court_points)
                visualizer.set_court_points(court_points)
                save_config(CONFIG_PATH, {"court_points": court_points})
            else:
                print("Calibration cancelled or invalid.")
        else:
            print("Could not read frame for calibration.")

    print("System Started. Press 'q' to exit.")

    try:
        while True:
            frame = ingestor.read()
            if frame is None:
                break

            # Detect
            result = detector.detect(frame)
            detections = sv.Detections.from_ultralytics(result)

            # Track
            detections = tracker.update(detections)

            # Logic
            game_stats = engine.process(detections)

            # Visualize
            frame = visualizer.draw(frame, detections, game_stats)

            # Display
            cv2.imshow("Smart Beach Tennis MVP", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    except KeyboardInterrupt:
        pass
    finally:
        ingestor.stop()
        cv2.destroyAllWindows()
        print("System Stopped.")

if __name__ == "__main__":
    main()
