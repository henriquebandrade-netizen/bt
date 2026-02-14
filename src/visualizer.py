import cv2
import supervision as sv
import numpy as np

class Visualizer:
    def __init__(self, court_points=None):
        self.box_annotator = sv.BoxAnnotator()
        self.label_annotator = sv.LabelAnnotator()
        self.court_points = court_points if court_points else []

    def set_court_points(self, points):
        self.court_points = points

    def draw_court(self, frame):
        if len(self.court_points) == 4:
            pts = np.array(self.court_points, np.int32)
            pts = pts.reshape((-1, 1, 2))
            cv2.polylines(frame, [pts], True, (0, 255, 255), 2)
        return frame

    def draw(self, frame, detections, game_stats=None):
        frame = self.draw_court(frame)

        if detections is None or len(detections) == 0:
            return frame

        try:
            labels = []
            # Check if tracker_id is present
            has_tracker = hasattr(detections, 'tracker_id') and detections.tracker_id is not None
            
            for i in range(len(detections)):
                tracker_id = detections.tracker_id[i] if has_tracker else "N/A"
                labels.append(f"ID: {tracker_id}")

            frame = self.box_annotator.annotate(scene=frame, detections=detections)
            frame = self.label_annotator.annotate(scene=frame, detections=detections, labels=labels)
            
            if game_stats:
                cv2.putText(frame, game_stats, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        except Exception as e:
            print(f"Visualization error: {e}")
        
        return frame

    def interactive_calibration(self, frame, window_name="Calibration"):
        temp_points = []
        
        # Helper class to avoid global variable issues in callback
        class MouseContext:
            def __init__(self):
                self.points = []
        
        ctx = MouseContext()

        def mouse_callback(event, x, y, flags, param):
            if event == cv2.EVENT_LBUTTONDOWN:
                if len(param.points) < 4:
                    param.points.append([x, y])
                    print(f"Point recorded: {x}, {y}")

        cv2.setMouseCallback(window_name, mouse_callback, ctx)
        
        print("Calibration Mode: Click 4 corners. Press 's' to save, 'r' to reset, 'q' to quit.")

        while True:
            display_frame = frame.copy()
            for pt in ctx.points:
                cv2.circle(display_frame, tuple(pt), 5, (0, 0, 255), -1)
            
            if len(ctx.points) > 1:
                for i in range(len(ctx.points) - 1):
                    cv2.line(display_frame, tuple(ctx.points[i]), tuple(ctx.points[i+1]), (0, 0, 255), 2)
                if len(ctx.points) == 4:
                     cv2.line(display_frame, tuple(ctx.points[3]), tuple(ctx.points[0]), (0, 0, 255), 2)

            if len(ctx.points) == 4:
                pts = np.array(ctx.points, np.int32)
                pts = pts.reshape((-1, 1, 2))
                cv2.polylines(display_frame, [pts], True, (0, 255, 0), 2)
                cv2.putText(display_frame, "Press 's' to save, 'r' to reset", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

            cv2.imshow(window_name, display_frame)
            key = cv2.waitKey(1) & 0xFF

            if key == ord('s') and len(ctx.points) == 4:
                return ctx.points
            elif key == ord('r'):
                ctx.points = []
            elif key == ord('q'):
                return None
