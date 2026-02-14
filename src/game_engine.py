import numpy as np
import cv2

class GameEngine:
    def __init__(self, court_points=None):
        self.court_points = court_points if court_points else []
        self.court_contour = None
        if len(self.court_points) == 4:
            self.court_contour = np.array(self.court_points, dtype=np.int32).reshape((-1, 1, 2))

        self.rally_count = 0
        self.in_rally = False

    def update_court(self, points):
        self.court_points = points
        if len(self.court_points) == 4:
            self.court_contour = np.array(self.court_points, dtype=np.int32).reshape((-1, 1, 2))

    def is_in_court(self, point):
        """
        Check if point (x, y) is inside the court polygon.
        """
        if self.court_contour is None:
            return False
        # pointPolygonTest: returns positive if inside, negative if outside, zero if on edge
        return cv2.pointPolygonTest(self.court_contour, tuple(point), False) >= 0

    def process(self, detections):
        """
        Process game logic. Returns a status string or None.
        """
        if detections is None or len(detections) == 0:
            return None

        # Find ball (class_id 32 in COCO is sports ball)
        ball_idx = -1
        # Check if class_id is available
        if detections.class_id is not None:
            for i, cid in enumerate(detections.class_id):
                if cid == 32: # sports ball
                    ball_idx = i
                    break
        
        status = ""
        if ball_idx != -1:
            box = detections.xyxy[ball_idx]
            center = (int((box[0] + box[2])/2), int((box[1] + box[3])/2))
            
            in_court = self.is_in_court(center)
            status = f"Ball: {'IN' if in_court else 'OUT'}"
            
        return status
