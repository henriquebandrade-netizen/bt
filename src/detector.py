from ultralytics import YOLO
import cv2

class ObjectDetector:
    def __init__(self, model_path="yolov8n.pt"):
        # Load a pretrained YOLOv8n model
        self.model = YOLO(model_path)

    def detect(self, frame, conf=0.5):
        """
        Performs object detection on the frame.
        Returns the first result object from Ultralytics.
        """
        if frame is None:
            return None
        
        # Run inference
        results = self.model(frame, conf=conf, verbose=False)
        
        # We assume single frame inference, so we return the first result
        return results[0]
