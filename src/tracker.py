import supervision as sv

class ObjectTracker:
    def __init__(self):
        self.tracker = sv.ByteTrack()

    def update(self, detections):
        """
        Updates the tracker with new detections.
        detections: sv.Detections object
        """
        return self.tracker.update_with_detections(detections)
