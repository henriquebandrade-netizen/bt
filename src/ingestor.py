import cv2
import threading
import time

class VideoIngestor:
    def __init__(self, source=0):
        self.source = source
        self.cap = cv2.VideoCapture(source)
        self.grabbed, self.frame = self.cap.read()
        self.stopped = False
        self.lock = threading.Lock()

    def start(self):
        t = threading.Thread(target=self.update, args=())
        t.daemon = True
        t.start()
        return self

    def update(self):
        while not self.stopped:
            grabbed, frame = self.cap.read()
            with self.lock:
                self.grabbed = grabbed
                self.frame = frame
            if not grabbed:
                self.stop()
                break

    def read(self):
        with self.lock:
            return self.frame

    def stop(self):
        self.stopped = True
        self.cap.release()
