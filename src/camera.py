import cv2

from configs.baseline import(
    CAMERA_ID,
    CAMERA_WIDTH,
    CAMERA_HEIGHT,
    CAMERA_FPS
)

class Camera:

    def __init__(self):
        self.cap = cv2.VideoCapture(
            CAMERA_ID,
            cv2.CAP_DSHOW
        )

        if not self.cap.isOpened():
            self.cap.release()
            self.cap = cv2.VideoCapture(CAMERA_ID)

        if not self.cap.isOpened():
            raise RuntimeError("Webcam Tidak Ditemukan")

        self.cap.set(
            cv2.CAP_PROP_FRAME_WIDTH,
            CAMERA_WIDTH
        )

        self.cap.set(
            cv2.CAP_PROP_FRAME_HEIGHT,
            CAMERA_HEIGHT
        )

        self.cap.set(
            cv2.CAP_PROP_FPS,
            CAMERA_FPS
        )

        print("Camera initialized.")
        print("Width :", self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        print("Height:", self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        print("Requested FPS:", CAMERA_FPS)

    def read(self):
        return self.cap.read()

    def release(self):
        self.cap.release()
