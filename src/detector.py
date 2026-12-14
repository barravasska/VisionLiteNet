
import shutil
import time
import torch
import numpy as np

from src.preprocessing import enhance_frame
from configs.baseline import ENABLE_CLAHE
from ultralytics import YOLO

from configs.baseline import (
    MODEL_PATH,
    DEVICE,
    IMAGE_SIZE,
    CONFIDENCE,
    IOU_THRESHOLD,
    MAX_DETECTIONS,
    CPU_THREADS
)


class ObjectDetector:

    def __init__(self):

        torch.set_num_threads(CPU_THREADS)

        MODEL_PATH.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        if not MODEL_PATH.exists():

            print("Downloading baseline model...")

            downloaded = YOLO("yolo11n.pt")

            shutil.copy2(
                downloaded.ckpt_path,
                MODEL_PATH
            )

        self.model = YOLO(str(MODEL_PATH))

        # Warm-up inference
        dummy = np.zeros(
            (720, 1280, 3),
            dtype=np.uint8
        )

        for _ in range(3):
            self.predict(dummy)

        print("Model initialized.")

    def predict(self, frame):

        start = time.perf_counter()

        if ENABLE_CLAHE:
            processed = enhance_frame(frame)
        else:
            processed = frame

        results = self.model.predict(
            source=processed,
            imgsz=IMAGE_SIZE,
            conf=CONFIDENCE,
            iou=IOU_THRESHOLD,
            max_det=MAX_DETECTIONS,
            device=DEVICE,
            rect=False,
            verbose=False
        )

        latency = (
            time.perf_counter() - start
        ) * 1000

        return results[0], latency
