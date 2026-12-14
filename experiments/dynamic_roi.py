
import cv2
import torch
import time
import csv
import numpy as np

from pathlib import Path
from collections import deque
from ultralytics import YOLO

# =====================================
# 1. CONFIGURATION
# =====================================

ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = ROOT / "models/trained/best.pt"

OUTPUT = ROOT / "results/dynamic_roi"
OUTPUT.mkdir(parents=True, exist_ok=True)

CAMERA_ID = 0

CAMERA_WIDTH = 1280
CAMERA_HEIGHT = 720
CAMERA_FPS = 30

IMAGE_SIZE = 320
GLOBAL_IMAGE_SIZE = 320

CONFIDENCE = 0.25
IOU_THRESHOLD = 0.45

GLOBAL_INTERVAL = 10
ROI_PADDING = 0.25
MIN_ROI_SIZE = 160
MAX_ROI_AREA = 0.85

SMOOTHING = 0.65
MAX_LOST_FRAMES = 2

# None = detect all object classes
TARGET_CLASSES = None

torch.set_num_threads(4)
torch.set_num_interop_threads(1)
cv2.setNumThreads(1)

model = YOLO(str(MODEL_PATH))

# =====================================
# 2. DYNAMIC ROI CONTROLLER
# =====================================

class DynamicROI:

    def __init__(self):

        self.roi = None
        self.lost_frames = 0

    def reset(self):

        self.roi = None
        self.lost_frames = 0

    def update(self, boxes, width, height):

        if len(boxes) == 0:

            self.lost_frames += 1

            if self.lost_frames >= MAX_LOST_FRAMES:
                self.roi = None

            return

        self.lost_frames = 0

        boxes = np.asarray(boxes, dtype=float)

        # Merge all bounding boxes
        x1 = np.min(boxes[:, 0])
        y1 = np.min(boxes[:, 1])
        x2 = np.max(boxes[:, 2])
        y2 = np.max(boxes[:, 3])

        center_x = (x1 + x2) / 2
        center_y = (y1 + y2) / 2

        roi_w = max(
            (x2 - x1) * (1 + 2 * ROI_PADDING),
            MIN_ROI_SIZE
        )

        roi_h = max(
            (y2 - y1) * (1 + 2 * ROI_PADDING),
            MIN_ROI_SIZE
        )

        new_roi = np.array([
            center_x - roi_w / 2,
            center_y - roi_h / 2,
            center_x + roi_w / 2,
            center_y + roi_h / 2
        ])

        # Smooth ROI movement
        if self.roi is not None:

            smoothed = (
                SMOOTHING * new_roi
                + (1 - SMOOTHING)
                * np.asarray(self.roi)
            )

            # Never shrink below new target region
            new_roi = np.array([
                min(smoothed[0], new_roi[0]),
                min(smoothed[1], new_roi[1]),
                max(smoothed[2], new_roi[2]),
                max(smoothed[3], new_roi[3])
            ])

        # Keep ROI inside frame boundaries
        x1 = max(0, int(new_roi[0]))
        y1 = max(0, int(new_roi[1]))

        x2 = min(width, int(np.ceil(new_roi[2])))
        y2 = min(height, int(np.ceil(new_roi[3])))

        area_ratio = (
            (x2 - x1) * (y2 - y1)
        ) / (width * height)

        # Full-frame fallback
        if area_ratio >= MAX_ROI_AREA:
            self.roi = None
        else:
            self.roi = (x1, y1, x2, y2)


# =====================================
# 3. OBJECT DETECTION
# =====================================

def detect(frame, roi=None):

    if roi is None:

        source = frame
        offset_x = 0
        offset_y = 0
        size = GLOBAL_IMAGE_SIZE

    else:

        x1, y1, x2, y2 = roi

        source = frame[y1:y2, x1:x2].copy()

        offset_x = x1
        offset_y = y1

        size = IMAGE_SIZE

    result = model.predict(
        source,
        imgsz=size,
        conf=CONFIDENCE,
        iou=IOU_THRESHOLD,
        classes=TARGET_CLASSES,
        device="cpu",
        rect=False,
        verbose=False
    )[0]

    detections = []

    for box in result.boxes:

        x1, y1, x2, y2 = map(
            float,
            box.xyxy[0].tolist()
        )

        class_id = int(box.cls.item())
        confidence = float(box.conf.item())

        detections.append({
            "box": [
                x1 + offset_x,
                y1 + offset_y,
                x2 + offset_x,
                y2 + offset_y
            ],
            "class": result.names[class_id],
            "confidence": confidence
        })

    return detections


# =====================================
# 4. INITIALIZE CAMERA
# =====================================

cap = cv2.VideoCapture(
    CAMERA_ID,
    cv2.CAP_DSHOW
)

cap.set(
    cv2.CAP_PROP_FOURCC,
    cv2.VideoWriter_fourcc(*"MJPG")
)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
cap.set(cv2.CAP_PROP_FPS, CAMERA_FPS)

if not cap.isOpened():
    raise RuntimeError("Camera cannot be opened.")

controller = DynamicROI()

frame_id = 0
dynamic_enabled = True

latency_history = deque(maxlen=60)
frame_history = deque(maxlen=60)

records = []

global_count = 0
local_count = 0

print("VisionLiteNet Dynamic ROI V1")
print("Q: Quit")
print("R: Reset ROI")
print("D: Toggle Dynamic ROI")

# =====================================
# 5. REAL-TIME PIPELINE
# =====================================

try:

    while True:

        frame_start = time.perf_counter()

        ret, frame = cap.read()

        if not ret:
            break

        frame_id += 1

        height, width = frame.shape[:2]

        # Decide inference mode
        use_global = (
            not dynamic_enabled
            or controller.roi is None
            or frame_id % GLOBAL_INTERVAL == 0
            or controller.lost_frames > 0
        )

        if use_global:

            mode = "GLOBAL"
            active_roi = None
            global_count += 1

        else:

            mode = "DYNAMIC ROI"
            active_roi = controller.roi
            local_count += 1

        inference_start = time.perf_counter()

        detections = detect(frame, active_roi)

        # Update ROI for next frame
        boxes = [
            detection["box"]
            for detection in detections
        ]

        if dynamic_enabled:
            controller.update(
                boxes, width, height
            )
        else:
            controller.reset()

        latency_ms = (
            time.perf_counter()
            - inference_start
        ) * 1000

        latency_history.append(latency_ms)

        mean_latency = np.mean(latency_history)

        estimated_fps = 1000 / mean_latency

        # Draw bounding boxes
        for detection in detections:

            x1, y1, x2, y2 = map(
                int, detection["box"]
            )

            label = (
                f"{detection['class']} "
                f"{detection['confidence']:.1%}"
            )

            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
            )

            cv2.putText(
                frame,
                label,
                (x1, max(20, y1 - 7)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                1
            )

        # Draw ROI actually used this frame
        roi_ratio = 1.0

        if active_roi is not None:

            x1, y1, x2, y2 = active_roi

            roi_ratio = (
                (x2 - x1) * (y2 - y1)
            ) / (width * height)

            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                (255, 200, 0),
                2
            )

        # =================================
        # 6. PERFORMANCE HUD
        # =================================

        actual_fps = (
            1000 / np.mean(frame_history)
            if frame_history else 0
        )

        hud = [
            "VisionLiteNet Dynamic ROI V1",
            f"Mode: {mode}",
            f"Objects: {len(detections)}",
            f"ROI area: {roi_ratio:.1%}",
            f"Latency: {mean_latency:.1f} ms",
            f"Inference FPS: {estimated_fps:.1f}",
            f"Pipeline FPS: {actual_fps:.1f}",
            f"Global/Local: {global_count}/{local_count}"
        ]

        cv2.rectangle(
            frame,
            (5, 5),
            (390, 220),
            (20, 20, 20),
            -1
        )

        for index, text in enumerate(hud):

            cv2.putText(
                frame,
                text,
                (15, 25 + index * 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                1
            )

        cv2.imshow(
            "VisionLiteNet - Dynamic ROI",
            frame
        )

        key = cv2.waitKey(1) & 0xFF

        frame_ms = (
            time.perf_counter() - frame_start
        ) * 1000

        frame_history.append(frame_ms)

        records.append({
            "frame": frame_id,
            "dynamic_enabled": dynamic_enabled,
            "mode": mode,
            "objects": len(detections),
            "roi_area": roi_ratio,
            "latency_ms": latency_ms,
            "pipeline_ms": frame_ms,
            "pipeline_fps": 1000 / frame_ms
        })

        if key == ord("q"):
            break

        elif key == ord("r"):
            controller.reset()

        elif key == ord("d"):

            dynamic_enabled = not dynamic_enabled
            controller.reset()

            latency_history.clear()
            frame_history.clear()

finally:

    cap.release()
    cv2.destroyAllWindows()

    # =================================
    # 7. SAVE BENCHMARK
    # =================================

    if records:

        run_id = time.strftime("%Y%m%d_%H%M%S")

        output_file = (
            OUTPUT / f"benchmark_{run_id}.csv"
        )

        with open(
            output_file,
            "w",
            newline="",
            encoding="utf-8"
        ) as f:

            writer = csv.DictWriter(
                f,
                fieldnames=records[0].keys()
            )

            writer.writeheader()
            writer.writerows(records)

        print("\n===== SESSION SUMMARY =====")
        print(f"Total frames: {frame_id}")
        print(f"Global frames: {global_count}")
        print(f"Local frames: {local_count}")
        print(f"Benchmark saved: {output_file}")
