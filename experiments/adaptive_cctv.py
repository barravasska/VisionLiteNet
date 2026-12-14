
import sys
import cv2
import csv
import time
import torch
import numpy as np

from pathlib import Path
from collections import deque
from ultralytics import YOLO

# =====================================
# CONFIGURATION
# =====================================

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))

from src.adaptive_controller import (
    AdaptiveController,
    Decision
)

MODEL_PATH = ROOT / "models/trained/best.pt"

OUTPUT = ROOT / "results/adaptive_roi"
OUTPUT.mkdir(parents=True, exist_ok=True)

CAMERA_ID = 0

CONFIDENCE = 0.25
IOU_THRESHOLD = 0.45

torch.set_num_threads(4)
torch.set_num_interop_threads(1)

cv2.setNumThreads(1)

if not MODEL_PATH.exists():
    raise FileNotFoundError(MODEL_PATH)

model = YOLO(str(MODEL_PATH))

controller = AdaptiveController()

# =====================================
# OBJECT DETECTION
# =====================================

def detect(frame, roi, image_size):

    offset_x = 0
    offset_y = 0

    if roi is not None:

        x1, y1, x2, y2 = roi

        source = frame[y1:y2, x1:x2].copy()

        offset_x = x1
        offset_y = y1

    else:

        source = frame

    result = model.predict(
        source,
        imgsz=image_size,
        conf=CONFIDENCE,
        iou=IOU_THRESHOLD,
        max_det=300,
        device="cpu",
        rect=False,
        verbose=False
    )[0]

    detections = []

    for box in result.boxes:

        x1, y1, x2, y2 = (
            box.xyxy[0].tolist()
        )

        class_id = int(box.cls.item())

        detections.append({
            "box": [
                x1 + offset_x,
                y1 + offset_y,
                x2 + offset_x,
                y2 + offset_y
            ],
            "class": result.names[class_id],
            "confidence": float(
                box.conf.item()
            )
        })

    return detections


# =====================================
# MODEL WARM-UP
# =====================================

print("Warming up model...")

for size in [320, 416, 640]:

    dummy = np.zeros(
        (size, size, 3),
        dtype=np.uint8
    )

    for _ in range(3):

        detect(dummy, None, size)



# =====================================
# CCTV VIDEO SOURCE
# =====================================

VIDEO_SOURCE = str(
    ROOT / "datasets/test_videos/cctv.mp4"
)

cap = cv2.VideoCapture(VIDEO_SOURCE)

if not cap.isOpened():
    raise RuntimeError(
        f"Cannot open video: {VIDEO_SOURCE}"
    )

source_fps = cap.get(cv2.CAP_PROP_FPS)
source_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
source_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

print("===== CCTV SOURCE =====")
print(f"Resolution: {source_width} x {source_height}")
print(f"Source FPS: {source_fps:.2f}")


# 0 = full-frame baseline
# 1 = fixed Dynamic ROI
# 2 = adaptive Dynamic ROI

engine_mode = 2

frame_id = 0

latency_history = deque(maxlen=60)
pipeline_history = deque(maxlen=60)

records = []

mode_names = {
    0: "FULL FRAME",
    1: "FIXED ROI",
    2: "ADAPTIVE ROI"
}

mode_colors = {
    "BASELINE": (200, 200, 200),
    "FIXED": (255, 200, 0),
    "EFFICIENT": (0, 255, 0),
    "MOTION": (0, 200, 255),
    "REFINEMENT": (255, 150, 0),
    "RECOVERY": (0, 0, 255)
}

print("\nVisionLiteNet Engine V2")
print("1: Full-frame baseline")
print("2: Fixed Dynamic ROI")
print("3: Adaptive Dynamic ROI")
print("R: Reset")
print("Q: Quit")

# =====================================
# REAL-TIME LOOP
# =====================================

try:

    while True:

        frame_start = time.perf_counter()

        ret, frame = cap.read()

        if not ret:
            break

        frame_id += 1

        height, width = frame.shape[:2]

        processing_start = time.perf_counter()

        # -----------------------------
        # SCENE ANALYSIS
        # -----------------------------

        motion = (
            controller.analyze_motion(frame)
            if engine_mode == 2 else 0.0
        )

        # -----------------------------
        # CONTROLLER DECISION
        # -----------------------------

        if engine_mode == 0:

            decision = Decision(
                "BASELINE", 320, 0.25, 1
            )

        elif engine_mode == 1:

            decision = Decision(
                "FIXED", 320, 0.25, 10
            )

        else:

            decision = controller.decide()

        use_global = (
            engine_mode == 0
            or controller.roi is None
            or controller.lost_frames > 0
            or controller.frames_since_global
            >= decision.global_interval - 1
        )

        # High visual change triggers
        # immediate global scanning.

        if engine_mode == 2 and motion >= 0.25:

            use_global = True

        active_roi = (
            None if use_global
            else controller.roi
        )

        # -----------------------------
        # INFERENCE
        # -----------------------------

        inference_start = time.perf_counter()

        detections = detect(
            frame,
            active_roi,
            decision.image_size
        )

        inference_ms = (
            time.perf_counter()
            - inference_start
        ) * 1000

        elapsed_before_update = (
            time.perf_counter()
            - processing_start
        ) * 1000

        # -----------------------------
        # FEEDBACK
        # -----------------------------

        if engine_mode != 0:

            controller.update(
                detections=detections,
                width=width,
                height=height,
                padding=decision.padding,
                latency_ms=elapsed_before_update,
                was_global=use_global
            )

        processing_ms = (
            time.perf_counter()
            - processing_start
        ) * 1000

        latency_history.append(processing_ms)

        confidences = [
            d["confidence"]
            for d in detections
        ]

        mean_conf = (
            float(np.mean(confidences))
            if confidences else 0.0
        )

        # -----------------------------
        # DRAW DETECTIONS
        # -----------------------------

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
                (x1, max(20, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                1
            )

        # -----------------------------
        # DRAW ACTIVE ROI
        # -----------------------------

        roi_area = 1.0

        color = mode_colors[decision.mode]

        if active_roi is not None:

            x1, y1, x2, y2 = active_roi

            roi_area = (
                (x2 - x1) * (y2 - y1)
            ) / (width * height)

            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                color,
                2
            )

            cv2.putText(
                frame,
                "ADAPTIVE ROI"
                if engine_mode == 2
                else "FIXED ROI",
                (x1, max(20, y1 - 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                2
            )

        # -----------------------------
        # PERFORMANCE HUD
        # -----------------------------

        mean_latency = float(
            np.mean(latency_history)
        )

        pipeline_fps = (
            1000 / np.mean(pipeline_history)
            if pipeline_history else 0.0
        )

        hud = [
            "VisionLiteNet Engine V2",
            f"Engine: {mode_names[engine_mode]}",
            f"State: {decision.mode}",
            f"Scan: {'GLOBAL' if use_global else 'LOCAL'}",
            f"Resolution: {decision.image_size}",
            f"Objects: {len(detections)}",
            f"Confidence: {mean_conf:.1%}",
            f"Motion: {motion:.1%}",
            f"ROI area: {roi_area:.1%}",
            f"Padding: {decision.padding:.0%}",
            f"Global interval: {decision.global_interval}",
            f"Processing: {mean_latency:.1f} ms",
            f"Processing FPS: {1000 / mean_latency:.1f}",
            f"Pipeline FPS: {pipeline_fps:.1f}"
        ]

        cv2.rectangle(
            frame,
            (5, 5),
            (390, 340),
            (15, 15, 15),
            -1
        )

        for i, text in enumerate(hud):

            cv2.putText(
                frame,
                text,
                (15, 25 + i * 23),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.53,
                color if i == 2 else (255, 255, 255),
                1
            )

        cv2.imshow(
            "VisionLiteNet Engine V2",
            frame
        )

        key = cv2.waitKey(1) & 0xFF

        pipeline_ms = (
            time.perf_counter()
            - frame_start
        ) * 1000

        pipeline_history.append(pipeline_ms)

        records.append({
            "frame": frame_id,
            "engine": mode_names[engine_mode],
            "state": decision.mode,
            "scan": "GLOBAL" if use_global else "LOCAL",
            "image_size": decision.image_size,
            "objects": len(detections),
            "mean_confidence": mean_conf,
            "motion_score": motion,
            "roi_area": roi_area,
            "padding": decision.padding,
            "global_interval": decision.global_interval,
            "inference_ms": inference_ms,
            "processing_ms": processing_ms,
            "pipeline_ms": pipeline_ms,
            "pipeline_fps": 1000 / pipeline_ms
        })

        # -----------------------------
        # KEYBOARD CONTROL
        # -----------------------------

        if key == ord("q"):
            break

        elif key == ord("r"):

            controller.reset()

            latency_history.clear()
            pipeline_history.clear()

        elif key in [
            ord("1"),
            ord("2"),
            ord("3")
        ]:

            engine_mode = key - ord("1")

            controller.reset()

            latency_history.clear()
            pipeline_history.clear()

            print(
                "Switched to:",
                mode_names[engine_mode]
            )

finally:

    cap.release()
    cv2.destroyAllWindows()

    if records:

        run_id = time.strftime(
            "%Y%m%d_%H%M%S"
        )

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

        print("\nBenchmark saved:")
        print(output_file)
