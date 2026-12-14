
import sys
import cv2
import csv
import time
import torch
import argparse
import numpy as np

from pathlib import Path
from collections import deque

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))

from src.multi_roi_controller import MultiROIController
from src.adaptive_controller import AdaptiveController

# =====================================
# CONFIGURATION
# =====================================

parser = argparse.ArgumentParser()

parser.add_argument(
    "--mode",
    choices=["full", "v2", "v3"],
    default="v3"
)

parser.add_argument(
    "--headless",
    action="store_true"
)

args = parser.parse_args()

MODEL_PATH = ROOT / "models/trained/best.pt"
VIDEO_PATH = ROOT / "datasets/test_videos/cctv.mp4"

OUTPUT = ROOT / "results/multi_roi"
OUTPUT.mkdir(parents=True, exist_ok=True)

IMAGE_SIZE = 320
CONFIDENCE = 0.25
IOU_THRESHOLD = 0.45

# COCO:
# person, bicycle, car, motorcycle,
# bus, truck

TARGET_CLASSES = [0, 1, 2, 3, 5, 7]

torch.set_num_threads(4)
torch.set_num_interop_threads(1)

cv2.setNumThreads(1)
cv2.setRNGSeed(42)

model = YOLO(str(MODEL_PATH))

multi = MultiROIController()
adaptive = AdaptiveController()

# =====================================
# DETECTION
# =====================================

def detect(frame, roi=None, size=320):

    ox, oy = 0, 0

    if roi is not None:

        x1, y1, x2, y2 = roi

        source = frame[y1:y2, x1:x2].copy()

        ox, oy = x1, y1

    else:

        source = frame

    result = model.predict(
        source=source,
        imgsz=size,
        conf=CONFIDENCE,
        iou=IOU_THRESHOLD,
        classes=TARGET_CLASSES,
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
                x1 + ox,
                y1 + oy,
                x2 + ox,
                y2 + oy
            ],
            "class": result.names[class_id],
            "confidence": float(box.conf.item())
        })

    return detections


# =====================================
# WARM-UP
# =====================================

print("Warming up...")

for size in [320, 416, 640]:

    dummy = np.zeros(
        (size, size, 3),
        dtype=np.uint8
    )

    for _ in range(5):

        detect(dummy, size=size)


# =====================================
# VIDEO SOURCE
# =====================================

cap = cv2.VideoCapture(str(VIDEO_PATH))

if not cap.isOpened():

    raise RuntimeError(
        f"Cannot open {VIDEO_PATH}"
    )

source_fps = cap.get(cv2.CAP_PROP_FPS)

print("Engine:", args.mode)
print("Source FPS:", source_fps)

print(
    "Resolution:",
    int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
    "x",
    int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
)

frame_id = 0

records = []
history = deque(maxlen=60)

colors = [
    (0, 255, 0),
    (255, 200, 0),
    (0, 200, 255)
]

# =====================================
# MAIN LOOP
# =====================================

try:

    while True:

        frame_start = time.perf_counter()

        # -----------------------------
        # VIDEO DECODING
        # -----------------------------

        t = time.perf_counter()

        ret, frame = cap.read()

        decode_ms = (
            time.perf_counter() - t
        ) * 1000

        if not ret:
            break

        frame_id += 1

        height, width = frame.shape[:2]

        # -----------------------------
        # CONTROLLER
        # -----------------------------

        t = time.perf_counter()

        active_roi = None
        selected_index = None
        image_size = IMAGE_SIZE

        if args.mode == "full":

            scan = "GLOBAL"

        elif args.mode == "v2":

            adaptive.analyze_motion(frame)

            decision = adaptive.decide()

            image_size = decision.image_size

            use_global = (
                adaptive.roi is None
                or adaptive.lost_frames > 0
                or adaptive.frames_since_global
                >= decision.global_interval - 1
                or adaptive.motion_score >= 0.25
            )

            scan = (
                "GLOBAL" if use_global else "LOCAL"
            )

            active_roi = (
                None if use_global else adaptive.roi
            )

        else:

            scan, active_roi, selected_index = (
                multi.select(frame_id)
            )

        selection_ms = (
            time.perf_counter() - t
        ) * 1000

        # -----------------------------
        # INFERENCE
        # -----------------------------

        t = time.perf_counter()

        detections = detect(
            frame,
            active_roi,
            image_size
        )

        inference_ms = (
            time.perf_counter() - t
        ) * 1000

        # -----------------------------
        # CONTROLLER FEEDBACK
        # -----------------------------

        t = time.perf_counter()

        if args.mode == "v2":

            adaptive.update(
                detections=detections,
                width=width,
                height=height,
                padding=decision.padding,
                latency_ms=(
                    inference_ms + selection_ms
                ),
                was_global=(scan == "GLOBAL")
            )

        elif args.mode == "v3":

            if scan == "GLOBAL":

                multi.build_regions(
                    detections,
                    width,
                    height,
                    frame_id
                )

            else:

                multi.update_local(
                    selected_index,
                    detections,
                    frame_id
                )

        feedback_ms = (
            time.perf_counter() - t
        ) * 1000

        controller_ms = (
            selection_ms + feedback_ms
        )

        processing_ms = (
            inference_ms + controller_ms
        )

        # -----------------------------
        # STATISTICS
        # -----------------------------

        roi_area = 1.0

        if active_roi is not None:

            x1, y1, x2, y2 = active_roi

            roi_area = (
                (x2 - x1) * (y2 - y1)
            ) / (width * height)

        mean_confidence = (
            float(np.mean([
                d["confidence"]
                for d in detections
            ]))
            if detections else 0.0
        )

        region_count = (
            len(multi.regions)
            if args.mode == "v3"
            else int(
                args.mode == "v2"
                and adaptive.roi is not None
            )
        )

        # -----------------------------
        # RENDERING
        # -----------------------------

        t = time.perf_counter()

        key = -1

        if not args.headless:

            # Only draw current-frame detections.
            # No stale bounding boxes.

            for detection in detections:

                x1, y1, x2, y2 = map(
                    int, detection["box"]
                )

                cv2.rectangle(
                    frame,
                    (x1, y1),
                    (x2, y2),
                    (0, 255, 0),
                    2
                )

                label = (
                    f"{detection['class']} "
                    f"{detection['confidence']:.0%}"
                )

                cv2.putText(
                    frame,
                    label,
                    (x1, max(15, y1 - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (0, 255, 0),
                    1
                )

            if args.mode == "v3":

                for i, region in enumerate(
                    multi.regions
                ):

                    x1, y1, x2, y2 = region.box

                    active = (
                        scan == "LOCAL"
                        and i == selected_index
                    )

                    color = (
                        colors[i % len(colors)]
                        if active
                        else (150, 150, 150)
                    )

                    cv2.rectangle(
                        frame,
                        (x1, y1),
                        (x2, y2),
                        color,
                        3 if active else 1
                    )

                    cv2.putText(
                        frame,
                        f"ROI {i + 1}",
                        (x1, max(15, y1 - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        color,
                        2
                    )

            elif active_roi is not None:

                x1, y1, x2, y2 = active_roi

                cv2.rectangle(
                    frame,
                    (x1, y1),
                    (x2, y2),
                    (255, 200, 0),
                    2
                )

            fps = (
                1000 / np.mean(history)
                if history else 0
            )

            hud = [
                "VisionLiteNet Engine V3",
                f"Mode: {args.mode.upper()}",
                f"Scan: {scan}",
                f"Regions: {region_count}",
                f"Objects: {len(detections)}",
                f"Input: {image_size}",
                f"ROI area: {roi_area:.1%}",
                f"Inference: {inference_ms:.1f} ms",
                f"Controller: {controller_ms:.1f} ms",
                f"Decode: {decode_ms:.1f} ms",
                f"Pipeline FPS: {fps:.1f}"
            ]

            cv2.rectangle(
                frame,
                (5, 5),
                (345, 255),
                (15, 15, 15),
                -1
            )

            for i, text in enumerate(hud):

                cv2.putText(
                    frame,
                    text,
                    (15, 24 + i * 21),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.52,
                    (255, 255, 255),
                    1
                )

            preview_scale = min(
                1280 / width,
                720 / height,
                1.0
            )

            preview = cv2.resize(
                frame,
                (
                    int(width * preview_scale),
                    int(height * preview_scale)
                )
            )

            cv2.imshow(
                "VisionLiteNet CCTV V3",
                preview
            )

            key = cv2.waitKey(1) & 0xFF

        render_ms = (
            time.perf_counter() - t
        ) * 1000

        pipeline_ms = (
            time.perf_counter() - frame_start
        ) * 1000

        history.append(pipeline_ms)

        records.append({
            "frame": frame_id,
            "engine": args.mode,
            "scan": scan,
            "image_size": image_size,
            "regions": region_count,
            "selected_roi": (
                selected_index + 1
                if selected_index is not None
                else 0
            ),
            "rejected_regions": (
                multi.rejected_regions
                if args.mode == "v3"
                else 0
            ),
            "objects": len(detections),
            "mean_confidence": mean_confidence,
            "roi_area": roi_area,
            "decode_ms": decode_ms,
            "controller_ms": controller_ms,
            "inference_ms": inference_ms,
            "processing_ms": processing_ms,
            "render_ms": render_ms,
            "pipeline_ms": pipeline_ms,
            "pipeline_fps": 1000 / pipeline_ms,
            "headless": args.headless
        })

        if frame_id % 30 == 0:

            print(
                f"Frame {frame_id} | "
                f"{scan} | "
                f"FPS: {1000 / np.mean(history):.2f}"
            )

        if key == ord("q"):
            break

finally:

    cap.release()
    cv2.destroyAllWindows()

    if records:

        run_id = time.strftime(
            "%Y%m%d_%H%M%S"
        )

        output_file = OUTPUT / (
            f"{args.mode}_{run_id}.csv"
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
