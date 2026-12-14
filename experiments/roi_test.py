
import cv2
import torch
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from ultralytics import YOLO

# =====================================
# CONFIGURATION
# =====================================

ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = ROOT / "models/baseline/yolo11n.pt"
IMAGE_PATH = ROOT / "datasets/test_images/crowd.jpeg"

OUTPUT = ROOT / "results/roi_fine_search"
OUTPUT.mkdir(parents=True, exist_ok=True)

IMAGE_SIZES = [
    416,
    448,
    480,
    512,
    544,
    576,
    608,
    640
]

WARMUP = 10
REPEATS = 50

GROUND_TRUTH = 17
CONFIDENCE = 0.25
IOU_THRESHOLD = 0.45

WARMUP = 3
REPEATS = 10

torch.set_num_threads(4)

model = YOLO(str(MODEL_PATH))

# =====================================
# LOAD IMAGE
# =====================================

image = cv2.imread(str(IMAGE_PATH))

if image is None:
    raise FileNotFoundError(IMAGE_PATH)

height, width = image.shape[:2]

print(f"Original image: {width} x {height}")

# =====================================
# ROI SELECTION
# =====================================

scale = min(
    1000 / width,
    800 / height,
    1.0
)

preview = cv2.resize(
    image,
    (
        int(width * scale),
        int(height * scale)
    )
)

x, y, w, h = cv2.selectROI(
    "Select ROI - ENTER to confirm",
    preview,
    showCrosshair=True,
    fromCenter=False
)

cv2.destroyAllWindows()

if w == 0 or h == 0:
    raise RuntimeError("ROI selection cancelled.")

# Convert preview coordinates
# back to original image coordinates

scale_x = width / preview.shape[1]
scale_y = height / preview.shape[0]

x1 = max(0, int(x * scale_x))
y1 = max(0, int(y * scale_y))

x2 = min(width, int((x + w) * scale_x))
y2 = min(height, int((y + h) * scale_y))

roi = image[y1:y2, x1:x2].copy()

if roi.size == 0:
    raise RuntimeError("Invalid ROI.")

roi_area = roi.shape[0] * roi.shape[1]
original_area = width * height

retained_ratio = roi_area / original_area

print("\n===== ROI INFORMATION =====")
print(f"ROI coordinates: {x1}, {y1}, {x2}, {y2}")
print(f"Retained area: {retained_ratio:.2%}")
print(f"Removed area: {1-retained_ratio:.2%}")

cv2.imwrite(
    str(OUTPUT / "selected_roi.jpg"),
    roi
)

preview_roi = image.copy()

cv2.rectangle(
    preview_roi,
    (x1, y1),
    (x2, y2),
    (0, 255, 0),
    3
)

cv2.imwrite(
    str(OUTPUT / "roi_location.jpg"),
    preview_roi
)

# =====================================
# BENCHMARK FUNCTION
# =====================================

def benchmark(method, size):

    config = {
        "imgsz": size,
        "conf": CONFIDENCE,
        "iou": IOU_THRESHOLD,
        "max_det": 1000,
        "device": "cpu",
        "rect": False,
        "verbose": False
    }

    def predict():

        if method == "ROI":
            source = image[y1:y2, x1:x2].copy()
        else:
            source = image

        return model.predict(
            source,
            **config
        )[0]

    # Warm-up
    for _ in range(WARMUP):
        predict()

    timings = []

    # Benchmark
    for _ in range(REPEATS):

        start = time.perf_counter()

        result = predict()

        elapsed = (
            time.perf_counter() - start
        ) * 1000

        timings.append(elapsed)

    latency = float(np.mean(timings))

    person_boxes = [
        box for box in result.boxes
        if result.names[int(box.cls.item())]
        == "person"
    ]

    persons = len(person_boxes)

    # Map bounding boxes to original image
    annotated = image.copy()

    offset_x = x1 if method == "ROI" else 0
    offset_y = y1 if method == "ROI" else 0

    for box in person_boxes:

        bx1, by1, bx2, by2 = map(
            int,
            box.xyxy[0].tolist()
        )

        bx1 += offset_x
        bx2 += offset_x

        by1 += offset_y
        by2 += offset_y

        confidence = float(box.conf.item())

        cv2.rectangle(
            annotated,
            (bx1, by1),
            (bx2, by2),
            (0, 255, 0),
            2
        )

        cv2.putText(
            annotated,
            f"Person {confidence:.2f}",
            (bx1, max(15, by1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 0),
            1
        )

    cv2.imwrite(
        str(OUTPUT / f"{method}_{size}.jpg"),
        annotated
    )

    return {
        "method": method,
        "image_size": size,
        "persons": persons,
        "ground_truth": GROUND_TRUTH,
        "count_ratio": persons / GROUND_TRUTH * 100,
        "count_error": abs(persons - GROUND_TRUTH),
        "latency_ms": latency,
        "p95_latency_ms": float(
            np.percentile(timings, 95)
        ),
        "estimated_fps": 1000 / latency
    }


# =====================================
# RUN EXPERIMENTS
# =====================================

records = []

for size in IMAGE_SIZES:

    for method in ["FULL", "ROI"]:

        print(f"\nTesting {method} | {size}")

        record = benchmark(method, size)
        records.append(record)

        print(f"Persons : {record['persons']}")
        print(f"Latency : {record['latency_ms']:.2f} ms")
        print(f"FPS     : {record['estimated_fps']:.2f}")

df = pd.DataFrame(records)

df.to_csv(
    OUTPUT / "roi_benchmark.csv",
    index=False
)

# =====================================
# GENERATE GRAPHS
# =====================================

metrics = [
    ("persons", "Detected Persons"),
    ("count_ratio", "Detection Count Ratio (%)"),
    ("latency_ms", "Latency (ms)"),
    ("p95_latency_ms", "P95 Latency (ms)"),
    ("estimated_fps", "Estimated FPS")
]

for column, title in metrics:

    plt.figure(figsize=(9, 5))

    for method in ["FULL", "ROI"]:

        subset = df[
            df["method"] == method
        ].sort_values("image_size")

        plt.plot(
            subset["image_size"],
            subset[column],
            marker="o",
            linewidth=2,
            label=method
        )

    if column == "persons":
        plt.axhline(
            GROUND_TRUTH,
            linestyle="--",
            label="Ground Truth"
        )

    if column == "estimated_fps":
        plt.axhline(
            15,
            linestyle="--",
            label="Target FPS"
        )

    plt.title(f"VisionLiteNet - {title}")
    plt.xlabel("Image Size")
    plt.ylabel(title)
    plt.xticks(IMAGE_SIZES)
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        OUTPUT / f"{column}.png",
        dpi=200
    )

    plt.close()

print("\n===== FINAL RESULTS =====")
print(df.round(2).to_string(index=False))

print(f"\nResults saved to: {OUTPUT}")
