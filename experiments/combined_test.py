
import cv2
import torch
import time
import json
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from ultralytics import YOLO

# =====================================
# 1. CONFIGURATION
# =====================================

ROOT = Path(__file__).resolve().parents[1]

BASELINE_PATH = ROOT / "models/baseline/yolo11n.pt"
TRAINED_PATH = ROOT / "models/trained/best.pt"
IMAGE_PATH = ROOT / "datasets/test_images/crowd.jpeg"

RUN_ID = time.strftime("%Y%m%d_%H%M%S")
OUTPUT = ROOT / "results/combined_test" / RUN_ID

OUTPUT.mkdir(parents=True, exist_ok=True)

IMAGE_SIZES = [320, 416, 640, 960]

GROUND_TRUTH = 17

CONFIDENCE = 0.25
IOU_THRESHOLD = 0.45

WARMUP = 10
REPEATS = 30
SEED = 42

TARGET_PERSONS = 16
TARGET_FPS = 20

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

torch.set_num_threads(4)
torch.set_num_interop_threads(1)

# =====================================
# 2. LOAD MODELS
# =====================================

for path in [BASELINE_PATH, TRAINED_PATH, IMAGE_PATH]:
    if not path.exists():
        raise FileNotFoundError(path)

baseline = YOLO(str(BASELINE_PATH))
finetuned = YOLO(str(TRAINED_PATH))

image = cv2.imread(str(IMAGE_PATH))

if image is None:
    raise RuntimeError("Failed to load image.")

height, width = image.shape[:2]

print(f"Image size: {width} x {height}")

# =====================================
# 3. SELECT ROI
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
    "Select ROI - Press ENTER",
    preview,
    showCrosshair=True,
    fromCenter=False
)

cv2.destroyAllWindows()

if w == 0 or h == 0:
    raise RuntimeError("ROI selection cancelled.")

scale_x = width / preview.shape[1]
scale_y = height / preview.shape[0]

x1 = max(0, int(x * scale_x))
y1 = max(0, int(y * scale_y))

x2 = min(width, int((x + w) * scale_x))
y2 = min(height, int((y + h) * scale_y))

roi = image[y1:y2, x1:x2].copy()

if roi.size == 0:
    raise RuntimeError("Invalid ROI.")

retained_area = (
    roi.shape[0] * roi.shape[1]
) / (width * height)

print(f"ROI retained area: {retained_area:.2%}")

cv2.imwrite(
    str(OUTPUT / "selected_roi.jpg"),
    roi
)

roi_location = image.copy()

cv2.rectangle(
    roi_location,
    (x1, y1),
    (x2, y2),
    (0, 255, 0),
    3
)

cv2.imwrite(
    str(OUTPUT / "roi_location.jpg"),
    roi_location
)

# Save experiment configuration

metadata = {
    "seed": SEED,
    "image": str(IMAGE_PATH),
    "baseline": str(BASELINE_PATH),
    "finetuned": str(TRAINED_PATH),
    "image_sizes": IMAGE_SIZES,
    "ground_truth": GROUND_TRUTH,
    "confidence": CONFIDENCE,
    "iou_threshold": IOU_THRESHOLD,
    "warmup": WARMUP,
    "repeats": REPEATS,
    "device": "cpu",
    "threads": 4,
    "roi_coordinates": [x1, y1, x2, y2],
    "retained_area": retained_area
}

with open(
    OUTPUT / "experiment_config.json",
    "w"
) as f:
    json.dump(metadata, f, indent=4)

# =====================================
# 4. EXPERIMENT CONFIGURATIONS
# =====================================

METHODS = {
    "M0_Baseline": {
        "model": baseline,
        "roi": False
    },
    "M1_ROI": {
        "model": baseline,
        "roi": True
    },
    "M2_Finetuned": {
        "model": finetuned,
        "roi": False
    },
    "M3_Combined": {
        "model": finetuned,
        "roi": True
    }
}

def predict(method, size):

    setup = METHODS[method]

    if setup["roi"]:
        source = image[y1:y2, x1:x2].copy()
    else:
        source = image

    return setup["model"].predict(
        source,
        imgsz=size,
        conf=CONFIDENCE,
        iou=IOU_THRESHOLD,
        max_det=1000,
        device="cpu",
        rect=False,
        verbose=False
    )[0]

# =====================================
# 5. BENCHMARK
# =====================================

records = []
raw_timings = []

for size in IMAGE_SIZES:

    print(f"\n===== IMAGE SIZE {size} =====")

    timings = {
        method: [] for method in METHODS
    }

    predictions = {}

    # Warm-up each configuration

    for method in METHODS:
        print(f"Warming up {method}")

        for _ in range(WARMUP):
            predict(method, size)

    # Interleaved randomized benchmark

    for repeat in range(REPEATS):

        order = list(METHODS.keys())
        random.shuffle(order)

        for method in order:

            start = time.perf_counter()

            result = predict(method, size)

            elapsed = (
                time.perf_counter() - start
            ) * 1000

            timings[method].append(elapsed)
            predictions[method] = result

            raw_timings.append({
                "method": method,
                "image_size": size,
                "repeat": repeat + 1,
                "latency_ms": elapsed
            })

    # =================================
    # 6. PROCESS DETECTION RESULTS
    # =================================

    for method in METHODS:

        result = predictions[method]

        person_boxes = [
            box for box in result.boxes
            if result.names[int(box.cls.item())]
            == "person"
        ]

        persons = len(person_boxes)

        mean_confidence = (
            float(np.mean([
                box.conf.item()
                for box in person_boxes
            ]))
            if persons > 0 else np.nan
        )

        latency = float(
            np.mean(timings[method])
        )

        fps = 1000 / latency

        median_latency = float(
            np.median(timings[method])
        )

        p95_latency = float(
            np.percentile(timings[method], 95)
        )

        std_latency = float(
            np.std(timings[method], ddof=1)
        )

        # Preliminary count-based screening
        # NOT verified detection accuracy

        passed = (
            TARGET_PERSONS <= persons <= GROUND_TRUTH
            and fps >= TARGET_FPS
        )

        records.append({
            "method": method,
            "image_size": size,
            "persons": persons,
            "ground_truth": GROUND_TRUTH,
            "count_ratio": (
                persons / GROUND_TRUTH * 100
            ),
            "count_error": abs(
                persons - GROUND_TRUTH
            ),
            "mean_confidence": mean_confidence,
            "latency_ms": latency,
            "median_latency_ms": median_latency,
            "std_latency_ms": std_latency,
            "p95_latency_ms": p95_latency,
            "estimated_fps": fps,
            "preliminary_pass": passed
        })

        # Restore coordinates

        annotated = image.copy()

        offset_x = (
            x1 if METHODS[method]["roi"] else 0
        )

        offset_y = (
            y1 if METHODS[method]["roi"] else 0
        )

        for box in person_boxes:

            bx1, by1, bx2, by2 = map(
                int,
                box.xyxy[0].tolist()
            )

            bx1 += offset_x
            bx2 += offset_x

            by1 += offset_y
            by2 += offset_y

            conf = float(box.conf.item())

            cv2.rectangle(
                annotated,
                (bx1, by1),
                (bx2, by2),
                (0, 255, 0),
                2
            )

            cv2.putText(
                annotated,
                f"Person {conf:.1%}",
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

        print(f"\n{method}")
        print(f"Persons : {persons}/{GROUND_TRUTH}")
        print(f"Latency : {latency:.2f} ms")
        print(f"P95     : {p95_latency:.2f} ms")
        print(f"FPS     : {fps:.2f}")
        print(f"Screen  : {'PASS' if passed else 'FAIL'}")

# =====================================
# 7. SAVE RESULTS
# =====================================

df = pd.DataFrame(records)

df.to_csv(
    OUTPUT / "combined_benchmark.csv",
    index=False
)

pd.DataFrame(raw_timings).to_csv(
    OUTPUT / "raw_timings.csv",
    index=False
)

# =====================================
# 8. GENERATE GRAPHS
# =====================================

metrics = [
    ("persons", "Detected Persons"),
    ("count_ratio", "Detection Count Ratio (%)"),
    ("mean_confidence", "Mean Confidence"),
    ("latency_ms", "Mean Latency (ms)"),
    ("median_latency_ms", "Median Latency (ms)"),
    ("p95_latency_ms", "P95 Latency (ms)"),
    ("std_latency_ms", "Latency Std Dev (ms)"),
    ("estimated_fps", "Estimated FPS")
]

for column, title in metrics:

    plt.figure(figsize=(11, 6))

    for method in METHODS:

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
            TARGET_FPS,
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

# =====================================
# 9. SPEED-DETECTION TRADE-OFF
# =====================================

plt.figure(figsize=(10, 7))

for method in METHODS:

    subset = df[df["method"] == method]

    plt.scatter(
        subset["estimated_fps"],
        subset["persons"],
        s=80,
        label=method
    )

    for _, row in subset.iterrows():

        plt.annotate(
            str(row["image_size"]),
            (
                row["estimated_fps"],
                row["persons"]
            ),
            xytext=(5, 5),
            textcoords="offset points"
        )

plt.axvline(TARGET_FPS, linestyle="--")
plt.axhline(TARGET_PERSONS, linestyle="--")
plt.xlabel("Estimated FPS")
plt.ylabel("Detected Persons")
plt.title("VisionLiteNet - Speed Detection Trade-off")
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()

plt.savefig(
    OUTPUT / "tradeoff.png",
    dpi=200
)

plt.close()

# =====================================
# 10. FINAL SUMMARY
# =====================================

print("\n===== FINAL RESULTS =====")

print(df.round(3).to_string(index=False))

qualified = df[df["preliminary_pass"]]

print("\n===== QUALIFIED CONFIGURATIONS =====")

if qualified.empty:
    print("No configuration meets preliminary targets.")
else:
    print(
        qualified.sort_values(
            ["persons", "estimated_fps"],
            ascending=False
        ).round(3).to_string(index=False)
    )

print(f"\nResults saved to: {OUTPUT}")
