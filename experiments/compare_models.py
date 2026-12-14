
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

MODELS = {
    "V0_Pretrained":
        ROOT / "models/baseline/yolo11n.pt",

    "V1_Finetuned":
        ROOT / "models/trained/best.pt"
}

IMAGE_PATH = ROOT / "datasets/test_images/crowd.jpeg"

OUTPUT = ROOT / "results/model_comparison"
OUTPUT.mkdir(parents=True, exist_ok=True)

IMAGE_SIZES = [320, 416, 640, 960]

GROUND_TRUTH = 17
CONFIDENCE = 0.25
IOU_THRESHOLD = 0.45

WARMUP = 10
REPEATS = 30

torch.set_num_threads(4)

# =====================================
# LOAD IMAGE AND MODELS
# =====================================

image = cv2.imread(str(IMAGE_PATH))

if image is None:
    raise FileNotFoundError(IMAGE_PATH)

models = {}

for name, path in MODELS.items():

    if not path.exists():
        raise FileNotFoundError(path)

    models[name] = YOLO(str(path))

records = []

# =====================================
# BENCHMARK
# =====================================

for size in IMAGE_SIZES:

    for name, model in models.items():

        print(f"\nTesting {name} | {size}")

        config = {
            "imgsz": size,
            "conf": CONFIDENCE,
            "iou": IOU_THRESHOLD,
            "max_det": 1000,
            "device": "cpu",
            "rect": False,
            "verbose": False
        }

        # Warm-up
        for _ in range(WARMUP):
            model.predict(image, **config)

        timings = []

        # Benchmark
        for _ in range(REPEATS):

            start = time.perf_counter()

            result = model.predict(
                image, **config
            )[0]

            elapsed = (
                time.perf_counter() - start
            ) * 1000

            timings.append(elapsed)

        # Person detection
        persons = [
            box for box in result.boxes
            if result.names[int(box.cls.item())]
            == "person"
        ]

        count = len(persons)

        mean_conf = (
            np.mean([
                float(box.conf.item())
                for box in persons
            ])
            if count > 0 else np.nan
        )

        latency = float(np.mean(timings))

        record = {
            "model": name,
            "image_size": size,
            "persons": count,
            "ground_truth": GROUND_TRUTH,
            "count_ratio": count / GROUND_TRUTH * 100,
            "count_error": abs(count - GROUND_TRUTH),
            "mean_confidence": mean_conf,
            "latency_ms": latency,
            "median_latency_ms": np.median(timings),
            "p95_latency_ms": np.percentile(timings, 95),
            "estimated_fps": 1000 / latency
        }

        records.append(record)

        annotated = result.plot(
            line_width=2,
            labels=True
        )

        cv2.imwrite(
            str(OUTPUT / f"{name}_{size}.jpg"),
            annotated
        )

        print(f"Persons    : {count}/{GROUND_TRUTH}")
        print(f"Confidence : {mean_conf:.2%}")
        print(f"Latency    : {latency:.2f} ms")
        print(f"FPS        : {1000 / latency:.2f}")

# =====================================
# SAVE RESULTS
# =====================================

df = pd.DataFrame(records)

df.to_csv(
    OUTPUT / "model_comparison.csv",
    index=False
)

# =====================================
# GENERATE GRAPHS
# =====================================

metrics = [
    ("persons", "Detected Persons"),
    ("count_ratio", "Detection Count Ratio (%)"),
    ("mean_confidence", "Mean Person Confidence"),
    ("latency_ms", "Mean Latency (ms)"),
    ("p95_latency_ms", "P95 Latency (ms)"),
    ("estimated_fps", "Estimated FPS")
]

for column, title in metrics:

    plt.figure(figsize=(10, 5))

    for name in MODELS:

        subset = df[
            df["model"] == name
        ].sort_values("image_size")

        plt.plot(
            subset["image_size"],
            subset[column],
            marker="o",
            linewidth=2,
            label=name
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

print("\n===== FINAL COMPARISON =====")
print(df.round(3).to_string(index=False))

print(f"\nResults saved to: {OUTPUT}")
