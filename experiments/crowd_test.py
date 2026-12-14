
import cv2
import torch
import time
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from collections import Counter
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = ROOT / "models/baseline/yolo11n.pt"
IMAGE_PATH = ROOT / "datasets/test_images/crowd.jpeg"
OUTPUT = ROOT / "results/crowd_test"

OUTPUT.mkdir(parents=True, exist_ok=True)

torch.set_num_threads(4)

model = YOLO(str(MODEL_PATH))

image = cv2.imread(str(IMAGE_PATH))

if image is None:
    raise FileNotFoundError(
        f"Gambar tidak ditemukan: {IMAGE_PATH}"
    )

IMAGE_SIZES = [320, 416, 640, 960]

records = []

for size in IMAGE_SIZES:

    print(f"\nTesting resolution: {size}")

    config = {
        "imgsz": size,
        "conf": 0.25,
        "iou": 0.45,
        "max_det": 1000,
        "device": "cpu",
        "rect": False,
        "verbose": False
    }

    # Warm-up
    for _ in range(3):
        model.predict(image, **config)

    # Benchmark
    timings = []

    for _ in range(10):

        start = time.perf_counter()

        result = model.predict(
            image, **config
        )[0]

        timings.append(
            (time.perf_counter() - start) * 1000
        )

    latency = sum(timings) / len(timings)

    counts = Counter(
        result.names[int(box.cls.item())]
        for box in result.boxes
    )

    total = len(result.boxes)
    persons = counts.get("person", 0)

    confidence = (
        float(result.boxes.conf.mean())
        if total > 0 else float("nan")
    )

    annotated = result.plot(
        line_width=1,
        labels=False
    )

    cv2.imwrite(
        str(OUTPUT / f"crowd_{size}.jpg"),
        annotated
    )

    records.append({
        "image_size": size,
        "total_objects": total,
        "persons": persons,
        "mean_confidence": confidence,
        "latency_ms": latency,
        "estimated_fps": 1000 / latency
    })

    print(f"Objects    : {total}")
    print(f"Persons    : {persons}")
    print(f"Confidence : {confidence:.2%}")
    print(f"Latency    : {latency:.2f} ms")
    print(f"Est. FPS   : {1000 / latency:.2f}")

    print("\nDetected classes:")

    for name, count in counts.items():
        print(f"{name}: {count}")


df = pd.DataFrame(records)

df.to_csv(
    OUTPUT / "crowd_benchmark.csv",
    index=False
)

# Performance graphs
metrics = [
    ("total_objects", "Total Objects"),
    ("persons", "Detected Persons"),
    ("mean_confidence", "Mean Confidence"),
    ("latency_ms", "Latency (ms)"),
    ("estimated_fps", "Estimated FPS")
]

for column, title in metrics:

    plt.figure(figsize=(8, 5))

    plt.plot(
        df["image_size"],
        df[column],
        marker="o",
        linewidth=2
    )

    plt.title(f"VisionLiteNet - {title}")
    plt.xlabel("Image Size")
    plt.ylabel(title)
    plt.xticks(IMAGE_SIZES)
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        OUTPUT / f"{column}.png",
        dpi=200
    )

    plt.close()

print("\n===== FINAL RESULTS =====")
print(df.to_string(index=False))

print(f"\nResults saved to: {OUTPUT}")
