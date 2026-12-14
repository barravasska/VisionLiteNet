
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

FOLDER = ROOT / "results/adaptive_roi"

files = sorted(
    FOLDER.glob("benchmark_*.csv"),
    key=lambda p: p.stat().st_mtime
)

if not files:
    raise FileNotFoundError(
        "Run adaptive_roi.py first."
    )

df = pd.read_csv(files[-1])

OUTPUT = FOLDER / (
    files[-1].stem + "_analysis"
)

OUTPUT.mkdir(
    parents=True,
    exist_ok=True
)

# Identify each continuous engine session

df["segment"] = (
    df["engine"] != df["engine"].shift()
).cumsum()

# Remove first 10 frames per session

df = df[
    df.groupby("segment").cumcount() >= 10
].copy()

if df.empty:
    raise RuntimeError(
        "Not enough benchmark frames."
    )

summary = df.groupby("engine").agg(

    frames=("frame", "count"),

    mean_processing_ms=(
        "processing_ms", "mean"
    ),

    p95_processing_ms=(
        "processing_ms",
        lambda x: x.quantile(0.95)
    ),

    mean_pipeline_ms=(
        "pipeline_ms", "mean"
    ),

    mean_confidence=(
        "mean_confidence", "mean"
    ),

    mean_objects=("objects", "mean"),

    mean_roi_area=("roi_area", "mean"),

    global_ratio=(
        "scan",
        lambda x: (x == "GLOBAL").mean()
    ),

    mean_input_pixels=(
        "image_size",
        lambda x: (x ** 2).mean()
    )
)

summary["pipeline_fps"] = (
    1000 / summary["mean_pipeline_ms"]
)

summary.to_csv(
    OUTPUT / "engine_summary.csv"
)

print(summary.round(3).to_string())

metrics = [
    "pipeline_fps",
    "mean_processing_ms",
    "p95_processing_ms",
    "mean_confidence",
    "mean_objects",
    "mean_roi_area",
    "global_ratio",
    "mean_input_pixels"
]

for metric in metrics:

    plt.figure(figsize=(9, 5))

    summary[metric].plot(
        kind="bar",
        rot=0
    )

    plt.title(
        f"VisionLiteNet V2 - {metric}"
    )

    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        OUTPUT / f"{metric}.png",
        dpi=200
    )

    plt.close()

adaptive = df[
    df["engine"] == "ADAPTIVE ROI"
]

if not adaptive.empty:

    adaptive["state"].value_counts().to_csv(
        OUTPUT / "state_distribution.csv"
    )

    adaptive["image_size"].value_counts().to_csv(
        OUTPUT / "resolution_distribution.csv"
    )

    plt.figure(figsize=(12, 5))

    plt.plot(
        adaptive["frame"],
        adaptive["image_size"]
    )

    plt.title("Adaptive Resolution Over Time")
    plt.xlabel("Frame")
    plt.ylabel("Input Resolution")
    plt.yticks([320, 416, 640])
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        OUTPUT / "adaptive_resolution.png",
        dpi=200
    )

    plt.close()

    plt.figure(figsize=(12, 5))

    plt.plot(
        adaptive["frame"],
        adaptive["motion_score"] * 100
    )

    plt.title("Motion Score Over Time")
    plt.xlabel("Frame")
    plt.ylabel("Motion Score (%)")
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        OUTPUT / "motion_score.png",
        dpi=200
    )

    plt.close()

print("\nAnalysis saved to:")
print(OUTPUT)
