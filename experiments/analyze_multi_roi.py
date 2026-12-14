
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

FOLDER = ROOT / "results/multi_roi"

OUTPUT = FOLDER / "analysis"
OUTPUT.mkdir(parents=True, exist_ok=True)

datasets = []

for mode in ["full", "v2", "v3"]:

    files = sorted(
        FOLDER.glob(f"{mode}_*.csv"),
        key=lambda p: p.stat().st_mtime,
        reverse=True
    )

    for file in files:

        data = pd.read_csv(file)

        if not data["headless"].all():
            continue

        datasets.append(data)

        print("Loaded:", file.name)

        break

if len(datasets) != 3:

    raise RuntimeError(
        "Run all three headless benchmarks first."
    )

# Compare identical frame ranges.

last_frame = min(
    data["frame"].max()
    for data in datasets
)

df = pd.concat(
    datasets,
    ignore_index=True
)

df = df[
    (df["frame"] > 10)
    & (df["frame"] <= last_frame)
].copy()

if df.empty:
    raise RuntimeError("Insufficient frames.")

summary = df.groupby("engine").agg(

    frames=("frame", "count"),

    mean_inference_ms=(
        "inference_ms", "mean"
    ),

    mean_controller_ms=(
        "controller_ms", "mean"
    ),

    mean_decode_ms=(
        "decode_ms", "mean"
    ),

    mean_render_ms=(
        "render_ms", "mean"
    ),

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

    mean_objects=(
        "objects", "mean"
    ),

    mean_confidence=(
        "mean_confidence", "mean"
    ),

    mean_regions=(
        "regions", "mean"
    ),

    local_scan_ratio=(
        "scan",
        lambda x: (x == "LOCAL").mean()
    ),

    mean_roi_area=(
        "roi_area", "mean"
    ),

    mean_input_pixels=(
        "image_size",
        lambda x: (x ** 2).mean()
    )
)

summary["pipeline_fps"] = (
    1000 / summary["mean_pipeline_ms"]
)

summary = summary.reindex(
    ["full", "v2", "v3"]
)

summary.to_csv(
    OUTPUT / "engine_summary.csv"
)

print(summary.round(3).to_string())

# =====================================
# COMPARISON GRAPHS
# =====================================

metrics = [
    "pipeline_fps",
    "mean_inference_ms",
    "mean_controller_ms",
    "mean_decode_ms",
    "mean_processing_ms",
    "p95_processing_ms",
    "mean_objects",
    "mean_confidence",
    "mean_regions",
    "local_scan_ratio",
    "mean_roi_area",
    "mean_input_pixels"
]

for metric in metrics:

    plt.figure(figsize=(9, 5))

    summary[metric].plot(
        kind="bar",
        rot=0
    )

    plt.title(
        f"VisionLiteNet V3 - {metric}"
    )

    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        OUTPUT / f"{metric}.png",
        dpi=200
    )

    plt.close()

# =====================================
# COMPUTATIONAL PROFILING
# =====================================

columns = [
    "mean_decode_ms",
    "mean_controller_ms",
    "mean_inference_ms",
    "mean_render_ms"
]

profile = summary[columns].copy()

profile["other_ms"] = (
    summary["mean_pipeline_ms"]
    - profile.sum(axis=1)
).clip(lower=0)

profile.plot(
    kind="bar",
    stacked=True,
    figsize=(10, 6),
    rot=0
)

plt.title("Computational Cost Breakdown")
plt.ylabel("Milliseconds")
plt.tight_layout()

plt.savefig(
    OUTPUT / "computational_profile.png",
    dpi=200
)

plt.close()

# =====================================
# V3 SCHEDULER DISTRIBUTION
# =====================================

v3 = df[df["engine"] == "v3"]

v3["scan"].value_counts().to_csv(
    OUTPUT / "scan_distribution.csv"
)

v3["selected_roi"].value_counts().to_csv(
    OUTPUT / "roi_distribution.csv"
)

v3["regions"].value_counts().to_csv(
    OUTPUT / "region_count_distribution.csv"
)

plt.figure(figsize=(12, 5))

plt.plot(
    v3["frame"],
    v3["selected_roi"],
    drawstyle="steps-post"
)

plt.yticks(
    [0, 1, 2, 3],
    ["GLOBAL", "ROI 1", "ROI 2", "ROI 3"]
)

plt.xlabel("Frame")
plt.title("Multi-ROI Scheduling Timeline")
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    OUTPUT / "scheduling_timeline.png",
    dpi=200
)

plt.close()

print("\nAnalysis saved:", OUTPUT)
