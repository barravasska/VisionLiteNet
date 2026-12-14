
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]

RESULTS = ROOT / "results"

files = list(RESULTS.glob("baseline_*.csv"))

if not files:
    raise FileNotFoundError(
        "Belum ada hasil benchmark CSV."
    )

latest = max(
    files,
    key=lambda x: x.stat().st_mtime
)

df = pd.read_csv(latest)

output = RESULTS / "plots" / latest.stem
output.mkdir(parents=True, exist_ok=True)

metrics = [
    ("fps", "FPS Performance", "FPS"),
    ("latency_ms", "Inference Latency", "Milliseconds"),
    ("ram_mb", "RAM Usage", "MB")
]

for column, title, ylabel in metrics:

    plt.figure(figsize=(12, 5))

    plt.plot(
        df["frame"],
        df[column],
        alpha=0.4,
        label="Actual"
    )

    plt.plot(
        df["frame"],
        df[column].rolling(
            30, min_periods=1
        ).mean(),
        linewidth=2,
        label="Moving Average"
    )

    plt.axhline(
        df[column].mean(),
        linestyle="--",
        label="Mean"
    )

    plt.title(f"VisionLiteNet - {title}")
    plt.xlabel("Frame")
    plt.ylabel(ylabel)
    plt.grid(alpha=0.2)
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        output / f"{column}.png",
        dpi=200
    )

    plt.close()

print(f"Benchmark source: {latest}")
print(f"Graphs saved to: {output}")

print("\n===== PERFORMANCE SUMMARY =====")

print(
    f"Overall FPS: "
    f"{1000 / df['frame_time_ms'].mean():.2f}"
)

print(
    f"Mean Latency: "
    f"{df['latency_ms'].mean():.2f} ms"
)

print(
    f"P95 Latency: "
    f"{df['latency_ms'].quantile(0.95):.2f} ms"
)

print(
    f"Peak RAM: "
    f"{df['ram_mb'].max():.2f} MB"
)
