
import csv
import cv2
import time
import psutil
import numpy as np

from pathlib import Path
from collections import deque
from datetime import datetime

from src.camera import Camera
from src.detector import ObjectDetector

from src.visualization import (
    draw_detections,
    draw_dashboard
)

from configs.baseline import WINDOW_NAME


def main():

    detector = ObjectDetector()
    camera = Camera()

    process = psutil.Process()

    fps_history = deque(maxlen=30)
    latency_history = deque(maxlen=30)

    records = []
    frame_id = 0

    print("VisionLiteNet running.")
    print("Press Q to exit.")

    try:

        while True:

            start = time.perf_counter()

            success, frame = camera.read()

            if not success:
                print("Failed to capture frame.")
                break

            result, latency = detector.predict(frame)

            count = len(result.boxes)

            ram = (
                process.memory_info().rss
                / (1024 ** 2)
            )

            frame = draw_detections(frame, result)

            latency_history.append(latency)

            frame = draw_dashboard(
                frame,
                np.mean(fps_history) if fps_history else 0,
                np.mean(latency_history),
                count,
                ram
            )

            cv2.imshow(WINDOW_NAME, frame)

            key = cv2.waitKey(1) & 0xFF

            elapsed = time.perf_counter() - start
            fps = 1 / max(elapsed, 1e-9)

            fps_history.append(fps)

            frame_id += 1

            records.append({
                "frame": frame_id,
                "fps": fps,
                "latency_ms": latency,
                "frame_time_ms": elapsed * 1000,
                "objects": count,
                "ram_mb": ram
            })

            if key == ord("q"):
                break

    except KeyboardInterrupt:
        pass

    finally:

        camera.release()
        cv2.destroyAllWindows()

        if records:

            Path("results").mkdir(exist_ok=True)

            timestamp = datetime.now().strftime(
                "%Y%m%d_%H%M%S"
            )

            path = Path(
                f"results/baseline_{timestamp}.csv"
            )

            with open(path, "w", newline="") as file:

                writer = csv.DictWriter(
                    file,
                    fieldnames=records[0].keys()
                )

                writer.writeheader()
                writer.writerows(records)

            latencies = [
                r["latency_ms"] for r in records
            ]

            frame_times = [
                r["frame_time_ms"] for r in records
            ]

            print("\n===== BENCHMARK SUMMARY =====")

            print(f"Total frames : {len(records)}")

            print(
                f"Overall FPS  : "
                f"{1000 / np.mean(frame_times):.2f}"
            )

            print(
                f"Mean latency : "
                f"{np.mean(latencies):.2f} ms"
            )

            print(
                f"P95 latency  : "
                f"{np.percentile(latencies, 95):.2f} ms"
            )

            print(
                f"Peak RAM     : "
                f"{max(r['ram_mb'] for r in records):.2f} MB"
            )

            print(f"Results      : {path}")


if __name__ == "__main__":
    main()
