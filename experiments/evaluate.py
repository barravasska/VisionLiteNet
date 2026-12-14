from pathlib import Path
from ultralytics import YOLO
import torch

ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = ROOT / "models/baseline/yolo11n.pt"

torch.set_num_threads(4)

model = YOLO(str(MODEL_PATH))

metrics = model.val(
    data="coco128.yaml",
    imgsz=320,
    batch=1,
    device="cpu",
    workers=0,
    conf=0.001,
    iou=0.7,
    plots=True,
    project=str(ROOT / "results/evaluation"),
    name="EXP_COCO128_320",
    exist_ok=False
)

print("\n===== MODEL EVALUATION =====")

print(f"Precision : {metrics.box.mp:.4f}")
print(f"Recall    : {metrics.box.mr:.4f}")
print(f"mAP50     : {metrics.box.map50:.4f}")
print(f"mAP50-95  : {metrics.box.map:.4f}")

print("\n===== PER CLASS AP =====")

for class_id, ap in zip(
    metrics.box.ap_class_index,
    metrics.box.ap
):
    print(f"{model.names[int(class_id)]}: {ap:.4f}")