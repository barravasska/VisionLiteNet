from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = ROOT / "models" / "baseline" / "yolo11n.pt"
DEVICE = "cpu"

CAMERA_ID = 0
CAMERA_WIDTH = 1280
CAMERA_HEIGHT = 720
CAMERA_FPS = 30

IMAGE_SIZE = 320
CONFIDENCE = 0.50
IOU_THRESHOLD = 0.45
MAX_DETECTIONS = 50

CPU_THREADS = 4
WINDOW_NAME = "VisionLiteNet | Baseline v1.0"

# Preprocessing experiment
ENABLE_CLAHE = True