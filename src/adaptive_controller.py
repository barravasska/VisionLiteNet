
import cv2
import numpy as np

from dataclasses import dataclass


@dataclass
class Decision:

    mode: str
    image_size: int
    padding: float
    global_interval: int


class AdaptiveController:

    def __init__(self):

        self.previous_gray = None

        self.motion_score = 0.0
        self.mean_confidence = 0.0
        self.min_confidence = 0.0
        self.min_object_scale = 0.0

        self.roi = None
        self.lost_frames = 0
        self.frames_since_global = 10

        self.latency_ema = None
        self.latency_budget = 50.0

        self.min_roi_size = 160
        self.max_roi_area = 0.85

        self.smoothing = 0.65

        # Avoid continuous expensive refinement
        self.refinement_cooldown = 0

    def reset(self):

        self.__init__()

    # =================================
    # MOTION ESTIMATION
    # =================================

    def analyze_motion(self, frame):

        small = cv2.resize(
            frame,
            (160, 90),
            interpolation=cv2.INTER_AREA
        )

        gray = cv2.cvtColor(
            small,
            cv2.COLOR_BGR2GRAY
        )

        gray = cv2.GaussianBlur(
            gray,
            (5, 5),
            0
        )

        if self.previous_gray is None:

            self.previous_gray = gray
            return 0.0

        difference = cv2.absdiff(
            gray,
            self.previous_gray
        )

        changed = difference > 20

        raw_motion = float(
            np.mean(changed)
        )

        self.motion_score = (
            0.6 * raw_motion
            + 0.4 * self.motion_score
        )

        self.previous_gray = gray

        return self.motion_score

    # =================================
    # DECISION ENGINE
    # =================================

    def decide(self):

        if self.refinement_cooldown > 0:
            self.refinement_cooldown -= 1

        over_budget = (
            self.latency_ema is not None
            and self.latency_ema >
            self.latency_budget
        )

        # Recovery mode
        if self.roi is None or self.lost_frames > 0:

            size = 320

            # Periodic higher-resolution recovery
            if (
                self.lost_frames >= 3
                and self.lost_frames % 5 == 3
                and not over_budget
            ):
                size = 416

            return Decision(
                mode="RECOVERY",
                image_size=size,
                padding=0.35,
                global_interval=1
            )

        # Motion mode
        if self.motion_score >= 0.12:

            return Decision(
                mode="MOTION",
                image_size=320,
                padding=0.50,
                global_interval=3
            )

        # Refinement mode
        uncertain = (
            self.min_confidence < 0.50
            or self.mean_confidence < 0.65
            or self.min_object_scale < 0.06
        )

        if (
            uncertain
            and not over_budget
            and self.refinement_cooldown == 0
        ):

            size = 416

            if (
                self.mean_confidence < 0.40
                and self.latency_ema is not None
                and self.latency_ema < 35
            ):
                size = 640

            self.refinement_cooldown = 5

            return Decision(
                mode="REFINEMENT",
                image_size=size,
                padding=0.35,
                global_interval=5
            )

        # Efficient mode
        return Decision(
            mode="EFFICIENT",
            image_size=320,
            padding=0.20,
            global_interval=5 if uncertain else 10
        )

    # =================================
    # DETECTION FEEDBACK
    # =================================

    def update(
        self,
        detections,
        width,
        height,
        padding,
        latency_ms,
        was_global
    ):

        if self.latency_ema is None:

            self.latency_ema = latency_ms

        else:

            self.latency_ema = (
                0.2 * latency_ms
                + 0.8 * self.latency_ema
            )

        if was_global:

            self.frames_since_global = 0

        else:

            self.frames_since_global += 1

        if not detections:

            self.lost_frames += 1
            self.mean_confidence = 0.0
            self.min_confidence = 0.0
            self.min_object_scale = 0.0
            self.roi = None

            return

        self.lost_frames = 0

        confidences = [
            d["confidence"]
            for d in detections
        ]

        self.mean_confidence = float(
            np.mean(confidences)
        )

        self.min_confidence = float(
            np.min(confidences)
        )

        boxes = np.array([
            d["box"]
            for d in detections
        ], dtype=float)

        object_widths = (
            boxes[:, 2] - boxes[:, 0]
        ) / width

        object_heights = (
            boxes[:, 3] - boxes[:, 1]
        ) / height

        self.min_object_scale = float(
            np.min(
                np.minimum(
                    object_widths,
                    object_heights
                )
            )
        )

        self.update_roi(
            boxes,
            width,
            height,
            padding
        )

    # =================================
    # ADAPTIVE ROI
    # =================================

    def update_roi(
        self,
        boxes,
        width,
        height,
        padding
    ):

        x1 = np.min(boxes[:, 0])
        y1 = np.min(boxes[:, 1])

        x2 = np.max(boxes[:, 2])
        y2 = np.max(boxes[:, 3])

        cx = (x1 + x2) / 2
        cy = (y1 + y2) / 2

        roi_w = max(
            (x2 - x1) * (1 + 2 * padding),
            self.min_roi_size
        )

        roi_h = max(
            (y2 - y1) * (1 + 2 * padding),
            self.min_roi_size
        )

        new_roi = np.array([
            cx - roi_w / 2,
            cy - roi_h / 2,
            cx + roi_w / 2,
            cy + roi_h / 2
        ])

        if self.roi is not None:

            smoothed = (
                self.smoothing * new_roi
                + (1 - self.smoothing)
                * np.array(self.roi)
            )

            new_roi = np.array([
                min(smoothed[0], new_roi[0]),
                min(smoothed[1], new_roi[1]),
                max(smoothed[2], new_roi[2]),
                max(smoothed[3], new_roi[3])
            ])

        x1 = max(0, int(new_roi[0]))
        y1 = max(0, int(new_roi[1]))

        x2 = min(
            width,
            int(np.ceil(new_roi[2]))
        )

        y2 = min(
            height,
            int(np.ceil(new_roi[3]))
        )

        if x2 <= x1 or y2 <= y1:

            self.roi = None
            return

        area_ratio = (
            (x2 - x1) * (y2 - y1)
        ) / (width * height)

        if area_ratio >= self.max_roi_area:

            self.roi = None

        else:

            self.roi = (x1, y1, x2, y2)
