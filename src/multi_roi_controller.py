
import cv2
import numpy as np

from dataclasses import dataclass


@dataclass
class Region:

    box: tuple
    confidence: float
    object_scale: float
    objects: int
    last_scan: int


class MultiROIController:

    def __init__(self):

        self.regions = []

        self.max_regions = 3
        self.padding = 0.25
        self.min_roi_size = 160
        self.max_roi_area = 0.75

        self.global_interval = 5
        self.last_global = -5

        self.rejected_regions = 0

    def reset(self):

        self.__init__()

    # =================================
    # CREATE ROI
    # =================================

    def create_roi(self, boxes, width, height):

        boxes = np.asarray(boxes)

        x1 = np.min(boxes[:, 0])
        y1 = np.min(boxes[:, 1])
        x2 = np.max(boxes[:, 2])
        y2 = np.max(boxes[:, 3])

        cx = (x1 + x2) / 2
        cy = (y1 + y2) / 2

        rw = max(
            (x2 - x1) * (1 + 2 * self.padding),
            self.min_roi_size
        )

        rh = max(
            (y2 - y1) * (1 + 2 * self.padding),
            self.min_roi_size
        )

        roi = (
            max(0, int(cx - rw / 2)),
            max(0, int(cy - rh / 2)),
            min(width, int(np.ceil(cx + rw / 2))),
            min(height, int(np.ceil(cy + rh / 2)))
        )

        a, b, c, d = roi

        ratio = (
            (c - a) * (d - b)
        ) / (width * height)

        if ratio >= self.max_roi_area:

            self.rejected_regions += 1
            return None

        return roi

    # =================================
    # SPATIAL CLUSTERING
    # =================================

    def build_regions(
        self,
        detections,
        width,
        height,
        frame_id
    ):

        self.regions = []
        self.last_global = frame_id
        self.rejected_regions = 0

        if not detections:
            return

        boxes = np.array([
            d["box"] for d in detections
        ], dtype=np.float32)

        centers = np.column_stack([
            (boxes[:, 0] + boxes[:, 2]) / (2 * width),
            (boxes[:, 1] + boxes[:, 3]) / (2 * height)
        ]).astype(np.float32)

        k = min(
            self.max_regions,
            len(detections)
        )

        criteria = (
            cv2.TERM_CRITERIA_EPS
            + cv2.TERM_CRITERIA_MAX_ITER,
            30,
            0.001
        )

        if k == 1:

            labels = np.zeros(
                len(detections),
                dtype=int
            )

        else:

            _, labels, _ = cv2.kmeans(
                centers,
                k,
                None,
                criteria,
                3,
                cv2.KMEANS_PP_CENTERS
            )

            labels = labels.flatten()

        for cluster_id in range(k):

            indices = np.where(
                labels == cluster_id
            )[0]

            if len(indices) == 0:
                continue

            cluster_boxes = boxes[indices]

            roi = self.create_roi(
                cluster_boxes,
                width,
                height
            )

            if roi is None:
                continue

            confidence = float(np.mean([
                detections[i]["confidence"]
                for i in indices
            ]))

            scales = (
                (cluster_boxes[:, 2] -
                 cluster_boxes[:, 0])
                *
                (cluster_boxes[:, 3] -
                 cluster_boxes[:, 1])
            ) / (width * height)

            self.regions.append(
                Region(
                    box=roi,
                    confidence=confidence,
                    object_scale=float(np.mean(scales)),
                    objects=len(indices),
                    last_scan=frame_id
                )
            )

    # =================================
    # PRIORITY SCORE
    # =================================

    def priority(self, region, frame_id):

        uncertainty = 1 - region.confidence

        small_object = 1 - min(
            region.object_scale / 0.02,
            1.0
        )

        age = min(
            (frame_id - region.last_scan) / 5,
            1.0
        )

        score = (
            0.25 * uncertainty
            + 0.25 * small_object
            + 0.50 * age
        )

        return score

    # =================================
    # SELECT INFERENCE TARGET
    # =================================

    def select(self, frame_id):

        if (
            not self.regions
            or frame_id - self.last_global
            >= self.global_interval
        ):

            return "GLOBAL", None, None

        # Prioritize regions that have not
        # been refreshed since the last global scan.

        unvisited = [
            i for i, region in enumerate(self.regions)
            if region.last_scan == self.last_global
        ]

        candidates = (
            unvisited
            if unvisited
            else range(len(self.regions))
        )

        index = max(
            candidates,
            key=lambda i: self.priority(
                self.regions[i],
                frame_id
            )
        )

        return (
            "LOCAL",
            self.regions[index].box,
            index
        )

    # =================================
    # UPDATE LOCAL REGION
    # =================================

    def update_local(
        self,
        index,
        detections,
        frame_id
    ):

        region = self.regions[index]

        region.last_scan = frame_id
        region.objects = len(detections)

        if detections:

            region.confidence = float(
                np.mean([
                    d["confidence"]
                    for d in detections
                ])
            )

        else:

            region.confidence = 0.0
