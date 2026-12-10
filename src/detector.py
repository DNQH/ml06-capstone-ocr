"""
Module phát hiện vùng chữ và vật thể bằng Ultralytics YOLO.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import List, Sequence, Tuple

import numpy as np


@dataclass
class DetectedBox:
    x1: int
    y1: int
    x2: int
    y2: int
    confidence: float
    class_id: int
    class_name: str

    @property
    def width(self) -> int:
        return max(0, self.x2 - self.x1)

    @property
    def height(self) -> int:
        return max(0, self.y2 - self.y1)


def compute_iou(
    box_a: Tuple[float, float, float, float],
    box_b: Tuple[float, float, float, float],
) -> float:
    """Compute Intersection-over-Union between two (x1, y1, x2, y2) boxes."""
    xa = max(box_a[0], box_b[0])
    ya = max(box_a[1], box_b[1])
    xb = min(box_a[2], box_b[2])
    yb = min(box_a[3], box_b[3])

    inter_w = max(0.0, xb - xa)
    inter_h = max(0.0, yb - ya)
    inter_area = inter_w * inter_h
    if inter_area <= 0.0:
        return 0.0

    area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
    area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
    union_area = area_a + area_b - inter_area
    return float(inter_area / max(1e-6, union_area))


def sort_boxes_reading_order(boxes: Sequence[DetectedBox]) -> List[DetectedBox]:
    """
    Sort detected boxes in natural top-to-bottom, left-to-right reading order
    by grouping boxes with vertically overlapping centers into horizontal lines.
    """
    if not boxes:
        return []

    sorted_by_y = sorted(boxes, key=lambda b: (b.y1 + b.y2) / 2.0)
    lines: List[List[DetectedBox]] = []

    for box in sorted_by_y:
        cy = (box.y1 + box.y2) / 2.0
        placed = False
        for line in lines:
            ref = line[0]
            ref_cy = (ref.y1 + ref.y2) / 2.0
            tol = max(10.0, 0.55 * min(box.height, ref.height))
            if abs(cy - ref_cy) <= tol:
                line.append(box)
                placed = True
                break
        if not placed:
            lines.append([box])

    ordered: List[DetectedBox] = []
    for line in lines:
        line.sort(key=lambda b: b.x1)
        ordered.extend(line)
    return ordered


class YOLODetector:
    """Ultralytics YOLO wrapper for Object Detection and Scene Text Detection."""

    def __init__(self, weights_path: str | Path) -> None:
        from ultralytics import YOLO

        self.weights_path = str(weights_path)
        self.model = YOLO(self.weights_path)

    def detect(
        self,
        image_bgr: np.ndarray,
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.45,
        imgsz: int = 640,
        reading_order: bool = True,
    ) -> List[DetectedBox]:
        results = self.model.predict(
            source=image_bgr,
            conf=conf_threshold,
            iou=iou_threshold,
            imgsz=imgsz,
            verbose=False,
        )
        if not results:
            return []

        res = results[0]
        names = res.names or {}
        h_img, w_img = image_bgr.shape[:2]
        detected: List[DetectedBox] = []

        if res.boxes is not None and len(res.boxes) > 0:
            xyxy = res.boxes.xyxy.detach().cpu().numpy()
            confs = res.boxes.conf.detach().cpu().numpy()
            clss = res.boxes.cls.detach().cpu().numpy().astype(int)

            for (x1, y1, x2, y2), conf, cls_id in zip(xyxy, confs, clss):
                ix1 = max(0, min(w_img - 1, int(round(x1))))
                iy1 = max(0, min(h_img - 1, int(round(y1))))
                ix2 = max(ix1 + 1, min(w_img, int(round(x2))))
                iy2 = max(iy1 + 1, min(h_img, int(round(y2))))
                detected.append(
                    DetectedBox(
                        x1=ix1,
                        y1=iy1,
                        x2=ix2,
                        y2=iy2,
                        confidence=round(float(conf), 4),
                        class_id=int(cls_id),
                        class_name=str(names.get(int(cls_id), f"class_{cls_id}")),
                    )
                )

        return sort_boxes_reading_order(detected) if reading_order else detected
