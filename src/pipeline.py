"""
Pipeline ghép nối bước phát hiện vùng chữ (YOLO) và bước nhận diện chữ (CRNN / PaddleOCR),
kèm hàm trích xuất thông tin cơ bản trên hoá đơn (tên quán, ngày, tổng tiền).
"""

import re
import time
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from src.crnn_model import CRNNRecognizer
from src.data_pipeline import preprocess_image_for_ocr
from src.detector import DetectedBox, YOLODetector, sort_boxes_reading_order


@dataclass
class OCRRegion:
    x1: int
    y1: int
    x2: int
    y2: int
    det_class: str
    det_confidence: float
    recognized_text: str = ""
    rec_confidence: float = 0.0
    source_engine: str = "yolo"


@dataclass
class PipelineOutput:
    mode: str
    regions: List[OCRRegion]
    scene_objects: List[DetectedBox] = field(default_factory=list)
    full_text: str = ""
    receipt_fields: Dict[str, Any] = field(default_factory=dict)
    detection_ms: float = 0.0
    recognition_ms: float = 0.0
    total_ms: float = 0.0
    annotated_rgb: Optional[np.ndarray] = None


DATE_PATTERN = re.compile(
    r"\b(\d{1,2}[/\-\.]\d{1,2}[/\-\.]\d{2,4}|\d{4}[/\-\.]\d{1,2}[/\-\.]\d{1,2})\b"
)
TOTAL_KEYWORDS = ("total", "tong", "amount due", "grand total", "thanh toan", "balance")
PRICE_PATTERN = re.compile(r"(\$?\s?\d{1,3}(?:[,\.]\d{3})*(?:[\.,]\d{2})?)")
PHONE_PATTERN = re.compile(r"(\+?\d[\d\-\s]{7,13}\d)")


def extract_receipt_fields(text_lines: Sequence[str]) -> Dict[str, Any]:
    """
    Heuristic structured key-value extraction for retail receipts / invoices.
    Extracts merchant title, date, phone, total amount, and priced line items.
    """
    cleaned_lines = [ln.strip() for ln in text_lines if ln and ln.strip()]
    if not cleaned_lines:
        return {}

    merchant = cleaned_lines[0]
    found_date: Optional[str] = None
    found_phone: Optional[str] = None
    found_total: Optional[str] = None
    line_items: List[Dict[str, str]] = []

    for ln in cleaned_lines:
        lower_ln = ln.lower()
        if not found_date:
            m_date = DATE_PATTERN.search(ln)
            if m_date:
                found_date = m_date.group(1)

        if not found_phone and ("tel" in lower_ln or "phone" in lower_ln or "sdt" in lower_ln):
            m_phone = PHONE_PATTERN.search(ln)
            if m_phone:
                found_phone = m_phone.group(1).strip()

        prices = PRICE_PATTERN.findall(ln)
        if any(k in lower_ln for k in TOTAL_KEYWORDS) and "sub" not in lower_ln:
            if prices:
                found_total = prices[-1].strip()
        elif prices and len(ln) > 4:
            price_val = prices[-1].strip()
            if "." in price_val or "$" in price_val or len(price_val.replace(",", "")) >= 4:
                item_name = ln.replace(price_val, "").strip(" :-.\t")
                if item_name and not any(k in lower_ln for k in ("tax", "cash", "change", "date", "tel")):
                    line_items.append({"item": item_name, "price": price_val})

    return {
        "merchant": merchant,
        "date": found_date,
        "phone": found_phone,
        "total": found_total,
        "line_items": line_items[:12],
    }


def draw_annotations(
    image_bgr: np.ndarray,
    regions: Sequence[OCRRegion],
    scene_objects: Sequence[DetectedBox] = (),
) -> np.ndarray:
    """Draw crisp bounding boxes, labels, and recognized text on image (returns RGB)."""
    canvas = image_bgr.copy()

    # Draw general YOLO scene objects in cyan/blue
    for obj in scene_objects:
        cv2.rectangle(canvas, (obj.x1, obj.y1), (obj.x2, obj.y2), (235, 145, 35), 2)
        label = f"{obj.class_name} ({obj.confidence:.2f})"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 1)
        y_top = max(th + 6, obj.y1)
        cv2.rectangle(
            canvas,
            (obj.x1, y_top - th - 6),
            (obj.x1 + tw + 8, y_top),
            (235, 145, 35),
            -1,
        )
        cv2.putText(
            canvas,
            label,
            (obj.x1 + 4, y_top - 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    # Vẽ khung vùng chữ nhận diện được
    for reg in regions:
        color = (40, 50, 225) if reg.recognized_text else (40, 195, 85)
        cv2.rectangle(canvas, (reg.x1, reg.y1), (reg.x2, reg.y2), color, 2)

        if reg.recognized_text:
            ascii_txt = (
                unicodedata.normalize("NFKD", reg.recognized_text.replace("đ", "d").replace("Đ", "D"))
                .encode("ascii", "ignore")
                .decode("ascii")
            )
            disp_txt = (ascii_txt or reg.recognized_text)[:28]
            tag = f"{reg.det_class} ({reg.det_confidence:.2f}): '{disp_txt}'"
        else:
            tag = f"{reg.det_class} ({reg.det_confidence:.2f})"

        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
        y_top = max(th + 6, reg.y1)
        cv2.rectangle(
            canvas,
            (reg.x1, y_top - th - 6),
            (reg.x1 + tw + 8, y_top),
            color,
            -1,
        )
        cv2.putText(
            canvas,
            tag,
            (reg.x1 + 4, y_top - 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    return cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)


class SceneTextOCRPipeline:
    """
    Unified End-to-End Object Detection & Object Recognition Engine.
    Lazily loads models so startup stays fast and memory-efficient.
    """

    def __init__(
        self,
        yolo_text_weights: str | Path = "models/yolo_text_detector.pt",
        crnn_weights: str | Path = "models/crnn_recognizer.pt",
        yolo_general_weights: str | Path = "models/yolo11n.pt",
    ) -> None:
        self.yolo_text_weights = Path(yolo_text_weights)
        self.crnn_weights = Path(crnn_weights)
        self.yolo_general_weights = Path(yolo_general_weights)

        self._yolo_text: Optional[YOLODetector] = None
        self._yolo_general: Optional[YOLODetector] = None
        self._crnn: Optional[CRNNRecognizer] = None
        self._paddle_onnx: Any = None

    def _get_yolo_text(self) -> YOLODetector:
        if self._yolo_text is None:
            weights = (
                self.yolo_text_weights
                if self.yolo_text_weights.exists()
                else self.yolo_general_weights
            )
            self._yolo_text = YOLODetector(weights)
        return self._yolo_text

    def _get_yolo_general(self) -> YOLODetector:
        if self._yolo_general is None:
            weights = (
                self.yolo_general_weights
                if self.yolo_general_weights.exists()
                else "yolo11n.pt"
            )
            self._yolo_general = YOLODetector(weights)
        return self._yolo_general

    def _get_crnn(self) -> Optional[CRNNRecognizer]:
        if self._crnn is None and self.crnn_weights.exists():
            self._crnn = CRNNRecognizer(self.crnn_weights)
        return self._crnn

    def _get_paddle_onnx(self) -> Any:
        if self._paddle_onnx is None:
            from rapidocr_onnxruntime import RapidOCR

            self._paddle_onnx = RapidOCR()
        return self._paddle_onnx

    def run(
        self,
        image_bgr: np.ndarray,
        mode: str = "yolo_paddle",
        conf_threshold: float = 0.25,
        enhance_contrast: bool = True,
        denoise: bool = False,
    ) -> PipelineOutput:
        t_start = time.perf_counter()
        proc_bgr = (
            preprocess_image_for_ocr(
                image_bgr, enhance_contrast=enhance_contrast, denoise=denoise
            )
            if (enhance_contrast or denoise)
            else image_bgr
        )

        regions: List[OCRRegion] = []
        scene_objects: List[DetectedBox] = []
        det_ms = 0.0
        rec_ms = 0.0

        if mode == "yolo_crnn":
            # Stage 1: Fine-tuned Ultralytics YOLO Text Detection
            t0 = time.perf_counter()
            det_boxes = self._get_yolo_text().detect(
                proc_bgr, conf_threshold=conf_threshold, reading_order=True
            )
            det_ms = (time.perf_counter() - t0) * 1000.0

            # Stage 2: Crop & recognize each word with PyTorch CRNN (CNN+BiLSTM+CTC)
            t1 = time.perf_counter()
            crops: List[np.ndarray] = []
            valid_boxes: List[DetectedBox] = []
            for b in det_boxes:
                crop = proc_bgr[b.y1 : b.y2, b.x1 : b.x2]
                if crop.size > 0 and b.width >= 4 and b.height >= 4:
                    crops.append(crop)
                    valid_boxes.append(b)

            crnn = self._get_crnn()
            if crnn is not None and crops:
                preds = crnn.predict_crops(crops)
                for b, p in zip(valid_boxes, preds):
                    regions.append(
                        OCRRegion(
                            x1=b.x1,
                            y1=b.y1,
                            x2=b.x2,
                            y2=b.y2,
                            det_class=b.class_name,
                            det_confidence=b.confidence,
                            recognized_text=p.text,
                            rec_confidence=p.confidence,
                            source_engine="yolo+crnn_pytorch",
                        )
                    )
            else:
                for b in valid_boxes:
                    regions.append(
                        OCRRegion(
                            x1=b.x1,
                            y1=b.y1,
                            x2=b.x2,
                            y2=b.y2,
                            det_class=b.class_name,
                            det_confidence=b.confidence,
                            source_engine="yolo",
                        )
                    )
            rec_ms = (time.perf_counter() - t1) * 1000.0

        elif mode == "yolo_paddle":
            # Stage 1: YOLO General Scene Object Detection
            t0 = time.perf_counter()
            scene_objects = self._get_yolo_general().detect(
                image_bgr, conf_threshold=max(0.30, conf_threshold), reading_order=False
            )
            det_ms = (time.perf_counter() - t0) * 1000.0

            # Stage 2: PaddleOCR (PP-OCRv4 ONNX) Text Detection + Recognition
            t1 = time.perf_counter()
            ocr_engine = self._get_paddle_onnx()
            ocr_res, elapse = ocr_engine(proc_bgr)
            if elapse and isinstance(elapse, (list, tuple)) and len(elapse) >= 2:
                det_ms += float(elapse[0] or 0.0) * 1000.0
                rec_ms += float(elapse[-1] or 0.0) * 1000.0
            else:
                rec_ms = (time.perf_counter() - t1) * 1000.0

            h_img, w_img = proc_bgr.shape[:2]
            raw_boxes: List[Tuple[DetectedBox, str, float]] = []
            if ocr_res:
                for item in ocr_res:
                    quad, text, score = item[0], str(item[1]), float(item[2])
                    if score < conf_threshold:
                        continue
                    xs = [pt[0] for pt in quad]
                    ys = [pt[1] for pt in quad]
                    x1 = max(0, min(w_img - 1, int(round(min(xs)))))
                    y1 = max(0, min(h_img - 1, int(round(min(ys)))))
                    x2 = max(x1 + 1, min(w_img, int(round(max(xs)))))
                    y2 = max(y1 + 1, min(h_img, int(round(max(ys)))))
                    dbox = DetectedBox(
                        x1=x1,
                        y1=y1,
                        x2=x2,
                        y2=y2,
                        confidence=round(score, 4),
                        class_id=0,
                        class_name="text",
                    )
                    raw_boxes.append((dbox, text, round(score, 4)))

            raw_boxes.sort(key=lambda t: ((t[0].y1 + t[0].y2) / 2.0, t[0].x1))
            for dbox, text, score in raw_boxes:
                regions.append(
                    OCRRegion(
                        x1=dbox.x1,
                        y1=dbox.y1,
                        x2=dbox.x2,
                        y2=dbox.y2,
                        det_class="text",
                        det_confidence=score,
                        recognized_text=text,
                        rec_confidence=score,
                        source_engine="paddleocr_v4",
                    )
                )

        else:
            # Pure YOLO Detection mode (both custom text boxes + general objects)
            t0 = time.perf_counter()
            if self.yolo_text_weights.exists():
                text_boxes = self._get_yolo_text().detect(
                    proc_bgr, conf_threshold=conf_threshold, reading_order=True
                )
                for b in text_boxes:
                    regions.append(
                        OCRRegion(
                            x1=b.x1,
                            y1=b.y1,
                            x2=b.x2,
                            y2=b.y2,
                            det_class="text",
                            det_confidence=b.confidence,
                            source_engine="yolo_text",
                        )
                    )
            scene_objects = self._get_yolo_general().detect(
                image_bgr, conf_threshold=conf_threshold, reading_order=False
            )
            det_ms = (time.perf_counter() - t0) * 1000.0

        total_ms = (time.perf_counter() - t_start) * 1000.0
        lines = [r.recognized_text for r in regions if r.recognized_text]
        full_text = "\n".join(lines)
        receipt_fields = extract_receipt_fields(lines) if lines else {}
        annotated_rgb = draw_annotations(image_bgr, regions, scene_objects)

        return PipelineOutput(
            mode=mode,
            regions=regions,
            scene_objects=scene_objects,
            full_text=full_text,
            receipt_fields=receipt_fields,
            detection_ms=round(det_ms, 2),
            recognition_ms=round(rec_ms, 2),
            total_ms=round(total_ms, 2),
            annotated_rgb=annotated_rgb,
        )
