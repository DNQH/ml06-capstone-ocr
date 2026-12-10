"""
Unit test kiểm tra các hàm tiền xử lý, mô hình CRNN, sắp xếp bounding box và giao diện Streamlit.
"""

from pathlib import Path

import numpy as np
import torch

from src.crnn_model import CRNN, compute_recognition_metrics, levenshtein_distance
from src.data_pipeline import (
    Vocabulary,
    convert_bbox_to_yolo,
    preprocess_image_for_ocr,
    resize_and_pad_grayscale,
)
from src.detector import DetectedBox, compute_iou, sort_boxes_reading_order
from src.monitoring import InferenceMonitor
from src.pipeline import extract_receipt_fields


def test_vocabulary_ctc_encode_decode() -> None:
    vocab = Vocabulary()
    encoded = vocab.encode("Carling")
    assert len(encoded) == 7
    # Simulate CTC output with blanks (0) and repeated characters
    noisy_seq = [0, encoded[0], encoded[0], 0, encoded[1], encoded[2], encoded[2], encoded[3], encoded[4], encoded[5], encoded[6], 0]
    assert vocab.decode_greedy(noisy_seq) == "carling"


def test_yolo_bbox_conversion() -> None:
    xc, yc, nw, nh = convert_bbox_to_yolo(640, 480, 160, 120, 320, 240)
    assert abs(xc - 0.5) < 1e-5
    assert abs(yc - 0.5) < 1e-5
    assert abs(nw - 0.5) < 1e-5
    assert abs(nh - 0.5) < 1e-5


def test_crnn_forward_shape() -> None:
    vocab = Vocabulary()
    model = CRNN(num_classes=vocab.num_classes, hidden_size=128)
    dummy = torch.randn(4, 1, 32, 128)
    out = model(dummy)
    assert out.shape == (4, 31, vocab.num_classes)


def test_levenshtein_and_recognition_metrics() -> None:
    assert levenshtein_distance("zanussi", "janussi") == 1
    metrics = compute_recognition_metrics(["hsbc", "carling"], ["hsbc", "carlinq"])
    assert metrics["word_accuracy"] == 0.5
    assert metrics["char_accuracy"] > 0.85


def test_reading_order_and_iou() -> None:
    b_right = DetectedBox(200, 50, 300, 90, 0.9, 0, "text")
    b_left = DetectedBox(40, 52, 150, 88, 0.95, 0, "text")
    b_second_line = DetectedBox(45, 140, 180, 180, 0.88, 0, "text")
    ordered = sort_boxes_reading_order([b_second_line, b_right, b_left])
    assert [b.x1 for b in ordered] == [40, 200, 45]
    assert compute_iou((0, 0, 100, 100), (50, 50, 150, 150)) > 0.14


def test_receipt_extraction_and_monitoring(tmp_path: Path) -> None:
    lines = [
        "CYBERSOFT COFFEE HOUSE",
        "Tel: 0909-123-456",
        "Date: 10/12/2026",
        "Espresso Double $4.50",
        "TOTAL $21.06",
    ]
    parsed = extract_receipt_fields(lines)
    assert parsed["merchant"] == "CYBERSOFT COFFEE HOUSE"
    assert parsed["date"] == "10/12/2026"
    assert parsed["total"] == "$21.06"

    mon = InferenceMonitor(db_path=tmp_path / "test_telemetry.db")
    mon.log_event("yolo_paddle", "OK", num_text_regions=5, avg_confidence=0.94, total_ms=42.5)
    summary = mon.get_summary_metrics()
    assert summary["total_requests"] == 1
    assert summary["success_rate_pct"] == 100.0

    img = np.full((64, 128, 3), 180, dtype=np.uint8)
    proc = preprocess_image_for_ocr(img, enhance_contrast=True, denoise=True)
    assert proc.shape == img.shape
    gray_t = resize_and_pad_grayscale(proc[:, :, 0])
    assert gray_t.shape == (1, 32, 128)


def test_streamlit_app_smoke() -> None:
    from streamlit.testing.v1 import AppTest

    app_path = Path(__file__).resolve().parents[1] / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=60)
    at.run()
    assert not at.exception

