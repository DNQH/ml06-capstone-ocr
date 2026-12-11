"""
Ứng dụng web demo bằng Streamlit cho đồ án cuối khoá:
Object Detection & Object Recognition (Scene Text & Receipt OCR).
"""

from dataclasses import asdict
import json
import os
from pathlib import Path
from typing import Dict, Optional

os.environ.setdefault("YOLO_CONFIG_DIR", "/tmp/ultralytics")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplconfig")

import cv2
import numpy as np
import pandas as pd
from PIL import Image
import streamlit as st
import torch

torch.set_num_threads(2)

from src.generate_samples import generate_demo_samples
from src.monitoring import InferenceMonitor
from src.pipeline import SceneTextOCRPipeline


st.set_page_config(
    page_title="Scene Text & Receipt OCR - Capstone Project",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource(show_spinner="Đang tải trọng số mô hình...")
def get_pipeline() -> SceneTextOCRPipeline:
    if not Path("samples").exists() or not list(Path("samples").glob("*.jpg")):
        generate_demo_samples("samples")
    return SceneTextOCRPipeline()


def get_monitor() -> InferenceMonitor:
    return InferenceMonitor()


def load_metrics_report() -> Optional[Dict]:
    report_path = Path("reports/metrics_summary.json")
    if report_path.exists():
        return json.loads(report_path.read_text(encoding="utf-8"))
    return None


SAMPLE_LABELS: Dict[str, str] = {
    "01_uk_road_sign.jpg": "Biển chỉ dẫn giao thông (Town Centre / Chelmsford)",
    "02_storefront_hsbc.jpg": "Bảng hiệu ngân hàng (HSBC)",
    "03_brand_plaque_carling.jpg": "Logo thương hiệu & thiết bị (CARLING / SAMSUNG)",
    "04_coffee_receipt.jpg": "Hoá đơn quán cà phê (CyberSoft Coffee House)",
    "05_supermarket_invoice.jpg": "Hoá đơn siêu thị (Saigon Fresh Market)",
}


def main() -> None:
    st.title("Scene Text & Receipt OCR (YOLO11n + PyTorch CRNN)")
    st.caption(
        "Đồ án cuối khoá Machine & Deep Learning — Kết hợp Object Detection và Object Recognition"
    )

    pipeline = get_pipeline()
    monitor = get_monitor()

    with st.sidebar:
        st.header("Cấu hình mô hình")
        mode_label = st.radio(
            "Chọn pipeline xử lý",
            options=[
                "YOLO + PaddleOCR (Ảnh thực tế & hoá đơn)",
                "YOLO11n + PyTorch CRNN (Mô hình tự train)",
                "Chỉ chạy YOLO Detection (Bounding Box)",
            ],
            index=0,
        )
        mode_map = {
            "YOLO + PaddleOCR (Ảnh thực tế & hoá đơn)": "yolo_paddle",
            "YOLO11n + PyTorch CRNN (Mô hình tự train)": "yolo_crnn",
            "Chỉ chạy YOLO Detection (Bounding Box)": "yolo_general",
        }
        selected_mode = mode_map[mode_label]

        conf_threshold = st.slider(
            "Ngưỡng Confidence",
            min_value=0.10,
            max_value=0.90,
            value=0.25,
            step=0.05,
        )

        st.subheader("Tiền xử lý ảnh")
        enhance_contrast = st.checkbox("Tăng tương phản CLAHE", value=True)
        denoise = st.checkbox("Lọc nhiễu Bilateral", value=False)

        st.divider()
        st.subheader("Trạng thái model")
        yolo_ok = Path("models/yolo_text_detector.pt").exists()
        crnn_ok = Path("models/crnn_recognizer.pt").exists()
        base_ok = Path("models/yolo11n.pt").exists()
        st.caption(f"YOLO Text Detector: {'Đã tải' if yolo_ok else 'Chưa có'}")
        st.caption(f"PyTorch CRNN: {'Đã tải' if crnn_ok else 'Chưa có'}")
        st.caption(f"YOLO11n Base: {'Đã tải' if base_ok else 'Mặc định'}")
        st.caption("PaddleOCR ONNX: Đã tải")

    tab_demo, tab_scoring, tab_monitor, tab_notes = st.tabs(
        [
            "Demo nhận diện",
            "Kết quả huấn luyện & đánh giá",
            "Theo dõi Latency (Monitoring)",
            "Kiến trúc & nhận xét",
        ]
    )

    # ---------------- Tab 1: Demo ----------------
    with tab_demo:
        input_method = st.radio(
            "Nguồn ảnh đầu vào",
            options=[
                "Chọn từ ảnh mẫu có sẵn",
                "Tải ảnh từ máy tính",
                "Chụp từ webcam",
            ],
            horizontal=True,
        )

        image_bgr: Optional[np.ndarray] = None
        image_name = "sample.jpg"

        if input_method == "Chọn từ ảnh mẫu có sẵn":
            sample_files = sorted(Path("samples").glob("*.jpg"))
            sample_names = [p.name for p in sample_files]
            if sample_names:
                chosen_name = st.selectbox(
                    "Chọn ảnh mẫu",
                    options=sample_names,
                    format_func=lambda n: SAMPLE_LABELS.get(n, n),
                )
                image_name = chosen_name
                image_bgr = cv2.imread(str(Path("samples") / chosen_name))
        elif input_method == "Tải ảnh từ máy tính":
            uploaded = st.file_uploader(
                "Chọn file ảnh (JPG, PNG, WEBP)",
                type=["jpg", "jpeg", "png", "webp"],
            )
            if uploaded is not None:
                image_name = uploaded.name
                pil_img = Image.open(uploaded).convert("RGB")
                image_bgr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
        else:
            cam_photo = st.camera_input("Chụp ảnh bảng hiệu hoặc hoá đơn")
            if cam_photo is not None:
                image_name = "camera_capture.jpg"
                pil_img = Image.open(cam_photo).convert("RGB")
                image_bgr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

        if image_bgr is not None:
            try:
                output = pipeline.run(
                    image_bgr=image_bgr,
                    mode=selected_mode,
                    conf_threshold=conf_threshold,
                    enhance_contrast=enhance_contrast,
                    denoise=denoise,
                )
                avg_conf = (
                    float(
                        np.mean(
                            [
                                r.rec_confidence if r.rec_confidence > 0 else r.det_confidence
                                for r in output.regions
                            ]
                        )
                    )
                    if output.regions
                    else 0.0
                )
                monitor.log_event(
                    pipeline_mode=selected_mode,
                    status="OK",
                    num_text_regions=len(output.regions),
                    num_scene_objects=len(output.scene_objects),
                    avg_confidence=avg_conf,
                    detection_ms=output.detection_ms,
                    recognition_ms=output.recognition_ms,
                    total_ms=output.total_ms,
                    image_name=image_name,
                )
            except Exception as exc:
                monitor.log_event(
                    pipeline_mode=selected_mode,
                    status="ERROR",
                    image_name=image_name,
                    error_message=str(exc),
                )
                st.error(f"Lỗi khi xử lý ảnh: {exc}")
                output = None

            if output is not None:
                k1, k2, k3, k4 = st.columns(4)
                k1.metric("Số vùng chữ phát hiện", len(output.regions))
                k2.metric("Số vật thể YOLO", len(output.scene_objects))
                k3.metric("Confidence trung bình", f"{avg_conf * 100:.1f}%")
                k4.metric(
                    "Thời gian xử lý",
                    f"{output.total_ms:.1f} ms",
                    delta=f"Det {output.detection_ms:.0f}ms | Rec {output.recognition_ms:.0f}ms",
                    delta_color="off",
                )

                col_in, col_out = st.columns(2)
                with col_in:
                    st.subheader("Ảnh gốc")
                    st.image(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB), width="stretch")
                with col_out:
                    st.subheader("Kết quả Detection & Recognition")
                    if output.annotated_rgb is not None:
                        st.image(output.annotated_rgb, width="stretch")

                res_left, res_right = st.columns([1.15, 1.0])
                with res_left:
                    st.subheader("Văn bản đọc được")
                    st.text_area(
                        "Nội dung theo thứ tự từ trên xuống dưới:",
                        value=output.full_text or "(Chế độ chỉ phát hiện khung chữ, không chạy nhận diện ký tự)",
                        height=200,
                    )

                    export_payload = {
                        "image": image_name,
                        "mode": output.mode,
                        "latency_ms": {
                            "detection": output.detection_ms,
                            "recognition": output.recognition_ms,
                            "total": output.total_ms,
                        },
                        "receipt_fields": output.receipt_fields,
                        "regions": [asdict(r) for r in output.regions],
                    }
                    st.download_button(
                        "Tải kết quả JSON",
                        data=json.dumps(export_payload, indent=2, ensure_ascii=False),
                        file_name=f"result_{Path(image_name).stem}.json",
                        mime="application/json",
                    )

                with res_right:
                    st.subheader("Thông tin trích xuất (nếu là hoá đơn)")
                    rf = output.receipt_fields
                    if rf:
                        st.markdown(
                            f"- **Tên cửa hàng / tiêu đề:** `{rf.get('merchant') or 'N/A'}`\n"
                            f"- **Ngày:** `{rf.get('date') or 'Không tìm thấy'}`\n"
                            f"- **Số điện thoại:** `{rf.get('phone') or 'Không tìm thấy'}`\n"
                            f"- **Tổng cộng (Total):** `{rf.get('total') or 'Không tìm thấy'}`"
                        )
                        if rf.get("line_items"):
                            st.caption("Các dòng món / sản phẩm tách được:")
                            st.dataframe(
                                pd.DataFrame(rf["line_items"]),
                                width="stretch",
                                hide_index=True,
                            )
                    else:
                        st.info("Chưa tách được trường thông tin hoá đơn từ ảnh này.")

                if output.regions:
                    with st.expander("Xem chi tiết toạ độ từng vùng chữ và ảnh đã crop", expanded=False):
                        rows = []
                        for idx, r in enumerate(output.regions, start=1):
                            rows.append(
                                {
                                    "STT": idx,
                                    "Toạ độ (x1,y1,x2,y2)": f"({r.x1}, {r.y1}, {r.x2}, {r.y2})",
                                    "Class": r.det_class,
                                    "Det Conf": f"{r.det_confidence:.3f}",
                                    "Text nhận diện": r.recognized_text or "-",
                                    "Rec Conf": f"{r.rec_confidence:.3f}" if r.rec_confidence else "-",
                                    "Model": r.source_engine,
                                }
                            )
                        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

                        preview_regs = output.regions[:12]
                        cols = st.columns(4)
                        for i, reg in enumerate(preview_regs):
                            crop_bgr = image_bgr[reg.y1 : reg.y2, reg.x1 : reg.x2]
                            if crop_bgr.size > 0:
                                with cols[i % 4]:
                                    st.image(
                                        cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB),
                                        caption=f"#{i+1}: {reg.recognized_text or reg.det_class} ({reg.det_confidence:.2f})",
                                        width="stretch",
                                    )

    # ---------------- Tab 2: Scoring ----------------
    with tab_scoring:
        report = load_metrics_report()
        if report is None:
            st.warning("Chưa có file reports/metrics_summary.json. Chạy `python -m src.train_models` để huấn luyện.")
        else:
            yolo_m = report.get("yolo_detection", {})
            crnn_m = report.get("crnn_recognition", {})

            st.subheader("1. Kết quả Object Detection (YOLO11n trên tập Test)")
            c1, c2, c3, c4, c5 = st.columns(5)
            c1.metric("Precision", f"{yolo_m.get('precision', 0) * 100:.2f}%")
            c2.metric("Recall", f"{yolo_m.get('recall', 0) * 100:.2f}%")
            c3.metric("F1-Score", f"{yolo_m.get('f1_score', 0) * 100:.2f}%")
            c4.metric("mAP@50", f"{yolo_m.get('map50', 0) * 100:.2f}%")
            c5.metric("mAP@50-95", f"{yolo_m.get('map50_95', 0) * 100:.2f}%")

            fig_y1 = Path("reports/figures/yolo_training_curves.png")
            fig_y2 = Path("reports/figures/yolo_test_predictions.png")
            yc1, yc2 = st.columns([1.25, 1.0])
            if fig_y1.exists():
                yc1.image(str(fig_y1), caption="Quá trình huấn luyện YOLO11n qua 12 epochs", width="stretch")
            if fig_y2.exists():
                yc2.image(str(fig_y2), caption="Kết quả dự đoán bounding box trên tập Test", width="stretch")

            st.divider()
            st.subheader("2. Kết quả Text Recognition (PyTorch CRNN: CNN + BiLSTM + CTC)")
            r1, r2, r3, r4 = st.columns(4)
            r1.metric("Character Accuracy (1 - CER)", f"{crnn_m.get('char_accuracy', 0) * 100:.2f}%")
            r2.metric("Word Accuracy", f"{crnn_m.get('word_accuracy', 0) * 100:.2f}%")
            r3.metric("CER (Levenshtein)", f"{crnn_m.get('cer', 0):.4f}")
            r4.metric("Số mẫu Test", f"{crnn_m.get('test_samples', 0)} từ")

            fig_c1 = Path("reports/figures/crnn_training_curves.png")
            fig_c2 = Path("reports/figures/crnn_truth_vs_pred.png")
            rc1, rc2 = st.columns(2)
            if fig_c1.exists():
                rc1.image(str(fig_c1), caption="CTC Loss và độ chính xác trên tập Validation", width="stretch")
            if fig_c2.exists():
                rc2.image(str(fig_c2), caption="So sánh nhãn thực tế (Truth) và dự đoán (Pred) trên tập Test", width="stretch")

            st.divider()
            st.subheader("3. Thống kê tập dữ liệu và chạy thử End-to-End")
            ec1, ec2 = st.columns(2)
            fig_eda = Path("reports/figures/dataset_overview.png")
            fig_e2e = Path("reports/figures/end_to_end_demo_grid.png")
            if fig_eda.exists():
                ec1.image(str(fig_eda), caption="Phân bố số lượng box và độ dài từ trong tập dữ liệu", width="stretch")
            if fig_e2e.exists():
                ec2.image(str(fig_e2e), caption="Minh hoạ kết quả chạy End-to-End", width="stretch")

    # ---------------- Tab 3: Monitoring ----------------
    with tab_monitor:
        st.subheader("Thống kê thời gian xử lý thực tế (SQLite Log)")
        summary = monitor.get_summary_metrics()
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Tổng số request", summary["total_requests"])
        m2.metric("Tỷ lệ thành công", f"{summary['success_rate_pct']:.1f}%")
        m3.metric("P50 Latency", f"{summary['p50_latency_ms']:.1f} ms")
        m4.metric("P95 Latency", f"{summary['p95_latency_ms']:.1f} ms")
        m5.metric("Confidence TB", f"{summary['avg_confidence'] * 100:.1f}%")

        events = summary["recent_events"]
        if events:
            df_ev = pd.DataFrame(events)
            chart_df = df_ev[["id", "detection_ms", "recognition_ms"]].sort_values("id")
            chart_df = chart_df.set_index("id")
            st.caption("Thời gian chạy bước Detection (ms) và Recognition (ms) qua các lần dự đoán gần nhất:")
            st.bar_chart(chart_df)

            st.caption("Lịch sử các lần chạy gần đây:")
            st.dataframe(
                df_ev[
                    [
                        "id",
                        "timestamp_utc",
                        "pipeline_mode",
                        "image_name",
                        "status",
                        "num_text_regions",
                        "avg_confidence",
                        "detection_ms",
                        "recognition_ms",
                        "total_ms",
                    ]
                ],
                width="stretch",
                hide_index=True,
            )
        else:
            st.info("Chưa có dữ liệu log.")

    # ---------------- Tab 4: Architecture & Notes ----------------
    with tab_notes:
        st.subheader("Quy trình xử lý & nhận xét thực nghiệm")
        st.markdown(
            """
            #### 1. Sự kết hợp giữa Object Detection và Object Recognition
            - **Bước 1 — Object / Text Detection (`YOLO11n`)**: Nhận ảnh gốc và xác định toạ độ `bounding boxes (x1, y1, x2, y2)` của từng vùng có chữ trong ảnh. Sau đó các box được gom dòng theo trục dọc `y` và sắp xếp từ trái sang phải để giữ đúng thứ tự đọc.
            - **Bước 2 — Object / Text Recognition (`CRNN` / `PaddleOCR`)**: Cắt từng vùng ảnh chữ theo toạ độ box, chuẩn hoá về ảnh xám kích thước `32 x 128`, đưa qua mạng **CNN (7 lớp)** để rút trích đặc trưng theo chiều ngang, tiếp tục qua **2 lớp Bidirectional LSTM** và giải mã bằng **CTC Greedy Decoding** để thu được từ hoàn chỉnh.
            - **Bước 3 — Hậu xử lý hoá đơn**: Dùng biểu thức chính quy (Regex) tìm các trường ngày tháng, số điện thoại, dòng sản phẩm có giá tiền và tổng thanh toán (`TOTAL`).

            #### 2. Nhận xét ưu điểm & hạn chế khi thử nghiệm thực tế
            - **Lưu ý dữ liệu:** 260 ảnh train/val/test được tạo tự động bằng script, chưa phải ảnh chụp thực tế, nên các chỉ số đánh giá cao hơn nhiều so với khi chạy trên ảnh thật.
            - Mô hình **YOLO11n + CRNN tự train** hội tụ nhanh và đạt độ chính xác rất cao (~98.7% Word Accuracy) trên các ảnh biển hiệu và hoá đơn nằm ngang, chữ Latin không dấu cùng phân phối với tập train.
            - **Hạn chế của nhánh CRNN tự train**: Do bộ từ điển CTC hiện tại giới hạn ở 44 ký tự ASCII cơ bản (chữ cái không dấu, chữ số và một số dấu câu) và dữ liệu train chưa có nhiều biến dạng phối cảnh góc nghiêng lớn, nên khi đưa ảnh chụp ngoài đời bị nghiêng, bóng đổ mạnh hoặc hoá đơn tiếng Việt có dấu thì kết quả đọc sẽ giảm.
            - **Giải pháp khắc phục trong đồ án**: Tích hợp thêm tuỳ chọn **YOLO + PaddleOCR (ONNX)** để so sánh trực tiếp với mô hình tự train, giúp ứng dụng đọc tốt cả ảnh chụp hoá đơn và biển hiệu thực tế nhiều phông chữ.
            """
        )


if __name__ == "__main__":
    main()
