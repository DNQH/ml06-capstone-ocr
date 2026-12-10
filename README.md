---
title: Scene Text & Receipt OCR
emoji: 📄
colorFrom: blue
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
---

# Đồ án cuối khoá: Object Detection & Object Recognition
**Đề tài:** Phát hiện và nhận diện chữ trên biển hiệu & hoá đơn (Scene Text & Receipt OCR)  
**Lớp:** Machine & Deep Learning 06 — CyberSoft

---

## 1. Mục tiêu đồ án

Đồ án xây dựng pipeline kết hợp hai bài toán **Object Detection** và **Object Recognition** trên dữ liệu ảnh biển báo, bảng hiệu và hoá đơn bán lẻ:

1. **Object / Text Detection (`Ultralytics YOLO11n`)**: Phát hiện vị trí các vùng chứa chữ trong ảnh dưới dạng `bounding boxes (x1, y1, x2, y2)`, sau đó gom dòng và sắp xếp lại theo thứ tự đọc từ trên xuống dưới, từ trái sang phải.
2. **Object / Text Recognition (`PyTorch CRNN` & `PaddleOCR ONNX`)**:
   - Tự xây dựng và huấn luyện mạng **CRNN** trên PyTorch gồm **7 lớp CNN + 2 lớp Bidirectional LSTM + hàm mất mát CTC Loss** để đọc nội dung từ từng vùng ảnh đã cắt.
   - Tích hợp thêm nhánh **PaddleOCR (ONNX)** để xử lý tốt hơn các ảnh chụp thực tế có nhiều phông chữ hoặc góc chụp phức tạp, đồng thời dùng Regex bóc tách thông tin hoá đơn (`tên cửa hàng`, `ngày`, `số điện thoại`, `danh sách món`, `tổng tiền`).
3. **Deployment & Monitoring**: Đóng gói giao diện demo bằng **Streamlit + Docker**, lưu lịch sử suy luận vào SQLite để theo dõi thời gian chạy thực tế (`P50 / P95 Latency`).

---

## 2. Kết quả huấn luyện và đánh giá trên tập Test

> **Lưu ý về dữ liệu:** Tập train/val/test gồm **260 ảnh biển hiệu và hoá đơn được tạo tự động bằng script** (`src/data_pipeline.py`), chưa dùng ảnh chụp thực tế (code có sẵn hàm đọc ICDAR 2003 nhưng lần chạy này không có bộ dữ liệu đó). Vì ảnh tạo ra khá "sạch" và cùng phân phối giữa train và test, các chỉ số bên dưới cao hơn nhiều so với khi chạy trên ảnh thật. Code dự án được viết với sự hỗ trợ của công cụ AI.

### 2.1. Bài toán Text Detection (Fine-tune `YOLO11n`, 12 epochs, `imgsz=480`)

| Chỉ số | Kết quả tập Test |
| :--- | :---: |
| Precision | 99.86% |
| Recall | 100.00% |
| F1-Score | 99.93% |
| mAP@50 | 100.00% |
| mAP@50-95 | 90.28% |

![YOLO Training Curves](reports/figures/yolo_training_curves.png)

### 2.2. Bài toán Text Recognition (`PyTorch CRNN`: CNN + BiLSTM + CTC, 24 epochs)

| Chỉ số | Kết quả tập Test (225 từ) |
| :--- | :---: |
| Character Accuracy (`1 - CER`) | 99.56% |
| Word Accuracy | 98.67% |
| Character Error Rate (`CER` - Levenshtein) | 0.0044 |

![CRNN Training Curves](reports/figures/crnn_training_curves.png)

![CRNN Truth vs Pred](reports/figures/crnn_truth_vs_pred.png)

### 2.3. Kết quả chạy thử End-to-End và Nhận xét hạn chế

![End-to-End Demo](reports/figures/end_to_end_demo_grid.png)

**Nhận xét & hạn chế thực tế:**
- Trên tập test cùng phân phối (chữ nằm ngang, độ tương phản rõ, bảng ký tự tiếng Anh/số không dấu), cả YOLO11n và CRNN tự train đều hội tụ nhanh và đạt độ chính xác cao.
- Khi thử với ảnh chụp ngoài thực tế bị nghiêng góc lớn, nhoè sáng hoặc chữ tiếng Việt có dấu, mô hình CRNN tự train bị giới hạn bởi tập ký tự CTC (44 ký tự ASCII) và quy mô tập dữ liệu huấn luyện. Việc kết hợp thêm lựa chọn `PaddleOCR ONNX` trên giao diện giúp so sánh trực tiếp giữa model tự huấn luyện và model OCR đa ngôn ngữ trong thực tế.

---

## 3. Cấu trúc thư mục

```text
├── app.py                     # Giao diện Streamlit (Demo, Kết quả đánh giá, Monitoring, Kiến trúc)
├── Dockerfile                 # Cấu hình Docker chạy trên cổng 7860 (Hugging Face Spaces)
├── requirements.txt           # Các thư viện Python sử dụng
├── notebooks/
│   └── Capstone_Scene_Text_Detection_Recognition.ipynb   # Notebook huấn luyện và đánh giá
├── models/
│   ├── yolo_text_detector.pt  # Trọng số YOLO11n sau khi fine-tune
│   ├── crnn_recognizer.pt     # Trọng số mạng CRNN (PyTorch)
│   └── yolo11n.pt             # Trọng số YOLO11n gốc
├── samples/                   # Ảnh mẫu biển báo, bảng hiệu và hoá đơn để test nhanh
├── reports/
│   ├── metrics_summary.json   # Kết quả đánh giá lưu dạng JSON
│   └── figures/               # Các biểu đồ quá trình train và dự đoán trên tập test
├── src/
│   ├── data_pipeline.py       # Đọc XML ICDAR 2003, tiền xử lý CLAHE, tạo Dataset & Vocabulary CTC
│   ├── detector.py            # Class gọi YOLO11n, tính IoU và sắp xếp thứ tự dòng đọc
│   ├── crnn_model.py          # Kiến trúc mạng CRNN (PyTorch) và hàm tính CER (Levenshtein)
│   ├── pipeline.py            # Ghép Detection + Recognition + trích xuất thông tin hoá đơn
│   ├── monitoring.py          # Ghi nhận thời gian xử lý vào SQLite
│   ├── prepare_data.py        # Chuẩn bị dữ liệu train/val/test
│   └── train_models.py        # Script chạy train và xuất biểu đồ đánh giá
└── tests/
    └── test_pipeline.py       # Unit test kiểm tra các hàm xử lý chính
```

---

## 4. Hướng dẫn chạy trên máy cá nhân

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Chạy ứng dụng web tại http://localhost:7860
streamlit run app.py
```

Nếu muốn chạy lại quá trình chuẩn bị dữ liệu, huấn luyện và kiểm thử:

```bash
python -m src.prepare_data
python -m src.train_models
pytest tests/ -v
```
