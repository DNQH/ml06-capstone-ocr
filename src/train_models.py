"""
Script huấn luyện và đánh giá 2 mô hình:
1. Fine-tune YOLO11n phát hiện vùng chữ (bounding box)
2. Huấn luyện mạng CRNN (CNN + BiLSTM + CTC Loss) trên PyTorch để đọc từ từ ảnh crop
3. Xuất kết quả đánh giá trên tập test và lưu biểu đồ vào reports/
"""

import json
import os
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

# Keep Ultralytics and Matplotlib configs writable inside workspace/tmp
os.environ.setdefault("YOLO_CONFIG_DIR", str(Path("reports/.ultralytics").resolve()))
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplconfig")

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.crnn_model import CRNN, compute_recognition_metrics
from src.data_pipeline import (
    CRNNWordDataset,
    DEFAULT_ALPHABET,
    Vocabulary,
    crnn_collate_fn,
)
from src.monitoring import InferenceMonitor
from src.pipeline import SceneTextOCRPipeline


def get_best_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def train_yolo_detector(
    data_yaml: str = "data/yolo_dataset/data.yaml",
    base_weights: str = "models/yolo11n.pt",
    out_weights: str = "models/yolo_text_detector.pt",
    epochs: int = 12,
    imgsz: int = 480,
    batch: int = 16,
) -> Dict[str, Any]:
    from ultralytics import YOLO

    device = get_best_device()
    print(f"\n[1/3] Training Ultralytics YOLO Text Detector on device={device}...")
    t0 = time.perf_counter()

    model = YOLO(base_weights)
    project_dir = Path("runs/detect").resolve()
    run_name = "yolo_scene_text"
    if (project_dir / run_name).exists():
        shutil.rmtree(project_dir / run_name)

    model.train(
        data=str(Path(data_yaml).resolve()),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=device,
        workers=0,
        amp=False,
        project=str(project_dir),
        name=run_name,
        exist_ok=True,
        plots=False,
        verbose=True,
    )

    run_dir = project_dir / run_name
    best_pt = run_dir / "weights" / "best.pt"
    if not best_pt.exists():
        best_pt = run_dir / "weights" / "last.pt"

    out_path = Path(out_weights)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best_pt, out_path)

    # Evaluate on held-out test split
    best_model = YOLO(str(out_path))
    val_res = best_model.val(
        data=str(Path(data_yaml).resolve()),
        split="test",
        imgsz=imgsz,
        batch=batch,
        device=device,
        workers=0,
        plots=False,
        verbose=False,
    )

    results_dict = val_res.results_dict
    precision = float(results_dict.get("metrics/precision(B)", 0.0))
    recall = float(results_dict.get("metrics/recall(B)", 0.0))
    map50 = float(results_dict.get("metrics/mAP50(B)", 0.0))
    map50_95 = float(results_dict.get("metrics/mAP50-95(B)", 0.0))
    f1_score = (
        2.0 * precision * recall / max(1e-6, precision + recall)
        if (precision + recall) > 0
        else 0.0
    )

    # Plot YOLO Training Curves from results.csv
    fig_dir = Path("reports/figures")
    fig_dir.mkdir(parents=True, exist_ok=True)
    csv_path = run_dir / "results.csv"
    history_records: List[Dict[str, Any]] = []

    if csv_path.exists():
        df = pd.read_csv(csv_path)
        df.columns = [c.strip() for c in df.columns]
        history_records = df.to_dict(orient="records")

        fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))
        fig.suptitle(
            "Ultralytics YOLO11n Fine-Tuning on Scene Text & Receipts",
            fontsize=13,
            fontweight="bold",
        )
        ep = df["epoch"]

        if "train/box_loss" in df.columns:
            axes[0].plot(ep, df["train/box_loss"], marker="o", label="Train Box Loss", color="#2563eb")
        if "val/box_loss" in df.columns:
            axes[0].plot(ep, df["val/box_loss"], marker="s", label="Val Box Loss", color="#f97316")
        axes[0].set_title("Bounding Box Regression Loss")
        axes[0].set_xlabel("Epoch")
        axes[0].legend()
        axes[0].grid(alpha=0.25)

        if "metrics/precision(B)" in df.columns:
            axes[1].plot(ep, df["metrics/precision(B)"], marker="o", label="Precision", color="#10b981")
        if "metrics/recall(B)" in df.columns:
            axes[1].plot(ep, df["metrics/recall(B)"], marker="s", label="Recall", color="#8b5cf6")
        axes[1].set_title("Validation Precision & Recall")
        axes[1].set_xlabel("Epoch")
        axes[1].set_ylim(0, 1.05)
        axes[1].legend()
        axes[1].grid(alpha=0.25)

        if "metrics/mAP50(B)" in df.columns:
            axes[2].plot(ep, df["metrics/mAP50(B)"], marker="o", label="mAP@50", color="#ef4444")
        if "metrics/mAP50-95(B)" in df.columns:
            axes[2].plot(ep, df["metrics/mAP50-95(B)"], marker="s", label="mAP@50-95", color="#0ea5e9")
        axes[2].set_title("Validation mAP@50 & mAP@50-95")
        axes[2].set_xlabel("Epoch")
        axes[2].set_ylim(0, 1.05)
        axes[2].legend()
        axes[2].grid(alpha=0.25)

        plt.tight_layout()
        plt.savefig(fig_dir / "yolo_training_curves.png", dpi=150)
        plt.close(fig)

    # Render 2x2 YOLO Test Predictions figure
    test_imgs = sorted((Path(data_yaml).parent / "images" / "test").glob("*.jpg"))[:4]
    if test_imgs:
        fig, axes = plt.subplots(2, 2, figsize=(11, 8))
        fig.suptitle(
            "YOLO Test Split Predictions (Detected Word Bounding Boxes)",
            fontsize=13,
            fontweight="bold",
        )
        for ax, img_p in zip(axes.flat, test_imgs):
            preds = best_model.predict(str(img_p), conf=0.25, imgsz=imgsz, verbose=False)
            plotted_bgr = preds[0].plot(line_width=2, font_size=10)
            ax.imshow(cv2.cvtColor(plotted_bgr, cv2.COLOR_BGR2RGB))
            ax.set_title(f"{img_p.name} ({len(preds[0].boxes)} boxes)", fontsize=10)
            ax.axis("off")
        plt.tight_layout()
        plt.savefig(fig_dir / "yolo_test_predictions.png", dpi=150)
        plt.close(fig)

    elapsed = round(time.perf_counter() - t0, 2)
    summary = {
        "architecture": "Ultralytics YOLO11n (Fine-tuned Scene Text Detector)",
        "epochs": epochs,
        "imgsz": imgsz,
        "device": device,
        "training_seconds": elapsed,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1_score": round(f1_score, 4),
        "map50": round(map50, 4),
        "map50_95": round(map50_95, 4),
        "weights_path": str(out_path),
        "history": history_records,
    }
    print(
        f"YOLO Test Scoring -> Precision={precision:.4f}, Recall={recall:.4f}, "
        f"mAP@50={map50:.4f}, mAP@50-95={map50_95:.4f} ({elapsed}s)"
    )
    return summary


def train_crnn_recognizer(
    crnn_dir: str = "data/crnn_dataset",
    out_weights: str = "models/crnn_recognizer.pt",
    epochs: int = 24,
    batch_size: int = 32,
    lr: float = 1.2e-3,
) -> Dict[str, Any]:
    device_str = get_best_device()
    device = torch.device(device_str)
    print(f"\n[2/3] Training PyTorch CRNN (CNN + BiLSTM + CTC) on device={device_str}...")
    t0 = time.perf_counter()

    root = Path(crnn_dir)
    train_items = json.loads((root / "train_manifest.json").read_text(encoding="utf-8"))
    val_items = json.loads((root / "val_manifest.json").read_text(encoding="utf-8"))
    test_items = json.loads((root / "test_manifest.json").read_text(encoding="utf-8"))

    vocab = Vocabulary(DEFAULT_ALPHABET)
    train_ds = CRNNWordDataset(train_items, vocab=vocab, augment=True)
    val_ds = CRNNWordDataset(val_items, vocab=vocab, augment=False)
    test_ds = CRNNWordDataset(test_items, vocab=vocab, augment=False)

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, num_workers=0, collate_fn=crnn_collate_fn
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False, num_workers=0, collate_fn=crnn_collate_fn
    )
    test_loader = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False, num_workers=0, collate_fn=crnn_collate_fn
    )

    model = CRNN(num_classes=vocab.num_classes, hidden_size=256).to(device)
    ctc_loss_fn = nn.CTCLoss(blank=vocab.blank_idx, zero_infinity=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=lr,
        steps_per_epoch=max(1, len(train_loader)),
        epochs=epochs,
    )

    history: List[Dict[str, float]] = []
    best_char_acc = -1.0
    out_path = Path(out_weights)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        n_batches = 0

        for images, targets, target_lengths, _ in train_loader:
            images = images.to(device)
            optimizer.zero_grad()

            log_probs = model(images)  # (B, T, C)
            bsz, seq_len, _ = log_probs.shape
            # Compute CTCLoss on CPU tensor to remain 100% compatible with MPS/CUDA/CPU
            log_probs_tbc = log_probs.permute(1, 0, 2).cpu()
            input_lengths = torch.full((bsz,), fill_value=seq_len, dtype=torch.long)

            loss = ctc_loss_fn(log_probs_tbc, targets, input_lengths, target_lengths)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            scheduler.step()

            running_loss += float(loss.item())
            n_batches += 1

        train_loss = running_loss / max(1, n_batches)

        # Validation evaluation
        model.eval()
        val_loss_sum = 0.0
        val_batches = 0
        val_preds: List[str] = []
        val_gts: List[str] = []

        with torch.no_grad():
            for images, targets, target_lengths, texts in val_loader:
                images = images.to(device)
                log_probs = model(images)
                bsz, seq_len, _ = log_probs.shape
                log_probs_tbc = log_probs.permute(1, 0, 2).cpu()
                input_lengths = torch.full((bsz,), fill_value=seq_len, dtype=torch.long)
                v_loss = ctc_loss_fn(log_probs_tbc, targets, input_lengths, target_lengths)
                val_loss_sum += float(v_loss.item())
                val_batches += 1

                val_preds.extend(vocab.decode_batch(log_probs))
                val_gts.extend(texts)

        val_loss = val_loss_sum / max(1, val_batches)
        val_metrics = compute_recognition_metrics(val_preds, val_gts)

        rec = {
            "epoch": epoch,
            "train_ctc_loss": round(train_loss, 4),
            "val_ctc_loss": round(val_loss, 4),
            "val_word_accuracy": val_metrics["word_accuracy"],
            "val_char_accuracy": val_metrics["char_accuracy"],
            "val_cer": val_metrics["cer"],
        }
        history.append(rec)

        if val_metrics["char_accuracy"] >= best_char_acc:
            best_char_acc = val_metrics["char_accuracy"]
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "alphabet": DEFAULT_ALPHABET,
                    "hidden_size": 256,
                    "img_height": 32,
                    "img_width": 128,
                    "epoch": epoch,
                    "val_metrics": val_metrics,
                },
                out_path,
            )

        if epoch == 1 or epoch % 4 == 0 or epoch == epochs:
            print(
                f"  Epoch {epoch:02d}/{epochs} | Train CTC={train_loss:.4f} | "
                f"Val CTC={val_loss:.4f} | Word Acc={val_metrics['word_accuracy']*100:.1f}% | "
                f"Char Acc={val_metrics['char_accuracy']*100:.1f}%"
            )

    # Load best checkpoint and score on held-out Test Split
    best_ckpt = torch.load(out_path, map_location="cpu", weights_only=False)
    model.load_state_dict(best_ckpt["model_state_dict"])
    model.to(device)
    model.eval()

    test_preds: List[str] = []
    test_gts: List[str] = []
    sample_Showcase: List[Tuple[np.ndarray, str, str]] = []

    with torch.no_grad():
        for images, _, _, texts in test_loader:
            log_probs = model(images.to(device))
            decoded = vocab.decode_batch(log_probs)
            test_preds.extend(decoded)
            test_gts.extend(texts)
            if len(sample_Showcase) < 20:
                imgs_np = images.cpu().numpy()
                for arr, gt, pr in zip(imgs_np, texts, decoded):
                    if len(sample_Showcase) < 20:
                        gray_vis = ((arr[0] * 0.5 + 0.5) * 255.0).clip(0, 255).astype(np.uint8)
                        sample_Showcase.append((gray_vis, gt, pr))

    test_metrics = compute_recognition_metrics(test_preds, test_gts)
    elapsed = round(time.perf_counter() - t0, 2)

    # Plot CRNN Training Curves
    fig_dir = Path("reports/figures")
    fig_dir.mkdir(parents=True, exist_ok=True)
    ep_axis = [h["epoch"] for h in history]

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))
    fig.suptitle(
        "PyTorch CRNN (CNN + BiLSTM + CTC) Recognition Training Curves",
        fontsize=13,
        fontweight="bold",
    )
    axes[0].plot(ep_axis, [h["train_ctc_loss"] for h in history], marker="o", label="Train CTC Loss", color="#2563eb")
    axes[0].plot(ep_axis, [h["val_ctc_loss"] for h in history], marker="s", label="Val CTC Loss", color="#f97316")
    axes[0].set_title("CTC Sequence Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()
    axes[0].grid(alpha=0.25)

    axes[1].plot(ep_axis, [h["val_char_accuracy"] for h in history], marker="o", label="Char Accuracy (1 - CER)", color="#10b981")
    axes[1].plot(ep_axis, [h["val_word_accuracy"] for h in history], marker="s", label="Exact Word Accuracy", color="#8b5cf6")
    axes[1].set_title("Validation Word & Character Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylim(0, 1.05)
    axes[1].legend()
    axes[1].grid(alpha=0.25)

    plt.tight_layout()
    plt.savefig(fig_dir / "crnn_training_curves.png", dpi=150)
    plt.close(fig)

    # Vẽ lưới 4x5 ảnh từ trên tập test (Truth vs Pred)
    if sample_Showcase:
        rows, cols = 4, 5
        fig, axes = plt.subplots(rows, cols, figsize=(13, 6.2))
        fig.suptitle(
            "Object / Text Recognition Test Samples (PyTorch CRNN: Truth vs. Pred)",
            fontsize=13,
            fontweight="bold",
        )
        for idx, ax in enumerate(axes.flat):
            if idx < len(sample_Showcase):
                gray_vis, gt, pr = sample_Showcase[idx]
                ax.imshow(gray_vis, cmap="gray")
                ok = (gt.strip().lower() == pr.strip().lower())
                ax.set_title(
                    f"Truth: {gt} | Pred: {pr}",
                    fontsize=8.5,
                    color="#059669" if ok else "#dc2626",
                    fontweight="bold",
                )
            ax.axis("off")
        plt.tight_layout()
        plt.savefig(fig_dir / "crnn_truth_vs_pred.png", dpi=150)
        plt.close(fig)

    summary = {
        "architecture": "PyTorch CRNN (7-Layer CNN + 2-Layer BiLSTM + CTC Loss)",
        "epochs": epochs,
        "batch_size": batch_size,
        "device": device_str,
        "training_seconds": elapsed,
        "train_samples": len(train_ds),
        "val_samples": len(val_ds),
        "test_samples": len(test_ds),
        "word_accuracy": test_metrics["word_accuracy"],
        "char_accuracy": test_metrics["char_accuracy"],
        "cer": test_metrics["cer"],
        "weights_path": str(out_path),
        "history": history,
    }
    print(
        f"CRNN Test Scoring -> Word Accuracy={test_metrics['word_accuracy']*100:.2f}%, "
        f"Char Accuracy={test_metrics['char_accuracy']*100:.2f}%, CER={test_metrics['cer']:.4f} ({elapsed}s)"
    )
    return summary


def evaluate_end_to_end_demo() -> List[Dict[str, Any]]:
    print("\n[3/3] Running End-to-End Inference Showcase & Seeding Telemetry...")
    pipeline = SceneTextOCRPipeline()
    monitor = InferenceMonitor()
    sample_files = sorted(Path("samples").glob("*.jpg"))

    demo_results: List[Dict[str, Any]] = []
    vis_pairs: List[Tuple[str, np.ndarray]] = []

    for img_path in sample_files:
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            continue
        for mode in ("yolo_paddle", "yolo_crnn"):
            out = pipeline.run(bgr, mode=mode, conf_threshold=0.25)
            avg_conf = (
                float(np.mean([r.rec_confidence or r.det_confidence for r in out.regions]))
                if out.regions
                else 0.0
            )
            monitor.log_event(
                pipeline_mode=mode,
                status="OK",
                num_text_regions=len(out.regions),
                num_scene_objects=len(out.scene_objects),
                avg_confidence=avg_conf,
                detection_ms=out.detection_ms,
                recognition_ms=out.recognition_ms,
                total_ms=out.total_ms,
                image_name=img_path.name,
            )
            if mode == "yolo_paddle" and out.annotated_rgb is not None:
                vis_pairs.append((img_path.name, out.annotated_rgb))
                demo_results.append(
                    {
                        "image": img_path.name,
                        "num_regions": len(out.regions),
                        "total_ms": out.total_ms,
                        "extracted_preview": out.full_text[:180],
                        "receipt_fields": out.receipt_fields,
                    }
                )

    if vis_pairs:
        n = min(4, len(vis_pairs))
        fig, axes = plt.subplots(2, 2, figsize=(13, 9))
        fig.suptitle(
            "End-to-End Detection & Recognition Pipeline Results on Demo Gallery",
            fontsize=13,
            fontweight="bold",
        )
        for ax, (name, rgb) in zip(axes.flat, vis_pairs[:n]):
            ax.imshow(rgb)
            ax.set_title(name, fontsize=10)
            ax.axis("off")
        plt.tight_layout()
        plt.savefig("reports/figures/end_to_end_demo_grid.png", dpi=150)
        plt.close(fig)

    return demo_results


def main() -> None:
    yolo_summary = train_yolo_detector()
    crnn_summary = train_crnn_recognizer()
    e2e_demos = evaluate_end_to_end_demo()

    full_report = {
        "project": "Capstone Final Project - Scene Text & Receipt Object Detection & Recognition",
        "yolo_detection": yolo_summary,
        "crnn_recognition": crnn_summary,
        "end_to_end_demos": e2e_demos,
    }
    out_json = Path("reports/metrics_summary.json")
    out_json.write_text(json.dumps(full_report, indent=2), encoding="utf-8")
    print(f"\nSaved complete Scoring report -> {out_json}")


if __name__ == "__main__":
    main()
