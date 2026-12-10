"""
Tạo tập dữ liệu train/val/test cho YOLO và CRNN, đồng thời vẽ biểu đồ thống kê dữ liệu (EDA).
"""

import json
from collections import Counter
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.data_pipeline import (
    Vocabulary,
    export_yolo_detection_dataset,
    extract_word_crops,
    generate_synthetic_scene_and_receipt_dataset,
    parse_icdar2003_xml,
)


def prepare_all_datasets(
    raw_dir: str = "data/raw",
    yolo_dir: str = "data/yolo_dataset",
    crnn_dir: str = "data/crnn_dataset",
    num_synthetic: int = 260,
) -> dict:
    raw_path = Path(raw_dir)
    samples = []

    # 1. Include ICDAR 2003 XML data if available under data/raw/
    try:
        icdar_samples = parse_icdar2003_xml(raw_path)
        print(f"Loaded {len(icdar_samples)} real ICDAR 2003 images.")
        samples.extend(icdar_samples)
    except FileNotFoundError:
        print("No local ICDAR 2003 XML archive in data/raw; building Scene Text & Receipt dataset.")

    # 2. Generate rich multi-style Scene Text & Receipt dataset
    synth_samples = generate_synthetic_scene_and_receipt_dataset(
        raw_path / "scene_receipt_bench",
        num_images=num_synthetic,
        seed=42,
    )
    print(f"Generated {len(synth_samples)} annotated Scene Text & Receipt images.")
    samples.extend(synth_samples)

    # 3. Export YOLO Detection dataset (images/{train,val,test} + labels + data.yaml)
    yaml_path = export_yolo_detection_dataset(samples, yolo_dir, seed=42)
    print(f"Exported Ultralytics YOLO dataset -> {yaml_path}")

    # 4. Extract word crops for PyTorch CRNN Text Recognition
    vocab = Vocabulary()
    manifest = extract_word_crops(samples, crnn_dir, vocab=vocab, seed=42)
    for split, items in manifest.items():
        (Path(crnn_dir) / f"{split}_manifest.json").write_text(
            json.dumps(items, indent=2), encoding="utf-8"
        )
    print(
        f"Extracted CRNN word crops -> train={len(manifest['train'])}, "
        f"val={len(manifest['val'])}, test={len(manifest['test'])}"
    )

    # 5. Render EDA Overview Figure (reports/figures/dataset_overview.png)
    fig_dir = Path("reports/figures")
    fig_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, 3, figsize=(13, 7.5))
    fig.suptitle(
        "Exploratory Data Analysis: Scene Text & Receipt Dataset (YOLO + CRNN)",
        fontsize=14,
        fontweight="bold",
    )

    for i in range(3):
        sample = samples[i * 7]
        bgr = cv2.imread(sample.image_path)
        for b in sample.boxes:
            cv2.rectangle(bgr, (b.x, b.y), (b.x + b.w, b.y + b.h), (35, 50, 230), 2)
        axes[0, i].imshow(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        axes[0, i].set_title(f"Sample #{i+1} ({len(sample.boxes)} word boxes)", fontsize=10)
        axes[0, i].axis("off")

    # Distribution plots
    boxes_per_img = [len(s.boxes) for s in samples]
    axes[1, 0].hist(boxes_per_img, bins=12, color="#3b82f6", edgecolor="white")
    axes[1, 0].set_title("Boxes per Image Distribution", fontsize=10)
    axes[1, 0].set_xlabel("Word Boxes / Image")
    axes[1, 0].set_ylabel("Count")

    all_words = [
        lbl for split_items in manifest.values() for _, lbl in split_items
    ]
    word_lengths = [len(w) for w in all_words]
    axes[1, 1].hist(word_lengths, bins=range(1, 16), color="#10b981", edgecolor="white")
    axes[1, 1].set_title("Word Character Length Distribution", fontsize=10)
    axes[1, 1].set_xlabel("Characters / Word")
    axes[1, 1].set_ylabel("Frequency")

    top_words = Counter(all_words).most_common(10)
    axes[1, 2].barh(
        [w for w, _ in reversed(top_words)],
        [c for _, c in reversed(top_words)],
        color="#6366f1",
    )
    axes[1, 2].set_title("Top 10 Frequent Words in Corpus", fontsize=10)
    axes[1, 2].set_xlabel("Occurrences")

    plt.tight_layout()
    eda_fig_path = fig_dir / "dataset_overview.png"
    plt.savefig(eda_fig_path, dpi=150)
    plt.close(fig)

    stats = {
        "total_images": len(samples),
        "total_word_crops": len(all_words),
        "yolo_yaml": str(yaml_path),
        "splits_crops": {k: len(v) for k, v in manifest.items()},
        "vocab_size": vocab.num_classes,
    }
    Path("reports/dataset_stats.json").write_text(
        json.dumps(stats, indent=2), encoding="utf-8"
    )
    return stats


if __name__ == "__main__":
    stats = prepare_all_datasets()
    print("Dataset Summary:", json.dumps(stats, indent=2))
