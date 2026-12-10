"""
Xử lý dữ liệu đầu vào cho bài toán phát hiện và nhận diện chữ:
- Đọc file nhãn XML từ bộ dữ liệu ICDAR 2003 (words.xml)
- Tạo thêm dữ liệu biển hiệu và hoá đơn để train/test
- Chuyển toạ độ bounding box sang chuẩn YOLO và tạo Dataset PyTorch cho CRNN
"""

import os
import random
import shutil
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from torch.utils.data import Dataset
import yaml


DEFAULT_ALPHABET = "0123456789abcdefghijklmnopqrstuvwxyz-'.,:/$%"


@dataclass
class WordBox:
    """Single word bounding box and transcription."""
    x: int
    y: int
    w: int
    h: int
    text: str


@dataclass
class SceneTextSample:
    """Image path and all labeled word bounding boxes inside it."""
    image_path: str
    width: int
    height: int
    boxes: List[WordBox]


class Vocabulary:
    """
    Character-level CTC vocabulary.
    Index 0 is strictly reserved for the CTC <BLANK> token.
    """

    def __init__(self, alphabet: str = DEFAULT_ALPHABET) -> None:
        self.alphabet = alphabet
        self.blank_idx = 0
        self.char2idx: Dict[str, int] = {
            ch: idx + 1 for idx, ch in enumerate(self.alphabet)
        }
        self.idx2char: Dict[int, str] = {
            idx + 1: ch for idx, ch in enumerate(self.alphabet)
        }

    @property
    def num_classes(self) -> int:
        return len(self.alphabet) + 1  # +1 for CTC blank

    def clean_text(self, text: str) -> str:
        text = text.strip().lower()
        return "".join(ch for ch in text if ch in self.char2idx)

    def encode(self, text: str) -> List[int]:
        cleaned = self.clean_text(text)
        return [self.char2idx[ch] for ch in cleaned]

    def decode_greedy(self, indices: Sequence[int]) -> str:
        """
        CTC greedy decoding:
        1. Collapse consecutive duplicate indices
        2. Remove blank token (0)
        """
        chars: List[str] = []
        prev_idx: Optional[int] = None
        for idx in indices:
            idx_int = int(idx)
            if idx_int != self.blank_idx and idx_int != prev_idx:
                ch = self.idx2char.get(idx_int, "")
                if ch:
                    chars.append(ch)
            prev_idx = idx_int
        return "".join(chars)

    def decode_batch(self, log_probs: torch.Tensor) -> List[str]:
        """
        Args:
            log_probs: Tensor of shape (batch, time_steps, num_classes)
        """
        preds = torch.argmax(log_probs, dim=-1).detach().cpu().numpy()
        return [self.decode_greedy(seq) for seq in preds]


def convert_bbox_to_yolo(
    img_w: int, img_h: int, x: float, y: float, w: float, h: float
) -> Tuple[float, float, float, float]:
    """
    Convert top-left pixel box (x, y, w, h) into normalized YOLO format:
    (x_center, y_center, width, height) in [0.0, 1.0].
    """
    x1 = max(0.0, min(float(img_w), float(x)))
    y1 = max(0.0, min(float(img_h), float(y)))
    x2 = max(0.0, min(float(img_w), float(x + w)))
    y2 = max(0.0, min(float(img_h), float(y + h)))

    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    xc = (x1 + bw / 2.0) / float(img_w)
    yc = (y1 + bh / 2.0) / float(img_h)
    nw = bw / float(img_w)
    nh = bh / float(img_h)

    return (
        float(np.clip(xc, 0.0, 1.0)),
        float(np.clip(yc, 0.0, 1.0)),
        float(np.clip(nw, 1e-4, 1.0)),
        float(np.clip(nh, 1e-4, 1.0)),
    )


def preprocess_image_for_ocr(
    image_bgr: np.ndarray,
    enhance_contrast: bool = True,
    denoise: bool = False,
) -> np.ndarray:
    """
    Feature engineering / image enhancement before detection & recognition:
    - CLAHE local contrast enhancement on L-channel (LAB space)
    - Optional bilateral filtering that preserves sharp character edges
    """
    out = image_bgr.copy()
    if denoise:
        out = cv2.bilateralFilter(out, d=5, sigmaColor=40, sigmaSpace=40)
    if enhance_contrast:
        lab = cv2.cvtColor(out, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l_ch = clahe.apply(l_ch)
        out = cv2.cvtColor(cv2.merge((l_ch, a_ch, b_ch)), cv2.COLOR_LAB2BGR)
    return out


def parse_icdar2003_xml(dataset_dir: str | Path) -> List[SceneTextSample]:
    """
    Parse ICDAR 2003 SceneTrialTrain words.xml into structured SceneTextSample items.
    """
    dataset_path = Path(dataset_dir)
    xml_path = dataset_path / "words.xml"
    if not xml_path.exists():
        matches = list(dataset_path.rglob("words.xml"))
        if not matches:
            raise FileNotFoundError(f"words.xml not found under {dataset_path}")
        xml_path = matches[0]
        dataset_path = xml_path.parent

    tree = ET.parse(xml_path)
    root = tree.getroot()
    samples: List[SceneTextSample] = []

    for img_elem in root.findall("image"):
        img_rel = img_elem.findtext("imageName")
        if not img_rel:
            continue
        img_full = dataset_path / img_rel
        if not img_full.exists():
            continue

        res_elem = img_elem.find("resolution")
        if res_elem is not None and "x" in res_elem.attrib and "y" in res_elem.attrib:
            img_w = int(res_elem.attrib["x"])
            img_h = int(res_elem.attrib["y"])
        else:
            with Image.open(img_full) as im:
                img_w, img_h = im.size

        tagged_rects = img_elem.find("taggedRectangles")
        if tagged_rects is None:
            continue

        boxes: List[WordBox] = []
        for rect in tagged_rects.findall("taggedRectangle"):
            tag = (rect.findtext("tag") or "").strip()
            if not tag or len(tag) < 1:
                continue
            x = int(float(rect.attrib.get("x", 0)))
            y = int(float(rect.attrib.get("y", 0)))
            w = int(float(rect.attrib.get("width", 0)))
            h = int(float(rect.attrib.get("height", 0)))
            # Clamp negative coordinates present in some ICDAR annotations
            if x < 0:
                w += x
                x = 0
            if y < 0:
                h += y
                y = 0
            if w <= 3 or h <= 3:
                continue
            boxes.append(WordBox(x=x, y=y, w=w, h=h, text=tag))

        if boxes:
            samples.append(
                SceneTextSample(
                    image_path=str(img_full),
                    width=img_w,
                    height=img_h,
                    boxes=boxes,
                )
            )
    return samples


def _load_system_fonts() -> List[str]:
    """Collect clean TrueType fonts across macOS and Linux (Docker/HuggingFace)."""
    candidates = [
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/System/Library/Fonts/Supplemental/Courier New Bold.ttf",
        "/System/Library/Fonts/Supplemental/Georgia Bold.ttf",
        "/System/Library/Fonts/Supplemental/Verdana Bold.ttf",
        "/System/Library/Fonts/Supplemental/Trebuchet MS Bold.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ]
    return [p for p in candidates if os.path.exists(p)]


SCENE_VOCAB_WORDS = [
    "town", "centre", "clacton", "a133", "ipswich", "yarmouth", "chelmsford",
    "harwich", "a120", "london", "a12", "hsbc", "the", "world's", "local",
    "bank", "ladies", "carling", "samsung", "digital", "pocket", "flash",
    "upgrade", "your", "life", "website", "pronto", "office", "freephone",
    "orange", "zanussi", "relations", "manchester", "fluoride", "hotel",
    "colchester", "receipt", "invoice", "total", "subtotal", "cash", "change",
    "coffee", "espresso", "latte", "bakery", "market", "store", "open",
    "exit", "entrance", "station", "parking", "express", "service", "menu",
    "price", "order", "date", "2026", "12.50", "45.00", "9.99", "108.00",
    "cybersoft", "academy", "yolo", "detection", "python", "pytorch",
]


def generate_synthetic_scene_and_receipt_dataset(
    output_dir: str | Path,
    num_images: int = 240,
    seed: int = 42,
) -> List[SceneTextSample]:
    """
    Generate a clean, realistic multi-style Scene Text & Receipt dataset with
    exact word-level ground truth bounding boxes (street signs, storefront
    plaques, and retail receipts). Used both to augment ICDAR 2003 and as a
    reproducible benchmark anywhere.
    """
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)
    out_path = Path(output_dir)
    img_dir = out_path / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    fonts = _load_system_fonts()
    samples: List[SceneTextSample] = []

    palettes = [
        # (bg_rgb, panel_rgb, text_rgb, border_rgb)
        ((215, 224, 232), (245, 247, 250), (20, 25, 35), (30, 80, 160)),     # UK road sign
        ((40, 45, 55), (250, 250, 252), (185, 20, 25), (210, 30, 30)),       # HSBC storefront
        ((55, 38, 25), (72, 48, 30), (225, 190, 95), (190, 155, 70)),        # Brass plaque (LADIES)
        ((18, 22, 28), (25, 30, 38), (245, 245, 248), (210, 40, 40)),        # Dark logo (CARLING)
        ((232, 230, 222), (252, 251, 247), (30, 30, 32), (200, 198, 190)),   # Retail receipt paper
        ((32, 95, 58), (36, 110, 66), (248, 248, 240), (240, 240, 230)),     # Highway green sign
    ]

    for idx in range(num_images):
        is_receipt = (idx % 3 == 2)
        width = 640
        height = 640 if is_receipt else 480

        if is_receipt:
            bg_rgb, panel_rgb, text_rgb, border_rgb = palettes[4]
        else:
            bg_rgb, panel_rgb, text_rgb, border_rgb = rng.choice(palettes)

        # Base canvas with subtle gradient & texture
        arr = np.zeros((height, width, 3), dtype=np.uint8)
        for c in range(3):
            grad = np.linspace(
                max(0, bg_rgb[c] - 18), min(255, bg_rgb[c] + 18), height
            )[:, None]
            arr[:, :, c] = np.clip(grad, 0, 255).astype(np.uint8)
        noise = np_rng.normal(0, 5.0, size=arr.shape)
        arr = np.clip(arr.astype(np.float32) + noise, 0, 255).astype(np.uint8)

        pil_img = Image.fromarray(arr)
        draw = ImageDraw.Draw(pil_img)

        margin_x = rng.randint(35, 65)
        margin_y = rng.randint(30, 55)
        draw.rounded_rectangle(
            [margin_x, margin_y, width - margin_x, height - margin_y],
            radius=12 if not is_receipt else 4,
            fill=panel_rgb,
            outline=border_rgb,
            width=3 if not is_receipt else 1,
        )

        # Add non-text decorative geometry so YOLO learns to distinguish text vs shapes
        if not is_receipt and rng.random() < 0.5:
            deco_y = height - margin_y - 28
            draw.line(
                [(margin_x + 25, deco_y), (width - margin_x - 25, deco_y)],
                fill=border_rgb,
                width=4,
            )

        num_lines = rng.randint(4, 6) if is_receipt else rng.randint(2, 4)
        boxes: List[WordBox] = []
        cursor_y = margin_y + rng.randint(24, 42)

        for line_i in range(num_lines):
            if cursor_y > height - margin_y - 55:
                break
            font_size = rng.randint(20, 28) if is_receipt else rng.randint(26, 46)
            if fonts:
                font = ImageFont.truetype(rng.choice(fonts), font_size)
            else:
                font = ImageFont.load_default()

            words_in_line = rng.randint(2, 3) if is_receipt else rng.randint(1, 3)
            chosen_words: List[str] = []
            for _ in range(words_in_line):
                w_raw = rng.choice(SCENE_VOCAB_WORDS)
                style = rng.random()
                if style < 0.38:
                    w_disp = w_raw.upper()
                elif style < 0.72:
                    w_disp = w_raw.capitalize()
                else:
                    w_disp = w_raw
                chosen_words.append(w_disp)

            cursor_x = margin_x + rng.randint(24, 55)
            max_line_h = 0

            for w_disp in chosen_words:
                bbox = draw.textbbox((cursor_x, cursor_y), w_disp, font=font)
                bx1, by1, bx2, by2 = bbox
                bw = bx2 - bx1
                bh = by2 - by1
                if bx2 > width - margin_x - 20:
                    break

                draw.text((cursor_x, cursor_y), w_disp, fill=text_rgb, font=font)
                pad = 2
                px = max(0, bx1 - pad)
                py = max(0, by1 - pad)
                pw = min(width - px, bw + 2 * pad)
                ph = min(height - py, bh + 2 * pad)
                boxes.append(
                    WordBox(x=int(px), y=int(py), w=int(pw), h=int(ph), text=w_disp.lower())
                )
                cursor_x = bx2 + rng.randint(18, 34)
                max_line_h = max(max_line_h, bh)

            cursor_y += max(max_line_h, font_size) + rng.randint(20, 36)

        if rng.random() < 0.35:
            pil_img = pil_img.filter(ImageFilter.GaussianBlur(radius=0.55))

        img_file = img_dir / f"scene_{idx:04d}.jpg"
        pil_img.save(img_file, quality=93)

        if boxes:
            samples.append(
                SceneTextSample(
                    image_path=str(img_file),
                    width=width,
                    height=height,
                    boxes=boxes,
                )
            )

    return samples


def export_yolo_detection_dataset(
    samples: Sequence[SceneTextSample],
    yolo_root: str | Path,
    train_ratio: float = 0.75,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> Path:
    """
    Split SceneTextSamples into train/val/test and write Ultralytics YOLO format:
      yolo_root/
        images/{train,val,test}/*.jpg
        labels/{train,val,test}/*.txt
        data.yaml
    Returns path to data.yaml.
    """
    root = Path(yolo_root).resolve()
    if root.exists():
        shutil.rmtree(root)

    indices = list(range(len(samples)))
    random.Random(seed).shuffle(indices)

    n_total = len(indices)
    n_train = int(n_total * train_ratio)
    n_val = int(n_total * val_ratio)

    splits = {
        "train": indices[:n_train],
        "val": indices[n_train : n_train + n_val],
        "test": indices[n_train + n_val :],
    }

    for split_name, split_idxs in splits.items():
        img_out_dir = root / "images" / split_name
        lbl_out_dir = root / "labels" / split_name
        img_out_dir.mkdir(parents=True, exist_ok=True)
        lbl_out_dir.mkdir(parents=True, exist_ok=True)

        for k, sample_idx in enumerate(split_idxs):
            sample = samples[sample_idx]
            src_img = Path(sample.image_path)
            stem = f"{split_name}_{k:04d}_{src_img.stem}"
            dst_img = img_out_dir / f"{stem}{src_img.suffix}"
            shutil.copy2(src_img, dst_img)

            lines: List[str] = []
            for box in sample.boxes:
                xc, yc, nw, nh = convert_bbox_to_yolo(
                    sample.width, sample.height, box.x, box.y, box.w, box.h
                )
                lines.append(f"0 {xc:.6f} {yc:.6f} {nw:.6f} {nh:.6f}")

            (lbl_out_dir / f"{stem}.txt").write_text("\n".join(lines), encoding="utf-8")

    data_cfg = {
        "path": str(root),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": 1,
        "names": {0: "text"},
    }
    yaml_path = root / "data.yaml"
    yaml_path.write_text(yaml.safe_dump(data_cfg, sort_keys=False), encoding="utf-8")
    return yaml_path


def extract_word_crops(
    samples: Sequence[SceneTextSample],
    crops_root: str | Path,
    vocab: Vocabulary,
    train_ratio: float = 0.75,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> Dict[str, List[Tuple[str, str]]]:
    """
    Crop word bounding boxes from SceneTextSamples to build train/val/test sets
    for the PyTorch CRNN Text Recognition model.
    Returns dict mapping split -> list of (crop_image_path, cleaned_label).
    """
    root = Path(crops_root).resolve()
    if root.exists():
        shutil.rmtree(root)

    indices = list(range(len(samples)))
    random.Random(seed).shuffle(indices)
    n_total = len(indices)
    n_train = int(n_total * train_ratio)
    n_val = int(n_total * val_ratio)

    split_map = {
        "train": indices[:n_train],
        "val": indices[n_train : n_train + n_val],
        "test": indices[n_train + n_val :],
    }

    manifest: Dict[str, List[Tuple[str, str]]] = {"train": [], "val": [], "test": []}

    for split_name, split_idxs in split_map.items():
        split_dir = root / split_name
        split_dir.mkdir(parents=True, exist_ok=True)
        crop_counter = 0

        for sample_idx in split_idxs:
            sample = samples[sample_idx]
            img = cv2.imread(sample.image_path)
            if img is None:
                continue
            h_img, w_img = img.shape[:2]

            for box in sample.boxes:
                cleaned = vocab.clean_text(box.text)
                if not cleaned:
                    continue
                x1 = max(0, box.x)
                y1 = max(0, box.y)
                x2 = min(w_img, box.x + box.w)
                y2 = min(h_img, box.y + box.h)
                if (x2 - x1) < 6 or (y2 - y1) < 6:
                    continue

                crop = img[y1:y2, x1:x2]
                crop_path = split_dir / f"word_{crop_counter:05d}.png"
                cv2.imwrite(str(crop_path), crop)
                manifest[split_name].append((str(crop_path), cleaned))
                crop_counter += 1

    return manifest


def resize_and_pad_grayscale(
    img_gray: np.ndarray,
    img_height: int = 32,
    img_width: int = 128,
) -> np.ndarray:
    """
    Aspect-ratio preserving resize to height=32, followed by right-padding to
    width=128 so characters are never distorted horizontally.
    Returns float32 tensor array in [-1.0, 1.0] of shape (1, img_height, img_width).
    """
    h, w = img_gray.shape[:2]
    scale = img_height / max(1.0, float(h))
    new_w = max(4, min(img_width, int(round(w * scale))))
    resized = cv2.resize(img_gray, (new_w, img_height), interpolation=cv2.INTER_CUBIC)

    canvas = np.full((img_height, img_width), fill_value=int(np.median(resized)), dtype=np.uint8)
    canvas[:, :new_w] = resized
    norm = (canvas.astype(np.float32) / 255.0 - 0.5) / 0.5
    return norm[np.newaxis, :, :]


class CRNNWordDataset(Dataset):
    """PyTorch Dataset of cropped word images for CRNN + CTC training."""

    def __init__(
        self,
        items: Sequence[Tuple[str, str]],
        vocab: Vocabulary,
        img_height: int = 32,
        img_width: int = 128,
        augment: bool = False,
    ) -> None:
        self.items = list(items)
        self.vocab = vocab
        self.img_height = img_height
        self.img_width = img_width
        self.augment = augment

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, str]:
        img_path, label = self.items[idx]
        gray = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if gray is None:
            gray = np.full((self.img_height, self.img_width), 200, dtype=np.uint8)

        if self.augment:
            # Mild brightness/contrast jitter for robustness
            alpha = random.uniform(0.85, 1.15)
            beta = random.uniform(-12.0, 12.0)
            gray = np.clip(gray.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

        arr = resize_and_pad_grayscale(gray, self.img_height, self.img_width)
        encoded = self.vocab.encode(label)
        return (
            torch.from_numpy(arr),
            torch.tensor(encoded, dtype=torch.long),
            label,
        )


def crnn_collate_fn(
    batch: Sequence[Tuple[torch.Tensor, torch.Tensor, str]]
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, List[str]]:
    """
    Collate variable-length character targets into flat 1D target tensor
    expected by torch.nn.CTCLoss.
    """
    images = torch.stack([b[0] for b in batch], dim=0)
    target_lengths = torch.tensor([len(b[1]) for b in batch], dtype=torch.long)
    targets = torch.cat([b[1] for b in batch], dim=0)
    texts = [b[2] for b in batch]
    return images, targets, target_lengths, texts
