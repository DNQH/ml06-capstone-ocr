"""
Mô hình CRNN (CNN + BiLSTM + CTC Loss) nhận diện chuỗi ký tự trên PyTorch
và các hàm tính điểm đánh giá (Word Accuracy, CER dựa trên khoảng cách Levenshtein).
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.data_pipeline import DEFAULT_ALPHABET, Vocabulary, resize_and_pad_grayscale


class CRNN(nn.Module):
    """
    Convolutional Recurrent Neural Network (Shi et al.) for Sequence / Word Recognition:
      Input: (B, 1, 32, 128) grayscale word crop
      1. 7-layer CNN backbone extracts spatial feature sequence -> (B, 512, 1, 31)
      2. Map-to-Sequence -> (B, 31, 512)
      3. 2-layer Bidirectional LSTM -> (B, 31, 512)
      4. Linear classifier + log_softmax over CTC vocabulary -> (B, 31, num_classes)
    """

    def __init__(
        self,
        num_classes: int,
        hidden_size: int = 256,
        lstm_layers: int = 2,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.cnn = nn.Sequential(
            # Block 1: (1, 32, 128) -> (64, 16, 64)
            nn.Conv2d(1, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            # Block 2: (64, 16, 64) -> (128, 8, 32)
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            # Block 3 & 4: (128, 8, 32) -> (256, 4, 32)
            nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1)),
            # Block 5 & 6: (256, 4, 32) -> (512, 2, 32)
            nn.Conv2d(256, 512, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1)),
            # Block 7: (512, 2, 32) -> (512, 1, 31)
            nn.Conv2d(512, 512, kernel_size=2, stride=1, padding=0),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
        )

        self.rnn = nn.LSTM(
            input_size=512,
            hidden_size=hidden_size,
            num_layers=lstm_layers,
            bidirectional=True,
            batch_first=True,
            dropout=dropout if lstm_layers > 1 else 0.0,
        )
        self.classifier = nn.Linear(hidden_size * 2, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.cnn(x)                 # (B, 512, 1, T)
        features = features.squeeze(2)         # (B, 512, T)
        seq = features.permute(0, 2, 1)        # (B, T, 512)
        rnn_out, _ = self.rnn(seq)             # (B, T, 2*hidden_size)
        logits = self.classifier(rnn_out)      # (B, T, num_classes)
        return F.log_softmax(logits, dim=-1)


def levenshtein_distance(s1: str, s2: str) -> int:
    """Compute exact character-level Levenshtein edit distance."""
    if len(s1) < len(s2):
        return levenshtein_distance(s2, s1)
    if len(s2) == 0:
        return len(s1)

    prev_row = list(range(len(s2) + 1))
    for i, c1 in enumerate(s1):
        curr_row = [i + 1]
        for j, c2 in enumerate(s2):
            insertions = prev_row[j + 1] + 1
            deletions = curr_row[j] + 1
            substitutions = prev_row[j] + (c1 != c2)
            curr_row.append(min(insertions, deletions, substitutions))
        prev_row = curr_row
    return prev_row[-1]


def compute_recognition_metrics(
    predictions: Sequence[str],
    ground_truths: Sequence[str],
) -> Dict[str, float]:
    """
    Compute PyTorch Scoring metrics for Text Recognition:
    - word_accuracy: Exact word match rate (%)
    - cer: Character Error Rate (Levenshtein distance / total ground-truth chars)
    - char_accuracy: max(0, 1 - CER) (%)
    """
    if not ground_truths:
        return {"word_accuracy": 0.0, "cer": 1.0, "char_accuracy": 0.0}

    exact_matches = 0
    total_edits = 0
    total_chars = 0

    for pred, gt in zip(predictions, ground_truths):
        p_norm = pred.strip().lower()
        g_norm = gt.strip().lower()
        if p_norm == g_norm:
            exact_matches += 1
        total_edits += levenshtein_distance(p_norm, g_norm)
        total_chars += max(1, len(g_norm))

    word_acc = exact_matches / float(len(ground_truths))
    cer = total_edits / float(max(1, total_chars))
    char_acc = max(0.0, 1.0 - cer)

    return {
        "word_accuracy": round(word_acc, 4),
        "cer": round(cer, 4),
        "char_accuracy": round(char_acc, 4),
    }


@dataclass
class RecognitionResult:
    text: str
    confidence: float


class CRNNRecognizer:
    """Inference wrapper for trained PyTorch CRNN checkpoint."""

    def __init__(
        self,
        checkpoint_path: str | Path,
        device: Optional[str] = None,
    ) -> None:
        if device is None:
            if torch.cuda.is_available():
                device = "cuda"
            elif torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"
        self.device = torch.device(device)

        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        alphabet = ckpt.get("alphabet", DEFAULT_ALPHABET)
        hidden_size = int(ckpt.get("hidden_size", 256))
        self.img_height = int(ckpt.get("img_height", 32))
        self.img_width = int(ckpt.get("img_width", 128))

        self.vocab = Vocabulary(alphabet=alphabet)
        self.model = CRNN(
            num_classes=self.vocab.num_classes,
            hidden_size=hidden_size,
        )
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.to(self.device)
        self.model.eval()

    @torch.no_grad()
    def predict_crops(self, crops_bgr: Sequence[np.ndarray]) -> List[RecognitionResult]:
        if not crops_bgr:
            return []

        tensors: List[np.ndarray] = []
        for crop in crops_bgr:
            if crop.ndim == 3:
                gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            else:
                gray = crop
            tensors.append(
                resize_and_pad_grayscale(gray, self.img_height, self.img_width)
            )

        batch = torch.from_numpy(np.stack(tensors, axis=0)).to(self.device)
        log_probs = self.model(batch)  # (B, T, C)
        probs = torch.exp(log_probs)
        max_probs, max_idxs = torch.max(probs, dim=-1)

        results: List[RecognitionResult] = []
        for seq_idxs, seq_probs in zip(
            max_idxs.cpu().numpy(), max_probs.cpu().numpy()
        ):
            text = self.vocab.decode_greedy(seq_idxs)
            non_blank_mask = seq_idxs != self.vocab.blank_idx
            if np.any(non_blank_mask):
                conf = float(np.mean(seq_probs[non_blank_mask]))
            else:
                conf = float(np.mean(seq_probs))
            results.append(RecognitionResult(text=text, confidence=round(conf, 4)))

        return results
