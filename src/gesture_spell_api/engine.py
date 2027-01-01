"""Pure-NumPy 3-layer CNN inference engine with out-of-distribution (OOD) stroke rejection."""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

LABELS = ("meteor", "wind", "barrier")

SPELL_META: dict[str, dict[str, str]] = {
    "meteor": {"symbol": "triangle", "spell_vi": "Thiên Thạch", "spell_en": "Meteor Strike"},
    "wind": {"symbol": "zigzag", "spell_vi": "Bão Gió", "spell_en": "Gale Storm"},
    "barrier": {"symbol": "circle", "spell_vi": "Kết Giới", "spell_en": "Arcane Barrier"},
}


@dataclass(frozen=True)
class RejectionPolicy:
    """Multi-signal out-of-distribution filter for rejecting ambiguous or scribbled strokes."""

    confidence_threshold: float = 0.55
    max_normalized_entropy: float = 0.65
    min_top2_margin: float = 0.20
    min_ink_ratio: float = 0.015
    max_ink_ratio: float = 0.75


@dataclass(frozen=True)
class PredictionResult:
    """Structured inference response compatible with both Unity client and Web Canvas UI."""

    label: str
    symbol: str
    spell_en: str
    spell_vi: str
    confidence: float
    accepted: bool
    rejection_reason: str | None
    probabilities: dict[str, float]
    normalized_entropy: float
    top2_margin: float
    ink_ratio: float
    latency_ms: float
    model_version: str
    confidence_threshold: float
    request_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        # Keep camelCase aliases expected by the original Ve Binh Co Thach Unity client
        payload["requestId"] = self.request_id
        payload["modelVersion"] = self.model_version
        payload["confidenceThreshold"] = self.confidence_threshold
        return payload


def _conv2d_same_relu(x: np.ndarray, weight: np.ndarray, bias: np.ndarray) -> np.ndarray:
    """Exact NHWC Conv2D (padding='same', stride=1, ReLU) using vectorized im2col + BLAS GEMM."""
    kh, kw, c_in, c_out = weight.shape
    h, w, _ = x.shape
    pad_h = kh // 2
    pad_w = kw // 2

    padded = np.pad(x, ((pad_h, pad_h), (pad_w, pad_w), (0, 0)), mode="constant")
    # sliding_window_view over axes (0, 1) yields (H, W, C_in, kh, kw)
    windows = sliding_window_view(padded, (kh, kw), axis=(0, 1))
    cols = np.transpose(windows, (0, 1, 3, 4, 2)).reshape(h * w, kh * kw * c_in)
    w_mat = weight.reshape(kh * kw * c_in, c_out)
    out = (cols @ w_mat + bias).reshape(h, w, c_out)
    return np.maximum(out, 0.0)


def _maxpool2d_2x2(x: np.ndarray) -> np.ndarray:
    """Exact 2x2 stride-2 MaxPooling2D on NHWC feature map."""
    h, w, c = x.shape
    return x.reshape(h // 2, 2, w // 2, 2, c).max(axis=(1, 3))


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    exps = np.exp(shifted)
    return exps / np.sum(exps)


def normalized_shannon_entropy(probs: np.ndarray) -> float:
    """Compute Shannon entropy normalized to [0, 1] (0 = certain, 1 = uniform uncertainty)."""
    clipped = np.clip(probs, 1e-12, 1.0)
    entropy = -float(np.sum(clipped * np.log(clipped)))
    return entropy / math.log(len(probs))


class GestureCNNEngine:
    """Ultra-lightweight pure-NumPy inference engine for quickdraw_gesture_cnn (220,903 params)."""

    def __init__(
        self,
        weights_path: str | Path,
        metadata_path: str | Path | None = None,
        policy: RejectionPolicy | None = None,
    ) -> None:
        self.weights_path = Path(weights_path)
        if not self.weights_path.exists():
            raise FileNotFoundError(f"CNN weights archive not found: {self.weights_path}")

        archive = np.load(self.weights_path)
        self.conv1_w = archive["conv1_w"].astype(np.float32, copy=False)
        self.conv1_b = archive["conv1_b"].astype(np.float32, copy=False)
        self.conv2_w = archive["conv2_w"].astype(np.float32, copy=False)
        self.conv2_b = archive["conv2_b"].astype(np.float32, copy=False)
        self.conv3_w = archive["conv3_w"].astype(np.float32, copy=False)
        self.conv3_b = archive["conv3_b"].astype(np.float32, copy=False)
        self.dense1_w = archive["dense1_w"].astype(np.float32, copy=False)
        self.dense1_b = archive["dense1_b"].astype(np.float32, copy=False)
        self.dense2_w = archive["dense2_w"].astype(np.float32, copy=False)
        self.dense2_b = archive["dense2_b"].astype(np.float32, copy=False)

        self.model_version = "gesture-quickdraw-zigzag-3class-v1"
        self.labels = list(LABELS)
        default_thr = 0.55

        if metadata_path and Path(metadata_path).exists():
            meta = json.loads(Path(metadata_path).read_text(encoding="utf-8"))
            self.model_version = str(meta.get("version", self.model_version))
            self.labels = list(meta.get("labels", self.labels))
            default_thr = float(meta.get("confidenceThreshold", default_thr))

        self.policy = policy or RejectionPolicy(confidence_threshold=default_thr)

    def forward_probabilities(self, tensor_hwc: np.ndarray) -> np.ndarray:
        """Run exact forward pass on (64, 64, 1) float32 tensor and return 3-class probabilities."""
        x = np.asarray(tensor_hwc, dtype=np.float32)
        if x.ndim == 4:
            x = x[0]
        if x.shape != (64, 64, 1):
            raise ValueError(f"Expected input shape (64, 64, 1), got {x.shape}")

        x = _maxpool2d_2x2(_conv2d_same_relu(x, self.conv1_w, self.conv1_b))  # (32, 32, 24)
        x = _maxpool2d_2x2(_conv2d_same_relu(x, self.conv2_w, self.conv2_b))  # (16, 16, 36)
        x = _maxpool2d_2x2(_conv2d_same_relu(x, self.conv3_w, self.conv3_b))  # (8, 8, 48)
        flat = x.reshape(-1)  # (3072,)
        hidden = np.maximum(flat @ self.dense1_w + self.dense1_b, 0.0)  # (64,)
        logits = hidden @ self.dense2_w + self.dense2_b  # (3,)
        return _softmax(logits)

    def predict(
        self,
        tensor_hwc: np.ndarray,
        request_id: str | None = None,
    ) -> PredictionResult:
        """Classify a preprocessed (64, 64, 1) gesture tensor and apply OOD rejection checks."""
        t0 = time.perf_counter()
        probs = self.forward_probabilities(tensor_hwc)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        ink_ratio = float(np.mean(tensor_hwc > 0.12))
        sorted_probs = np.sort(probs)[::-1]
        best_idx = int(np.argmax(probs))
        confidence = float(probs[best_idx])
        margin = float(sorted_probs[0] - sorted_probs[1])
        entropy = normalized_shannon_entropy(probs)
        label = self.labels[best_idx]
        meta = SPELL_META[label]

        rejection_reason: str | None = None
        if ink_ratio < self.policy.min_ink_ratio:
            rejection_reason = f"Stroke too sparse (ink_ratio={ink_ratio:.3f})."
        elif ink_ratio > self.policy.max_ink_ratio:
            rejection_reason = f"Filled/scribbled canvas detected (ink_ratio={ink_ratio:.3f})."
        elif confidence < self.policy.confidence_threshold:
            rejection_reason = (
                f"Low confidence ({confidence:.2f} < {self.policy.confidence_threshold:.2f})."
            )
        elif entropy > self.policy.max_normalized_entropy:
            rejection_reason = (
                f"High prediction entropy ({entropy:.2f} > "
                f"{self.policy.max_normalized_entropy:.2f}); ambiguous shape."
            )
        elif margin < self.policy.min_top2_margin:
            rejection_reason = (
                f"Ambiguous top-2 margin ({margin:.2f} < {self.policy.min_top2_margin:.2f})."
            )

        return PredictionResult(
            label=label,
            symbol=meta["symbol"],
            spell_en=meta["spell_en"],
            spell_vi=meta["spell_vi"],
            confidence=round(confidence, 4),
            accepted=rejection_reason is None,
            rejection_reason=rejection_reason,
            probabilities={
                lbl: round(float(p), 4) for lbl, p in zip(self.labels, probs.tolist())
            },
            normalized_entropy=round(entropy, 4),
            top2_margin=round(margin, 4),
            ink_ratio=round(ink_ratio, 4),
            latency_ms=round(latency_ms, 2),
            model_version=self.model_version,
            confidence_threshold=self.policy.confidence_threshold,
            request_id=request_id,
        )
