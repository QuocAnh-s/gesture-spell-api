"""Export gesture_cnn_weights.npz into a browser-ready binary bundle for GitHub Pages."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

TENSOR_ORDER = [
    "conv1_w",
    "conv1_b",
    "conv2_w",
    "conv2_b",
    "conv3_w",
    "conv3_b",
    "dense1_w",
    "dense1_b",
    "dense2_w",
    "dense2_b",
]


def export_web_bundle(npz_path: Path, out_dir: Path) -> None:
    archive = np.load(npz_path)
    out_dir.mkdir(parents=True, exist_ok=True)

    chunks: list[bytes] = []
    tensors_meta: list[dict[str, object]] = []
    float_offset = 0

    for name in TENSOR_ORDER:
        arr = np.ascontiguousarray(archive[name], dtype="<f4")
        raw = arr.tobytes()
        chunks.append(raw)
        tensors_meta.append(
            {
                "name": name,
                "shape": list(arr.shape),
                "offset": float_offset,
                "length": int(arr.size),
            }
        )
        float_offset += int(arr.size)

    blob = b"".join(chunks)
    bin_path = out_dir / "weights.bin"
    bin_path.write_bytes(blob)

    manifest = {
        "version": "gesture-quickdraw-zigzag-3class-v1",
        "runtime": "browser-float32-js",
        "labels": ["meteor", "wind", "barrier"],
        "inputShape": [64, 64, 1],
        "totalParams": float_offset,
        "weightsBytes": len(blob),
        "weightsSha256": hashlib.sha256(blob).hexdigest(),
        "policy": {
            "confidenceThreshold": 0.55,
            "maxNormalizedEntropy": 0.65,
            "minTop2Margin": 0.20,
            "minInkRatio": 0.015,
            "maxInkRatio": 0.75,
        },
        "tensors": tensors_meta,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Exported {float_offset:,} params -> {bin_path} ({len(blob) / 1024:.1f} KB)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export NPZ weights to browser Float32 bundle.")
    parser.add_argument("--npz", default="models/gesture_cnn_weights.npz")
    parser.add_argument("--out-dir", default="docs/model")
    args = parser.parse_args()
    export_web_bundle(Path(args.npz), Path(args.out_dir))


if __name__ == "__main__":
    main()
