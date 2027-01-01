"""Real CNN inference tests verifying all 3 spell symbols and OOD stroke rejection."""

from __future__ import annotations

import io
import unittest
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from gesture_spell_api.engine import (
    GestureCNNEngine,
    RejectionPolicy,
    normalized_shannon_entropy,
)
from gesture_spell_api.preprocessing import preprocess_png

REPO_ROOT = Path(__file__).resolve().parents[1]
WEIGHTS_PATH = REPO_ROOT / "models" / "gesture_cnn_weights.npz"
META_PATH = REPO_ROOT / "models" / "metadata.json"


def _draw_shape_png(shape: str) -> bytes:
    img = Image.new("RGBA", (300, 300), (255, 255, 255, 255))
    draw = ImageDraw.Draw(img)
    if shape == "triangle":
        pts = [(150, 40), (260, 240), (40, 240), (150, 40)]
        draw.line(pts, fill=(0, 0, 0, 255), width=10, joint="curve")
    elif shape == "zigzag":
        pts = [(40, 90), (115, 210), (185, 90), (260, 210)]
        draw.line(pts, fill=(0, 0, 0, 255), width=10, joint="curve")
    elif shape == "circle":
        draw.ellipse((55, 55, 245, 245), outline=(0, 0, 0, 255), width=10)
    elif shape == "filled_scribble":
        draw.rectangle((10, 10, 290, 290), fill=(0, 0, 0, 255))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


class TestGestureCNNEngine(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.engine = GestureCNNEngine(WEIGHTS_PATH, META_PATH)

    def test_classifies_triangle_as_meteor(self) -> None:
        tensor = preprocess_png(_draw_shape_png("triangle"))
        res = self.engine.predict(tensor)
        self.assertEqual(res.label, "meteor")
        self.assertEqual(res.symbol, "triangle")
        self.assertTrue(res.accepted)
        self.assertGreater(res.confidence, 0.85)

    def test_classifies_zigzag_as_wind(self) -> None:
        tensor = preprocess_png(_draw_shape_png("zigzag"))
        res = self.engine.predict(tensor)
        self.assertEqual(res.label, "wind")
        self.assertEqual(res.symbol, "zigzag")
        self.assertTrue(res.accepted)
        self.assertGreater(res.confidence, 0.85)

    def test_classifies_circle_as_barrier(self) -> None:
        tensor = preprocess_png(_draw_shape_png("circle"))
        res = self.engine.predict(tensor)
        self.assertEqual(res.label, "barrier")
        self.assertEqual(res.symbol, "circle")
        self.assertTrue(res.accepted)
        self.assertGreater(res.confidence, 0.85)

    def test_rejects_filled_scribble_as_ood(self) -> None:
        tensor = preprocess_png(_draw_shape_png("filled_scribble"))
        res = self.engine.predict(tensor)
        self.assertFalse(res.accepted)
        self.assertIsNotNone(res.rejection_reason)

    def test_strict_entropy_policy_rejects_ambiguous_probs(self) -> None:
        ent_uniform = normalized_shannon_entropy(np.array([1 / 3, 1 / 3, 1 / 3]))
        ent_sharp = normalized_shannon_entropy(np.array([0.99, 0.005, 0.005]))
        self.assertAlmostEqual(ent_uniform, 1.0, places=4)
        self.assertLess(ent_sharp, 0.1)

        strict_engine = GestureCNNEngine(
            WEIGHTS_PATH, META_PATH, policy=RejectionPolicy(confidence_threshold=1.01)
        )
        res = strict_engine.predict(preprocess_png(_draw_shape_png("triangle")))
        self.assertFalse(res.accepted)
        self.assertIn("Low confidence", res.rejection_reason or "")


if __name__ == "__main__":
    unittest.main()
