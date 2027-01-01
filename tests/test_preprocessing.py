"""Unit tests for the PNG preprocessing contract."""

from __future__ import annotations

import io
import unittest

from PIL import Image, ImageDraw

from gesture_spell_api.preprocessing import IMAGE_SIZE, preprocess_png


def _png_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


class TestPreprocessing(unittest.TestCase):
    def test_valid_stroke_returns_normalized_64x64x1_tensor(self) -> None:
        img = Image.new("RGBA", (240, 180), (255, 255, 255, 255))
        draw = ImageDraw.Draw(img)
        draw.line([(40, 140), (120, 40), (200, 140), (40, 140)], fill=(0, 0, 0, 255), width=8)
        tensor = preprocess_png(_png_bytes(img))
        self.assertEqual(tensor.shape, (IMAGE_SIZE, IMAGE_SIZE, 1))
        self.assertGreaterEqual(float(tensor.min()), 0.0)
        self.assertLessEqual(float(tensor.max()), 1.0)
        self.assertGreater(float(tensor.max()), 0.5)

    def test_blank_white_canvas_raises_value_error(self) -> None:
        img = Image.new("RGBA", (128, 128), (255, 255, 255, 255))
        with self.assertRaises(ValueError):
            preprocess_png(_png_bytes(img))

    def test_rejects_jpeg_and_corrupt_bytes(self) -> None:
        buf = io.BytesIO()
        Image.new("RGB", (64, 64), (255, 255, 255)).save(buf, format="JPEG")
        with self.assertRaises(ValueError):
            preprocess_png(buf.getvalue())

        with self.assertRaises(ValueError):
            preprocess_png(b"not-a-png")


if __name__ == "__main__":
    unittest.main()
