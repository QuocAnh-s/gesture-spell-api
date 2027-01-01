"""Shared PNG preprocessing contract matching Ve Binh Co Thach CNN training."""

from __future__ import annotations

from io import BytesIO

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

IMAGE_SIZE = 64
MAX_PIXELS = 4_194_304


def preprocess_png(content: bytes) -> np.ndarray:
    """Convert raw PNG bytes (dark strokes on white/transparent background) to (64, 64, 1) float32.

    Steps:
      1. Validate PNG format and <= 4 MP image size.
      2. Alpha-composite over solid white and invert to grayscale ink intensity.
      3. Crop tightly around foreground ink (value > 32), pad into a square (+15% margin).
      4. Resize to 64x64 with LANCZOS and normalize to [0.0, 1.0].
    """
    try:
        with Image.open(BytesIO(content)) as source:
            if source.format != "PNG" or source.width * source.height > MAX_PIXELS:
                raise ValueError("Use PNG up to 4 megapixels.")
            image = source.convert("RGBA")
            white = Image.new("RGBA", image.size, "white")
            white.alpha_composite(image)
            ink = ImageOps.invert(white.convert("L"))
            bbox = ink.point(lambda v: 255 if v > 32 else 0).getbbox()
            if bbox is None:
                raise ValueError("The drawing is empty.")
            cropped = ink.crop(bbox)
            side = max(cropped.size)
            padding = max(4, round(side * 0.15))
            square = Image.new("L", (side + padding * 2, side + padding * 2), 0)
            square.paste(
                cropped,
                ((square.width - cropped.width) // 2, (square.height - cropped.height) // 2),
            )
            result = square.resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.LANCZOS)
            return np.asarray(result, dtype=np.float32)[..., None] / 255.0
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise ValueError("Cannot decode this PNG.") from exc
