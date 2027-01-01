"""Zero-TensorFlow gesture spell recognition engine and REST API."""

from gesture_spell_api.engine import (
    LABELS,
    SPELL_META,
    GestureCNNEngine,
    PredictionResult,
    RejectionPolicy,
)
from gesture_spell_api.preprocessing import IMAGE_SIZE, preprocess_png

__all__ = [
    "GestureCNNEngine",
    "IMAGE_SIZE",
    "LABELS",
    "PredictionResult",
    "RejectionPolicy",
    "SPELL_META",
    "preprocess_png",
]

__version__ = "1.0.0"
