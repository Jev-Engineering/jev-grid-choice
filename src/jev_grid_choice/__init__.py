"""Jev Grid Choice -- Set-of-Mark Grid Choice Heatmap visual search powered by TypeSafe Jev."""

from .client import DEFAULT_MODEL, JevClient, LedgerStats
from .finder import GridChoiceFinder, GridSearchResult
from .vision import BoxRect, Detection, box_iou, evaluate_scene_predictions

__version__ = "0.1.0"

__all__ = [
    "DEFAULT_MODEL",
    "BoxRect",
    "Detection",
    "GridChoiceFinder",
    "GridSearchResult",
    "JevClient",
    "LedgerStats",
    "box_iou",
    "evaluate_scene_predictions",
]
