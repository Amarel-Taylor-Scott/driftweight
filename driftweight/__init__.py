"""driftweight — recency sample weights for regime drift, null validated."""

from __future__ import annotations

from .core import pearson, weighted_ridge
from .validate import held_out
from .weights import MODES, normalize, recency_weights

__all__ = ["pearson", "weighted_ridge", "held_out", "recency_weights",
           "normalize", "MODES"]
__version__ = "0.1.0"
