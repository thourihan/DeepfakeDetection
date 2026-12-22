"""Stable prediction result objects independent of model loading."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ClassScore:
    index: int
    label: str
    probability: float


@dataclass(frozen=True)
class ModelPrediction:
    model_name: str
    display_name: str
    class_index: int
    label: str
    confidence: float
    scores: tuple[ClassScore, ...]
    heatmap: np.ndarray | None = None
    overlay: np.ndarray | None = None

    def to_dict(self) -> dict:
        """JSON-ready metadata; arrays are available separately on this object."""
        return {
            "model_name": self.model_name,
            "display_name": self.display_name,
            "class_index": self.class_index,
            "label": self.label,
            "confidence": self.confidence,
            "scores": [
                {"index": s.index, "label": s.label, "probability": s.probability}
                for s in self.scores
            ],
        }


@dataclass(frozen=True)
class InferenceResult:
    predictions: tuple[ModelPrediction, ...]
    source: str | None = None

    def to_dict(self) -> dict:
        return {
            "source": self.source,
            "predictions": [p.to_dict() for p in self.predictions],
        }
