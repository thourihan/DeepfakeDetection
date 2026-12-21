"""Public API for single-image and multi-model deepfake inference."""

from .service import ClassScore, InferenceResult, InferenceService, ModelPrediction

__all__ = ["ClassScore", "InferenceResult", "InferenceService", "ModelPrediction"]
