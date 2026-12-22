"""Public API for single-image and multi-model deepfake inference."""

__all__ = ["ClassScore", "InferenceResult", "InferenceService", "ModelPrediction"]


def __getattr__(name):
    if name in __all__:
        from . import service

        return getattr(service, name)
    raise AttributeError(name)
