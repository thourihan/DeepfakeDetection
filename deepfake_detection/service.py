"""Reusable image inference with cached models and optional Grad-CAM.

This module has no UI dependency. Prediction writes no output files; optional
initialization downloads are explicitly enabled by download_missing=True.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Sequence
from pathlib import Path
from threading import RLock

from PIL import Image

from orchestration.runtime import resolve_device
from orchestration.weights import prepare_weights

from .detector import load_detector
from .images import open_rgb
from .results import ClassScore as ClassScore
from .results import InferenceResult as InferenceResult
from .results import ModelPrediction as ModelPrediction
from .settings import PredictSettings, load_config, select_models

ImageInput = Image.Image | str | Path


class InferenceService:
    """Load one or many detectors once, then reuse them across image requests.

    Use from_config() for YAML/JSON files or pass validated prediction settings.
    Relative weight paths follow the existing convention: relative to cwd.
    Requests on one instance are serialized so Grad-CAM hooks cannot overlap.
    """

    def __init__(
        self,
        config: PredictSettings,
        *,
        models: Sequence[str] | None = None,
        device: str | None = None,
        download_missing: bool = False,
    ):
        resolved = config.selected(models)
        self.device = resolve_device(device or config.device)
        self._lock = RLock()
        paths = prepare_weights(resolved, download_missing=download_missing)
        self._models = {
            name: load_detector(settings, weights=path, device=self.device)
            for (name, settings), (path, _) in zip(resolved.items(), paths, strict=True)
        }

    @classmethod
    def from_config(
        cls,
        path: str | Path = "config/predict.yaml",
        *,
        models: Sequence[str] | None = None,
        device: str | None = None,
        download_missing: bool = False,
    ) -> InferenceService:
        return cls(
            load_config(Path(path)),
            models=models,
            device=device,
            download_missing=download_missing,
        )

    @property
    def model_names(self) -> tuple[str, ...]:
        return tuple(self._models)

    def predict(
        self,
        image: ImageInput,
        *,
        models: Sequence[str] | None = None,
        gradcam: bool = True,
    ) -> InferenceResult:
        """Predict an image with all loaded models or an ordered subset.

        Scores/confidence are softmax probabilities in [0, 1]. Heatmaps are HxW
        float arrays; overlays are HxWx3 uint8 arrays at each model's input size.
        Overlays show the preprocessed crop, not the original uncropped image.
        """
        names = (
            self.model_names
            if models is None
            else select_models(models, self.model_names)
        )
        source = str(image) if isinstance(image, (str, Path)) else None
        rgb = open_rgb(image)
        with self._lock:
            results = tuple(self._models[name].predict(rgb, gradcam) for name in names)
        return InferenceResult(results, source)

    def predict_many(
        self,
        images: Iterable[ImageInput],
        *,
        models: Sequence[str] | None = None,
        gradcam: bool = True,
    ) -> Iterator[InferenceResult]:
        """Stream results in input order, reusing loaded models for every image."""
        if isinstance(images, (str, Path, Image.Image)):
            raise TypeError("images must be an iterable of images or paths")
        for image in images:
            yield self.predict(image, models=models, gradcam=gradcam)
