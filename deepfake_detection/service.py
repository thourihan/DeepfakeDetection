"""Reusable image inference with cached models and optional Grad-CAM.

This module has no UI dependency. Prediction writes no output files; optional
initialization downloads are explicitly enabled by download_missing=True.
"""

from __future__ import annotations

import warnings
from collections.abc import Iterable, Iterator, Sequence
from pathlib import Path
from threading import RLock

import torch
from PIL import Image

from orchestration.config import load_config, merge_model_config, select_models
from orchestration.config_schema import OrchestratorConfig
from orchestration.model_factory import resolve_image_size
from orchestration.runtime import require_weights_path
from orchestration.weights import prepare_weights

from .detector import LoadedDetector, load_detector
from .images import open_rgb
from .results import ClassScore as ClassScore
from .results import InferenceResult as InferenceResult
from .results import ModelPrediction as ModelPrediction

ImageInput = Image.Image | str | Path


class InferenceService:
    """Load one or many detectors once, then reuse them across image requests.

    Use from_config() for YAML/JSON files or pass a validated OrchestratorConfig.
    Relative weight paths follow the existing convention: relative to cwd.
    Requests on one instance are serialized so Grad-CAM hooks cannot overlap.
    """

    def __init__(
        self,
        config: OrchestratorConfig,
        *,
        models: Sequence[str] | None = None,
        device: str | None = None,
        download_missing: bool = False,
    ):
        from .settings import PredictSettings

        if isinstance(config, PredictSettings):
            config = config.legacy_input()
        names = select_models(
            config.selection if models is None else models, tuple(config.models)
        )
        requested = torch.device(
            device or config.device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        if requested.type == "cuda" and not torch.cuda.is_available():
            warnings.warn("CUDA unavailable; using CPU for inference", stacklevel=2)
            requested = torch.device("cpu")
        self.device = requested
        self._lock = RLock()
        self._models: dict[str, LoadedDetector] = {}
        # Preflight every path before constructing any models.
        resolved = {
            name: merge_model_config(
                name,
                cfg=config.models[name],
                defaults=config.defaults,
                data_cfg=config.data,
            )
            for name in names
        }
        prepare_weights(config, resolved, download_missing=download_missing)
        paths = {
            name: require_weights_path(
                Path(r.inference.weights) if r.inference.weights else None
            )
            for name, r in resolved.items()
        }
        for name, settings in resolved.items():
            entry = config.models[name]
            self._models[name] = load_detector(
                settings,
                image_size=resolve_image_size(
                    settings.model, settings.training, settings.inference, config.data
                ),
                weights=paths[name],
                labels=entry.class_labels or config.data.class_labels,
                device=self.device,
                display_name=entry.display_name or entry.label or name,
            )

    @classmethod
    def from_config(
        cls,
        path: str | Path = "config/inference.yaml",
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
