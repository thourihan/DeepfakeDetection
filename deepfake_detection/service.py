"""Reusable image inference with cached models and optional Grad-CAM.

This module has no UI dependency. Prediction writes no output files; optional
initialization downloads are explicitly enabled by download_missing=True.
"""

from __future__ import annotations

import warnings
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from threading import RLock

import numpy as np
import torch
from PIL import Image, ImageOps
from torch import nn
from torchvision import transforms

from orchestration.config import load_config, merge_model_config, select_models
from orchestration.config_schema import OrchestratorConfig
from orchestration.model_factory import build_model, resolve_image_size
from orchestration.runtime import load_inference_weights, require_weights_path
from orchestration.transforms import build_transforms
from orchestration.weights import (
    artifact_for_model,
    download_artifact,
    validate_release_labels,
)

ImageInput = Image.Image | str | Path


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


@dataclass
class _LoadedModel:
    name: str
    display_name: str
    model: nn.Module
    transform: transforms.Compose
    normalize: bool
    labels: dict[int, str]


def _class_labels(metadata, configured, num_classes: int) -> dict[int, str]:
    checkpoint_labels = None
    if metadata is not None:
        if (
            not isinstance(metadata, Mapping)
            or not metadata
            or any(
                not isinstance(k, str) or not isinstance(v, int) or isinstance(v, bool)
                for k, v in metadata.items()
            )
        ):
            raise ValueError(
                "Checkpoint class_to_idx must map class names to integer indices"
            )
        checkpoint_labels = {index: label for label, index in metadata.items()}
        if len(checkpoint_labels) != len(metadata):
            raise ValueError("Checkpoint class_to_idx contains duplicate indices")
    labels = (
        {int(k): str(v) for k, v in configured.items()}
        if configured is not None
        else checkpoint_labels
    )
    if configured is not None and len(labels) != len(configured):
        raise ValueError("data.class_labels contains duplicate output indices")
    if labels is None:
        raise ValueError(
            "Checkpoint has no class_to_idx metadata; set data.class_labels explicitly"
        )
    if (
        set(labels) != set(range(num_classes))
        or len(set(labels.values())) != num_classes
        or any(not label for label in labels.values())
    ):
        raise ValueError("Class labels must uniquely cover every model output index")
    if checkpoint_labels is not None and labels != checkpoint_labels:
        raise ValueError("data.class_labels conflicts with checkpoint class_to_idx")
    return labels


def _cam_target(model: nn.Module) -> nn.Module:
    head = getattr(model, "_conv_head", None)
    if isinstance(head, nn.Module):
        return head
    layers = [m for m in model.modules() if isinstance(m, nn.Conv2d)]
    if not layers:
        raise ValueError(
            "Grad-CAM requires a convolutional target layer; use gradcam=False for this model"
        )
    return layers[-1]


def _rgb(tensor: torch.Tensor, normalize: bool) -> np.ndarray:
    rgb = tensor.detach().cpu().clone()
    if normalize:
        rgb = rgb * torch.tensor([0.229, 0.224, 0.225])[:, None, None]
        rgb += torch.tensor([0.485, 0.456, 0.406])[:, None, None]
    return rgb.clamp(0, 1).permute(1, 2, 0).numpy().astype(np.float32)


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
        self._models: dict[str, _LoadedModel] = {}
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
        if download_missing:
            plan = []
            for settings in resolved.values():
                if not settings.inference.weights:
                    require_weights_path(None)
                path = Path(settings.inference.weights).expanduser()
                if not path.is_file():
                    validate_release_labels(config.data.class_labels)
                    artifact = artifact_for_model(
                        settings.model,
                        settings.num_classes,
                        resolve_image_size(
                            settings.model,
                            settings.training,
                            settings.inference,
                            config.data,
                        ),
                    )
                    plan.append((path, artifact))
            for path, artifact in plan:
                download_artifact(path, artifact)
        paths = {
            name: require_weights_path(
                Path(r.inference.weights) if r.inference.weights else None
            )
            for name, r in resolved.items()
        }
        for name, settings in resolved.items():
            if not settings.transforms.eval.to_tensor:
                raise ValueError(f"{name}: inference transforms require to_tensor=true")
            size = resolve_image_size(
                settings.model, settings.training, settings.inference, config.data
            )
            # Explicit trained weights make ImageNet initialization unnecessary.
            kwargs = dict(settings.model.kwargs or {})
            if "pretrained" in kwargs:
                kwargs["pretrained"] = False
            model_config = replace(settings.model, pretrained=False, kwargs=kwargs)
            model = build_model(model_config, settings.num_classes, image_size=size)
            metadata = load_inference_weights(model, paths[name])
            labels = _class_labels(
                metadata, config.data.class_labels, settings.num_classes
            )
            model.to(self.device).eval()
            entry = config.models[name]
            self._models[name] = _LoadedModel(
                name,
                entry.display_name or entry.label or name,
                model,
                build_transforms(size, settings.transforms.eval, train=False),
                settings.transforms.eval.normalize,
                labels,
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
        if isinstance(image, (str, Path)):
            with Image.open(image) as opened:
                rgb = ImageOps.exif_transpose(opened).convert("RGB")
        elif isinstance(image, Image.Image):
            rgb = ImageOps.exif_transpose(image).convert("RGB")
        else:
            raise TypeError("image must be a PIL image or a filesystem path")
        with self._lock:
            results = tuple(
                self._predict_model(self._models[name], rgb, gradcam) for name in names
            )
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

    def _predict_model(
        self, bundle: _LoadedModel, image: Image.Image, gradcam: bool
    ) -> ModelPrediction:
        tensor = bundle.transform(image)
        if (
            not isinstance(tensor, torch.Tensor)
            or tensor.ndim != 3
            or tensor.shape[0] != 3
        ):
            raise ValueError(
                f"{bundle.name}: preprocessing must produce a CHW RGB tensor"
            )
        batch = tensor.unsqueeze(0).to(self.device)
        with torch.inference_mode():
            logits = bundle.model(batch)
            if (
                logits.shape != (1, len(bundle.labels))
                or not torch.isfinite(logits).all()
            ):
                raise ValueError(
                    f"{bundle.name}: model must return finite logits for every configured class"
                )
            probs = logits.softmax(dim=1)[0].cpu().tolist()
        index = int(np.argmax(probs))
        heatmap = overlay = None
        if gradcam:
            # Lazy import keeps score-only inference free of CAM/plot dependencies.
            from pytorch_grad_cam import GradCAM
            from pytorch_grad_cam.utils.image import show_cam_on_image
            from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

            with torch.inference_mode(False), torch.enable_grad():
                cam_batch = batch.clone().requires_grad_(True)
                bundle.model.zero_grad(set_to_none=True)
                try:
                    with GradCAM(
                        model=bundle.model, target_layers=[_cam_target(bundle.model)]
                    ) as cam:
                        heatmap = cam(
                            cam_batch, targets=[ClassifierOutputTarget(index)]
                        )[0].copy()
                    overlay = show_cam_on_image(
                        _rgb(tensor, bundle.normalize), heatmap, use_rgb=True
                    )
                finally:
                    bundle.model.zero_grad(set_to_none=True)
        return ModelPrediction(
            bundle.name,
            bundle.display_name,
            index,
            bundle.labels[index],
            float(probs[index]),
            tuple(
                ClassScore(i, bundle.labels[i], float(p)) for i, p in enumerate(probs)
            ),
            heatmap,
            overlay,
        )
