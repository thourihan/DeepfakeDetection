"""Loaded detector shared by image prediction and dataset evaluation."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torchvision import transforms

from .catalog import build_model
from .results import ClassScore, ModelPrediction
from .runtime import load_inference_weights, resolve_class_labels
from .transforms import build_transforms


@dataclass
class LoadedDetector:
    name: str
    display_name: str
    model: nn.Module
    transform: transforms.Compose
    normalize: bool
    labels: dict[int, str]
    device: torch.device
    cutoff: float = 0.5

    def probabilities(self, batch: torch.Tensor) -> torch.Tensor:
        """The single finite-logit/softmax path used by images and evaluation."""
        with torch.inference_mode():
            logits = self.model(batch.to(self.device))
            if (
                logits.shape != (batch.shape[0], len(self.labels))
                or not torch.isfinite(logits).all()
            ):
                raise ValueError(
                    f"{self.name}: model must return finite logits for every configured class"
                )
            if self.cutoff != 0.5:
                # Shift the fake logit so the cutoff lands on 0.5: argmax, confidence
                # and Grad-CAM's target then agree without special cases.
                fake = next(i for i, label in self.labels.items() if label.lower() == "fake")
                logits = logits.clone()
                logits[:, fake] -= math.log(self.cutoff / (1 - self.cutoff))
            return logits.softmax(dim=1)

    def predict(self, image: Image.Image, gradcam: bool) -> ModelPrediction:
        tensor = self.transform(image)
        if (
            not isinstance(tensor, torch.Tensor)
            or tensor.ndim != 3
            or tensor.shape[0] != 3
        ):
            raise ValueError(
                f"{self.name}: preprocessing must produce a CHW RGB tensor"
            )
        batch = tensor.unsqueeze(0).to(self.device)
        probs = self.probabilities(batch)[0].cpu().tolist()
        index = int(np.argmax(probs))
        heatmap = overlay = None
        if gradcam:
            # Lazy import keeps score-only inference free of CAM/plot dependencies.
            from pytorch_grad_cam import GradCAM
            from pytorch_grad_cam.utils.image import show_cam_on_image
            from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

            with torch.inference_mode(False), torch.enable_grad():
                cam_batch = batch.clone().requires_grad_(True)
                self.model.zero_grad(set_to_none=True)
                try:
                    with GradCAM(
                        model=self.model, target_layers=[_cam_target(self.model)]
                    ) as cam:
                        heatmap = cam(
                            cam_batch, targets=[ClassifierOutputTarget(index)]
                        )[0].copy()
                    overlay = show_cam_on_image(
                        _rgb(tensor, self.normalize), heatmap, use_rgb=True
                    )
                finally:
                    self.model.zero_grad(set_to_none=True)
        return ModelPrediction(
            self.name,
            self.display_name,
            index,
            self.labels[index],
            float(probs[index]),
            tuple(ClassScore(i, self.labels[i], float(p)) for i, p in enumerate(probs)),
            heatmap,
            overlay,
        )


def _cam_target(model: nn.Module) -> nn.Module:
    from .catalog import architecture

    spec = architecture(getattr(model, "_deepfake_architecture", ""))
    if spec.cam_target is None:
        raise ValueError(
            f"{spec.id} has no registered Grad-CAM target; use gradcam=False"
        )
    return model.get_submodule(spec.cam_target)


def _rgb(tensor: torch.Tensor, normalize: bool) -> np.ndarray:
    rgb = tensor.detach().cpu().clone()
    if normalize:
        rgb = rgb * torch.tensor([0.229, 0.224, 0.225])[:, None, None]
        rgb += torch.tensor([0.485, 0.456, 0.406])[:, None, None]
    return rgb.clamp(0, 1).permute(1, 2, 0).numpy().astype(np.float32)


def load_detector(
    settings,
    *,
    weights: Path,
    device: torch.device,
) -> LoadedDetector:
    """Build once from resolved settings; loading has no download side effects."""
    if not settings.preprocessing.to_tensor:
        raise ValueError(
            f"{settings.name}: inference transforms require to_tensor=true"
        )
    model = build_model(settings, pretrained=False)
    metadata = load_inference_weights(
        model,
        weights,
        expected={
            "architecture": settings.architecture,
            "num_classes": settings.num_classes,
            "image_size": settings.image_size,
            "preprocessing": settings.preprocessing.model_dump(),
        },
    )
    class_labels = resolve_class_labels(metadata, settings.labels, settings.num_classes)
    return LoadedDetector(
        settings.name,
        settings.display_name or settings.name,
        model.to(device).eval(),
        build_transforms(settings.image_size, settings.preprocessing, train=False),
        settings.preprocessing.normalize,
        class_labels,
        device,
        settings.cutoff,
    )
