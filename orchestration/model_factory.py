"""Model factory used by training and inference.

This module builds models from simple declarative configs so adding a new
backbone is usually a YAML-only change. Both training and inference call the
same functions to avoid drift.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from torch import nn

ModelKind = Literal["timm", "import", "catalog"]


@dataclass(frozen=True)
class ModelBuildConfig:
    """Configuration describing how to construct a model."""

    # None means omitted, allowing defaults.model.kind to survive merging.
    kind: ModelKind | None = None
    id: str | None = None
    builder: str | None = None
    pretrained: bool | None = None
    img_size: int | None = None
    kwargs: dict[str, Any] | None = None


def build_model(
    model_cfg: ModelBuildConfig, num_classes: int, *, image_size: int | None = None
) -> nn.Module:
    """Instantiate a model using a shared codepath for train/inference."""

    from deepfake_detection.catalog import build, identity_for_model

    model = build(model_cfg, num_classes, image_size)
    model._deepfake_architecture = identity_for_model(model_cfg)
    return model


def infer_default_image_size(model_cfg: ModelBuildConfig) -> int:
    """Best-effort guess for the model's expected input resolution."""

    if model_cfg.img_size:
        return int(model_cfg.img_size)

    if (model_cfg.kind or "timm") == "timm" and model_cfg.id:
        try:
            import timm

            default_cfg = timm.get_pretrained_cfg(model_cfg.id)
            input_size = default_cfg.input_size
            if input_size and len(input_size) >= 2:
                return int(input_size[-1])
        except Exception:
            pass
    return 224


def resolve_image_size(
    model_cfg: ModelBuildConfig,
    training: Any,
    inference: Any,
    data: Any,
    *,
    train: bool = False,
) -> int:
    """Shared precedence: phase override, training, model, data, model default."""
    return int(
        (None if train else inference.img_size)
        or training.img_size
        or model_cfg.img_size
        or (model_cfg.kwargs or {}).get("img_size")
        or data.img_size
        or infer_default_image_size(model_cfg)
    )


def fingerprint(model_cfg: ModelBuildConfig, num_classes: int) -> dict[str, Any]:
    """Stable identifier for a model topology."""

    fp = {
        "kind": model_cfg.kind or "timm",
        "num_classes": int(num_classes),
        "pretrained": bool(model_cfg.pretrained),
        "img_size": model_cfg.img_size,
    }
    if model_cfg.id:
        fp["id"] = model_cfg.id
    if model_cfg.builder:
        fp["builder"] = model_cfg.builder
    if model_cfg.kwargs:
        fp["kwargs"] = model_cfg.kwargs
    return fp


__all__ = ["ModelBuildConfig", "build_model", "infer_default_image_size", "fingerprint"]
