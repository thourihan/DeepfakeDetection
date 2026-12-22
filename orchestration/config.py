"""Shared configuration resolution for training, evaluation, and image inference."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import yaml

from .config_schema import (
    DataConfig,
    DefaultsConfig,
    InferenceConfig,
    ModelConfig,
    OrchestratorConfig,
    TrainingConfig,
)
from .model_factory import ModelBuildConfig, fingerprint
from .transforms import TransformSplitConfig


@dataclass
class ResolvedModelConfig:
    name: str
    model: ModelBuildConfig
    training: TrainingConfig
    inference: InferenceConfig
    transforms: TransformSplitConfig
    output_dir: Path
    num_classes: int
    class_labels: dict[str, str] | None = None

    @property
    def model_fingerprint(self) -> dict[str, Any]:
        return fingerprint(self.model, self.num_classes)

    def to_engine_config(self) -> ResolvedModelConfig:
        return self


# ---------------------------------------------------------------------------
# Config loading
# ---------------------------------------------------------------------------


def load_config(path: Path) -> OrchestratorConfig:
    with path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    if isinstance(raw, dict) and raw.get("mode") == "predict":
        from deepfake_detection.settings import PredictSettings

        return PredictSettings.model_validate(raw).legacy_input()
    return OrchestratorConfig(**raw)


# ---------------------------------------------------------------------------
# Config merging: defaults → per-model overrides
# ---------------------------------------------------------------------------


def merge_model_config(
    name: str,
    *,
    cfg: ModelConfig,
    defaults: DefaultsConfig | None,
    data_cfg: DataConfig,
) -> ResolvedModelConfig:
    def _clean(config_obj: Any) -> dict[str, Any]:
        if hasattr(config_obj, "model_dump"):
            return config_obj.model_dump(exclude_unset=True)
        return {k: v for k, v in asdict(config_obj).items() if v is not None}

    # Model build config: defaults then per-model overrides
    model_defaults = _clean(defaults.model) if defaults and defaults.model else {}
    merged_model = ModelBuildConfig(
        **{"kind": "timm", **model_defaults, **_clean(cfg.model)}
    )

    # Training config
    training_defaults = (
        defaults.training.model_dump(exclude_unset=True)
        if defaults and defaults.training
        else {}
    )
    training_cfg = TrainingConfig(
        **{
            **training_defaults,
            **(cfg.training.model_dump(exclude_unset=True) if cfg.training else {}),
        }
    )

    # Inference config
    inference_defaults = (
        defaults.inference.model_dump(exclude_unset=True)
        if defaults and defaults.inference
        else {}
    )
    inference_cfg = InferenceConfig(
        **{
            **inference_defaults,
            **(cfg.inference.model_dump(exclude_unset=True) if cfg.inference else {}),
        }
    )

    # Transform config: typed deep merge (per-split, per-flag)
    base_transforms = (
        defaults.transforms
        if defaults and defaults.transforms
        else TransformSplitConfig()
    )
    transforms = (
        base_transforms.merge_over(cfg.transforms)
        if cfg.transforms
        else base_transforms
    )

    output_dir = Path(cfg.output_dir or f"runs/{name}")
    return ResolvedModelConfig(
        name=name,
        model=merged_model,
        training=training_cfg,
        inference=inference_cfg,
        transforms=transforms,
        output_dir=output_dir,
        num_classes=cfg.num_classes or data_cfg.num_classes,
        class_labels=cfg.class_labels
        if cfg.class_labels is not None
        else data_cfg.class_labels,
    )


def select_models(names: Sequence[str], available: Sequence[str]) -> tuple[str, ...]:
    if isinstance(names, str) or not names:
        raise ValueError("models must be a nonempty sequence of model names")
    names = tuple(names)
    if any(not isinstance(name, str) or not name for name in names):
        raise ValueError("models must contain nonempty string names")
    if len(set(names)) != len(names):
        raise ValueError("models contains duplicate names")
    missing = set(names) - set(available)
    if missing:
        raise ValueError(f"Unknown or unloaded models: {', '.join(sorted(missing))}")
    return names
