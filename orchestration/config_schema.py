from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .model_factory import ModelBuildConfig
from .transforms import TransformSplitConfig


class DataConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    root: str = Field(..., description="Root directory for the dataset.")
    train_split: str = "train"
    val_split: str = "val"
    test_split: str = "test"
    num_classes: int = Field(2, ge=2)
    img_size: int = Field(224, gt=0)
    class_labels: dict[str, str] | None = None


class TrainingConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    epochs: int = Field(10, gt=0)
    batch_size: int = Field(64, gt=0)
    num_workers: int = Field(4, ge=0)
    lr: float = Field(1e-3, ge=0)
    weight_decay: float = Field(1e-4, ge=0)
    img_size: int | None = Field(None, gt=0)
    resume: str | None = None
    accum_steps: int | None = Field(None, gt=0)
    early_stop_patience: int | None = Field(None, gt=0)

    @field_validator("resume", mode="before")
    @classmethod
    def explicit_resume(cls, value):
        if value is not None and (
            not isinstance(value, str)
            or not value.strip()
            or value.lower() in {"auto", "true", "false", "yes", "no", "1", "0"}
        ):
            raise ValueError(
                "resume must be an explicit checkpoint path or null; auto/boolean resume is retired"
            )
        return value

    # Head-only warmup: freeze all params except the classifier head, train for
    # this many epochs at lr, then unfreeze and continue.  Set to 0 to skip.
    warmup_epochs: int = Field(0, ge=0)


class InferenceConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    weights: str | None = None
    split: str | None = None
    batch_size: int | None = Field(None, gt=0)
    num_workers: int | None = Field(None, ge=0)
    img_size: int | None = Field(None, gt=0)


class DefaultsConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model: ModelBuildConfig | None = None
    training: TrainingConfig | None = None
    inference: InferenceConfig | None = None
    transforms: TransformSplitConfig | None = None

    @field_validator("transforms", mode="before")
    @classmethod
    def _coerce_transforms(cls, v: Any) -> Any:
        if isinstance(v, dict):
            return TransformSplitConfig.from_dict(v)
        return v


class ModelConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model: ModelBuildConfig
    output_dir: str | None = None
    transforms: TransformSplitConfig | None = None
    training: TrainingConfig | None = None
    inference: InferenceConfig | None = None
    class_labels: dict[str, str] | None = None
    num_classes: int | None = Field(None, ge=2)
    display_name: str | None = None
    label: str | None = None

    @field_validator("transforms", mode="before")
    @classmethod
    def _coerce_transforms(cls, v: Any) -> Any:
        if isinstance(v, dict):
            return TransformSplitConfig.from_dict(v)
        return v


class OrchestratorConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    seed: int | None = None
    device: str | None = None
    data: DataConfig
    defaults: DefaultsConfig | None = None
    models: dict[str, ModelConfig]
    selection: list[str] | None = None

    @field_validator("models")
    @classmethod
    def _ensure_models_not_empty(
        cls, value: dict[str, ModelConfig]
    ) -> dict[str, ModelConfig]:
        if not value:
            msg = "config.models cannot be empty"
            raise ValueError(msg)
        return value

    @model_validator(mode="after")
    def _normalize_selection(self) -> OrchestratorConfig:
        models = self.models or {}
        if self.selection is None:
            self.selection = list(models.keys())
            return self

        missing = [name for name in self.selection if name not in models]
        if missing:
            msg = f"selection references unknown models: {', '.join(missing)}"
            raise ValueError(msg)
        return self
