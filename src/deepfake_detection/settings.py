"""Validated settings shared by inference, training and evaluation."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .catalog import architecture
from .transforms import TransformConfig


class StrictSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")


class DataConfig(StrictSettings):
    root: str
    train_split: str = "train"
    val_split: str = "val"
    test_split: str = "test"
    num_classes: int = Field(2, ge=2)
    img_size: int = Field(224, gt=0)
    class_labels: dict[str, str] | None = None


class TrainingConfig(StrictSettings):
    strategy: Literal["finetune", "linear_probe"] = "finetune"
    epochs: int = Field(10, gt=0)
    batch_size: int = Field(64, gt=0)
    num_workers: int = Field(4, ge=0)
    lr: float = Field(1e-3, ge=0)
    weight_decay: float = Field(1e-4, ge=0)
    img_size: int | None = Field(None, gt=0)
    resume: str | None = None
    accum_steps: int | None = Field(None, gt=0)
    early_stop_patience: int | None = Field(None, gt=0)
    warmup_epochs: int = Field(0, ge=0)
    monitor: Literal["accuracy", "loss"] = "accuracy"

    @model_validator(mode="after")
    def compatible_strategy(self):
        if self.strategy == "linear_probe" and self.warmup_epochs:
            raise ValueError(
                "linear_probe keeps the backbone frozen; warmup_epochs must be zero"
            )
        return self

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


def select_models(names, available) -> tuple[str, ...]:
    if (
        isinstance(names, str)
        or not names
        or any(not isinstance(name, str) or not name for name in names)
    ):
        raise ValueError("models must be a nonempty sequence of model names")
    if len(set(names)) != len(names):
        raise ValueError("models contains duplicate names")
    missing = set(names) - set(available)
    if missing:
        raise ValueError(f"Unknown or unloaded models: {', '.join(sorted(missing))}")
    return tuple(names)


class DetectorSettings(StrictSettings):
    architecture: str
    weights: str | None = None
    labels: dict[str, str] | None = None
    num_classes: int = Field(2, ge=2)
    image_size: int | None = Field(None, gt=0)
    preprocessing: TransformConfig = Field(
        default_factory=lambda: TransformConfig(center_crop=True)
    )
    display_name: str | None = None
    name: str = "detector"
    # Softmax fake probability at which the verdict turns to "fake".
    cutoff: float = Field(0.5, gt=0, lt=1)
    kwargs: dict[str, Any] = Field(default_factory=dict)
    pretrained: bool = False
    training: TrainingConfig | None = None
    train_preprocessing: TransformConfig = Field(
        default_factory=lambda: TransformConfig(
            random_resized_crop=True, random_flip=True
        )
    )
    train_image_size: int | None = Field(None, gt=0)
    output_dir: Path = Path("runs")
    batch_size: int = Field(64, gt=0)
    num_workers: int = Field(4, ge=0)
    split: str = "test"

    @model_validator(mode="after")
    def resolve(self):
        self.architecture = architecture(self.architecture).id
        self.image_size = self.image_size or architecture(self.architecture).input_size
        self.train_image_size = self.train_image_size or self.image_size
        if self.weights is not None and not self.weights.strip():
            raise ValueError("weights must name a checkpoint")
        return self

    @property
    def model_fingerprint(self):
        return {
            "architecture": self.architecture,
            "num_classes": self.num_classes,
            "kwargs": {
                key: value
                for key, value in self.kwargs.items()
                if key not in {"pretrained", "model_name", "img_size"}
            },
        }

    @property
    def transform_settings(self):
        return {
            "train": self.train_preprocessing.model_dump(),
            "eval": self.preprocessing.model_dump(),
        }


class PredictSettings(StrictSettings):
    mode: Literal["predict"] = "predict"
    device: str | None = None
    models: dict[str, DetectorSettings]
    selection: list[str] | None = None

    @model_validator(mode="after")
    def resolve_selection(self):
        if not self.models:
            raise ValueError("config.models cannot be empty")
        self.selection = list(
            select_models(
                self.selection if self.selection is not None else list(self.models),
                self.models,
            )
        )
        self.models = {
            name: model.model_copy(
                update={"name": name, "display_name": model.display_name or name}
            )
            for name, model in self.models.items()
        }
        if self.mode == "predict" and any(
            model.weights is None for model in self.models.values()
        ):
            raise ValueError("Prediction requires trained weights for every model")
        return self

    def selected(self, models=None):
        return {
            name: self.models[name]
            for name in select_models(
                self.selection if models is None else models, self.models
            )
        }


class DatasetSettings(PredictSettings):
    mode: Literal["dataset"] = "dataset"
    data: DataConfig
    seed: int | None = None

    @model_validator(mode="after")
    def resolve_training_defaults(self):
        for model in self.models.values():
            if model.training is None:
                model.training = TrainingConfig()
        return self


def load_config(path: str | Path | None = None) -> PredictSettings | DatasetSettings:
    import yaml

    if path is None:
        from importlib.resources import files

        raw = yaml.safe_load(
            files("deepfake_detection")
            .joinpath("predict.yaml")
            .read_text(encoding="utf-8")
        )
    else:
        with Path(path).open(encoding="utf-8") as handle:
            raw = yaml.safe_load(handle)
    if isinstance(raw, dict) and raw.get("mode") == "predict":
        return PredictSettings.model_validate(raw)
    from .config_schema import OrchestratorConfig

    return OrchestratorConfig.model_validate(raw)
