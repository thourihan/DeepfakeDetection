"""Strict, dataset-free inference inputs and a single legacy YAML adapter.

The adapter only translates input; defaults are merged once by orchestration.config.
Training continues to require an explicit dataset through OrchestratorConfig.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from orchestration.config_schema import DataConfig, ModelConfig, OrchestratorConfig
from orchestration.model_factory import ModelBuildConfig
from orchestration.transforms import TransformConfig, TransformSplitConfig

from .catalog import architecture


class DetectorSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")
    architecture: str
    weights: str
    labels: dict[str, str] | None = None
    num_classes: int = Field(2, ge=2)
    image_size: int | None = Field(None, gt=0)
    preprocessing: TransformConfig = Field(
        default_factory=lambda: TransformConfig(center_crop=True)
    )
    display_name: str | None = None

    @field_validator("architecture")
    @classmethod
    def known_architecture(cls, value):
        architecture(value)
        return value

    @field_validator("weights")
    @classmethod
    def nonempty_weights(cls, value):
        if not value.strip():
            raise ValueError("weights must name a checkpoint")
        return value


class PredictSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")
    mode: Literal["predict"] = "predict"
    device: str | None = None
    models: dict[str, DetectorSettings]
    selection: list[str] | None = None

    @model_validator(mode="after")
    def valid_selection(self):
        from orchestration.config import select_models

        if not self.models:
            raise ValueError("models must not be empty")
        self.selection = list(
            select_models(
                self.selection if self.selection is not None else list(self.models),
                tuple(self.models),
            )
        )
        return self

    def legacy_input(self) -> OrchestratorConfig:
        """Translate per-model labels into model entries, without resolving defaults."""
        return OrchestratorConfig(
            device=self.device,
            data=DataConfig(root=""),
            selection=self.selection,
            models={
                name: ModelConfig(
                    model=ModelBuildConfig(
                        kind="catalog",
                        id=spec.architecture,
                        pretrained=False,
                        img_size=spec.image_size
                        or architecture(spec.architecture).input_size,
                    ),
                    inference={"weights": spec.weights, "img_size": spec.image_size},
                    transforms=TransformSplitConfig(eval=spec.preprocessing),
                    display_name=spec.display_name,
                    class_labels=spec.labels,
                    num_classes=spec.num_classes,
                )
                for name, spec in self.models.items()
            },
        )


def load_predict_settings(path: str | Path) -> PredictSettings:
    import yaml

    with Path(path).open(encoding="utf-8") as handle:
        return PredictSettings.model_validate(yaml.safe_load(handle))
