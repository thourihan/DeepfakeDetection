"""Historical YAML input adapter. Runtime code uses resolved detector settings."""

from __future__ import annotations

from pydantic import Field, model_validator

from deepfake_detection.catalog import architecture
from deepfake_detection.settings import (
    DataConfig,
    DatasetSettings,
    DetectorSettings,
    StrictSettings,
    TrainingConfig,
)

from .transforms import TransformSplitConfig


class _Build(StrictSettings):
    kind: str | None = None
    id: str | None = None
    builder: str | None = None
    pretrained: bool | None = None
    img_size: int | None = Field(None, gt=0)
    kwargs: dict | None = None


class _Inference(StrictSettings):
    weights: str | None = None
    split: str | None = None
    batch_size: int | None = Field(None, gt=0)
    num_workers: int | None = Field(None, ge=0)
    img_size: int | None = Field(None, gt=0)


class _Defaults(StrictSettings):
    model: _Build | None = None
    training: TrainingConfig | None = None
    inference: _Inference | None = None
    transforms: TransformSplitConfig | None = None


class _Entry(_Defaults):
    model: _Build
    output_dir: str | None = None
    class_labels: dict[str, str] | None = None
    num_classes: int | None = Field(None, ge=2)
    display_name: str | None = None
    label: str | None = None


class _Legacy(StrictSettings):
    seed: int | None = None
    device: str | None = None
    data: DataConfig
    defaults: _Defaults | None = None
    models: dict[str, _Entry]
    selection: list[str] | None = None


def _merge(default, override, *, exclude_none=False):
    return {
        **(
            default.model_dump(exclude_unset=True, exclude_none=exclude_none)
            if default
            else {}
        ),
        **(
            override.model_dump(exclude_unset=True, exclude_none=exclude_none)
            if override
            else {}
        ),
    }


def _identity(build: dict) -> str:
    kind = build.get("kind") or "timm"
    kwargs = build.get("kwargs") or {}
    if kind == "catalog":
        return architecture(build.get("id") or "").id
    if kind == "timm":
        if not build.get("id"):
            raise ValueError("timm models require an 'id' field")
        return architecture("timm:" + build["id"]).id
    if kind != "import":
        raise ValueError(f"Unknown model kind: {kind}")
    builder = build.get("builder")
    if builder == "orchestration.model_registry:build_timm":
        return architecture("timm:" + kwargs.get("model_name", "")).id
    known = {
        "orchestration.model_registry:build_released_efficientnet": "efficientnet_b3_legacy",
        "orchestration.model_registry:build_fastervit": "faster_vit_2_224",
    }
    if builder not in known:
        raise ValueError(
            "Arbitrary import builders are retired; register an architecture in deepfake_detection.catalog"
        )
    identity = known[builder]
    if (
        identity == "faster_vit_2_224"
        and kwargs.get("model_name", identity) != identity
    ):
        raise ValueError("Only catalogued FasterViT architectures are supported")
    return identity


class OrchestratorConfig(DatasetSettings):
    """Accept old configs once at the boundary, including existing Python callers."""

    @model_validator(mode="before")
    @classmethod
    def legacy(cls, raw):
        if isinstance(raw, dict) and raw.get("mode") == "dataset":
            return raw
        old = _Legacy.model_validate(raw)
        defaults = old.defaults or _Defaults()
        models = {}
        for name, entry in old.models.items():
            build = _merge(defaults.model, entry.model, exclude_none=True)
            training = TrainingConfig(**_merge(defaults.training, entry.training))
            inference = _Inference(**_merge(defaults.inference, entry.inference))
            transforms = (
                (defaults.transforms or TransformSplitConfig()).merge_over(
                    entry.transforms
                )
                if entry.transforms
                else defaults.transforms or TransformSplitConfig()
            )
            kwargs = dict(build.get("kwargs") or {})
            identity = _identity(build)
            # Preserve historical precedence, resolving both phase sizes exactly once.
            base_size = (
                build.get("img_size") or kwargs.get("img_size") or old.data.img_size
            )
            train_size = training.img_size or base_size
            pretrained = bool(
                kwargs.pop("pretrained", build.get("pretrained") or False)
            )
            kwargs.pop("model_name", None)
            models[name] = DetectorSettings(
                architecture=identity,
                kwargs=kwargs,
                pretrained=pretrained,
                weights=inference.weights,
                labels=entry.class_labels
                if entry.class_labels is not None
                else old.data.class_labels,
                num_classes=entry.num_classes or old.data.num_classes,
                image_size=inference.img_size or train_size,
                train_image_size=train_size,
                preprocessing=transforms.eval,
                train_preprocessing=transforms.train,
                training=training,
                output_dir=entry.output_dir or f"runs/{name}",
                display_name=entry.display_name or entry.label or name,
                batch_size=inference.batch_size or training.batch_size,
                num_workers=inference.num_workers
                if inference.num_workers is not None
                else training.num_workers,
                split=inference.split or old.data.test_split,
            )
        return {
            "mode": "dataset",
            "data": old.data,
            "seed": old.seed,
            "device": old.device,
            "models": models,
            "selection": old.selection,
        }
