"""Image transform pipeline for training and inference.

Transforms are configured via :class:`TransformConfig`, a typed Pydantic model
that replaces the previous dict-of-booleans toggle system.  The same
:func:`build_transforms` function is used by both the training engine and the
web UI so there is exactly one code path for constructing the pipeline.

Example YAML (``train.yaml``)::

    defaults:
      transforms:
        train:
          random_resized_crop: true
          random_flip: true
          color_jitter: true
        eval:
          center_crop: true

"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, ConfigDict

if TYPE_CHECKING:
    from torchvision import transforms

# ---------------------------------------------------------------------------
# Typed configuration
# ---------------------------------------------------------------------------


class TransformConfig(BaseModel):
    """Toggle flags for each augmentation / preprocessing step.

    All flags default to a sensible *eval* baseline (resize + to_tensor +
    normalize).  Train-specific augmentations default to *False* so they must
    be explicitly enabled.
    """

    model_config = ConfigDict(extra="forbid")

    ensure_rgb: bool = True
    resize: bool = True
    center_crop: bool = False
    random_resized_crop: bool = False
    random_flip: bool = False
    color_jitter: bool = False
    to_tensor: bool = True
    normalize: bool = True


class TransformSplitConfig(BaseModel):
    """Per-split transform configuration (``train`` + ``eval``)."""

    model_config = ConfigDict(extra="forbid")

    train: TransformConfig = TransformConfig(
        random_resized_crop=True,
        random_flip=True,
        center_crop=False,
    )
    eval: TransformConfig = TransformConfig(
        center_crop=True,
        random_resized_crop=False,
        random_flip=False,
    )

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> TransformSplitConfig:
        """Parse a raw YAML mapping into a typed split config."""
        return cls.model_validate(raw)

    def merge_over(self, other: TransformSplitConfig) -> TransformSplitConfig:
        """Return a new config where *other* overrides fields set in *self*.

        Fields not explicitly set in *other* (``exclude_unset=True``) fall
        through to the values in *self*, giving a proper deep merge instead of
        the previous shallow ``dict.update``.
        """
        train_merged = {
            **self.train.model_dump(),
            **(
                other.train.model_dump(exclude_unset=True)
                if "train" in other.model_fields_set
                else {}
            ),
        }
        eval_merged = {
            **self.eval.model_dump(),
            **(
                other.eval.model_dump(exclude_unset=True)
                if "eval" in other.model_fields_set
                else {}
            ),
        }
        return TransformSplitConfig(
            train=TransformConfig(**train_merged),
            eval=TransformConfig(**eval_merged),
        )


# ---------------------------------------------------------------------------
# Pipeline builder
# ---------------------------------------------------------------------------

_IMAGENET_MEAN = [0.485, 0.456, 0.406]
_IMAGENET_STD = [0.229, 0.224, 0.225]


def _ensure_rgb(image):
    """Module-level callable so transforms can be pickled by spawned workers."""
    return image.convert("RGB") if image.mode != "RGB" else image


def build_transforms(
    image_size: int, config: TransformConfig, *, train: bool
) -> transforms.Compose:
    """Build a ``torchvision.transforms.Compose`` pipeline from a typed config.

    Parameters
    ----------
    image_size:
        Target spatial resolution (height == width assumed).
    config:
        Typed toggle config.  Use :data:`TransformConfig` defaults for a
        sensible eval pipeline; set ``random_resized_crop``, ``random_flip``,
        etc. for augmented training.
    train:
        Informational flag — the actual augmentation behaviour is driven by
        *config* flags, not this argument.  Kept for call-site clarity.
    """
    from torchvision import transforms

    _ = train  # explicit: behaviour is fully determined by config flags

    ops: list[Any] = []

    if config.ensure_rgb:
        ops.append(transforms.Lambda(_ensure_rgb))

    if config.random_resized_crop:
        ops.append(transforms.RandomResizedCrop(image_size, scale=(0.9, 1.0)))
    elif config.resize:
        ops.append(transforms.Resize(image_size + 32))

    if config.center_crop and not config.random_resized_crop:
        ops.append(transforms.CenterCrop(image_size))

    if config.random_flip:
        ops.append(transforms.RandomHorizontalFlip())

    if config.color_jitter:
        ops.append(transforms.ColorJitter(0.2, 0.2, 0.2, 0.05))

    if config.to_tensor:
        ops.append(transforms.ToTensor())

    if config.normalize:
        ops.append(transforms.Normalize(mean=_IMAGENET_MEAN, std=_IMAGENET_STD))

    return transforms.Compose(ops)


__all__ = ["TransformConfig", "TransformSplitConfig", "build_transforms"]
