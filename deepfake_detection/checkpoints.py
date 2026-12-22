"""Versioned detector checkpoint metadata, with safe legacy read adapters."""

from __future__ import annotations

from collections.abc import Mapping

from pydantic import BaseModel, ConfigDict, Field, model_validator

from orchestration.transforms import TransformConfig

from .catalog import architecture, identity_for_model

FORMAT = "deepfake-detection"
VERSION = 1


class DetectorMetadata(BaseModel):
    model_config = ConfigDict(extra="forbid")
    architecture: str
    num_classes: int = Field(ge=2)
    image_size: int = Field(gt=0)
    preprocessing: TransformConfig
    class_to_idx: dict[str, int]

    @model_validator(mode="after")
    def consistent(self):
        self.architecture = architecture(self.architecture).id
        mapping = self.class_to_idx
        if (
            len(mapping) != self.num_classes
            or set(mapping.values()) != set(range(self.num_classes))
            or any(not label for label in mapping)
        ):
            raise ValueError("class_to_idx must uniquely cover every output")
        return self


def metadata_for(settings, image_size: int, class_to_idx) -> DetectorMetadata:
    return DetectorMetadata(
        architecture=identity_for_model(settings.model),
        num_classes=settings.num_classes,
        image_size=image_size,
        preprocessing=settings.transforms.eval,
        class_to_idx=class_to_idx,
    )


def read_payload(payload, *, expected: dict | None = None):
    """Return parameters, class mapping, metadata. No unsafe pickle fallback."""
    metadata = None
    labels = None
    state = payload
    if isinstance(payload, Mapping):
        if "format" in payload or "format_version" in payload:
            if (
                payload.get("format") != FORMAT
                or type(payload.get("format_version")) is not int
                or payload["format_version"] != VERSION
            ):
                raise ValueError("Unsupported checkpoint format/version")
            metadata = DetectorMetadata.model_validate(payload.get("metadata"))
            if expected:
                actual = metadata.model_dump()
                for key, value in expected.items():
                    if key == "architecture":
                        value = architecture(value).id
                    if key not in actual or actual[key] != value:
                        raise ValueError(
                            f"Checkpoint metadata mismatch for {key}: expected {value!r}, stored {actual.get(key)!r}"
                        )
            labels = metadata.class_to_idx
            state = payload.get("model")
        elif "model" in payload or "state_dict" in payload:
            labels = payload.get("class_to_idx")
            state = payload.get("model", payload.get("state_dict"))
    if not isinstance(state, Mapping) or not state:
        raise ValueError("Checkpoint does not contain a nonempty model state dict")
    return state, labels, metadata


def envelope(model, metadata: DetectorMetadata, **training_state):
    return {
        **training_state,
        "format": FORMAT,
        "format_version": VERSION,
        "metadata": metadata.model_dump(),
        "class_to_idx": metadata.class_to_idx,
        "model": model.state_dict(),
    }
