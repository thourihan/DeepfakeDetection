"""Pinned release artifacts and opt-in, atomic checkpoint downloads."""

from __future__ import annotations

import hashlib
import os
import tempfile
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen

from deepfake_detection.catalog import ReleaseArtifact


def require_weights_path(path: Path | None) -> Path:
    """Require an explicit, existing checkpoint before starting inference."""
    if path is None:
        raise ValueError(
            "Inference requires trained weights. Set inference.weights to a checkpoint file."
        )
    path = Path(path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(
            f"Inference weights not found: {path}. Download the matching checkpoint from "
            "https://github.com/thourihan/DeepfakeDetection/releases/tag/v0.3.0 "
            "or set inference.weights to your trained checkpoint."
        )
    return path


def validate_release_labels(labels) -> None:
    """Release checkpoints classify fake/real; do not silently relabel them."""
    try:
        compatible = (
            labels is not None
            and len(labels) == 2
            and {int(k): v for k, v in labels.items()} == {0: "fake", 1: "real"}
        )
    except (TypeError, ValueError, AttributeError):
        compatible = False
    if not compatible:
        raise ValueError(
            'Release downloads require data.class_labels: {"0": fake, "1": real}. '
            "Custom label mappings require your own trained weights."
        )


def artifact_for_model(settings) -> ReleaseArtifact:
    """Only map the known released topologies; never guess from an alias/name."""
    from deepfake_detection.catalog import architecture

    spec = architecture(settings.architecture)
    kwargs = settings.kwargs
    permitted = (
        {"img_size"}
        if spec.backend == "timm"
        else {"pretrained", "model_name"}
        if spec.backend == "fastervit"
        else set()
    )
    if (
        settings.num_classes != 2
        or settings.image_size != spec.input_size
        or spec.release is None
        or not set(kwargs) <= permitted
        or kwargs.get("img_size", settings.image_size) != settings.image_size
    ):
        raise ValueError(
            "No compatible v0.3.0 release weights for this configuration. Provide your trained checkpoint through inference.weights."
        )
    return spec.release


def verify_artifact(path: Path, artifact: ReleaseArtifact) -> None:
    if path.stat().st_size != artifact.size:
        raise ValueError(
            f"Checkpoint size mismatch: {path}. Expected {artifact.size} bytes."
        )
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != artifact.sha256:
        raise ValueError(
            f"Checkpoint checksum mismatch: {path}. Existing files are not overwritten."
        )


def download_artifact(path: str | Path, artifact: ReleaseArtifact) -> bool:
    """Download and verify before publishing. Return False for a verified cache hit.

    A hard link atomically publishes the temporary file without replacing an
    existing destination, including one created by another process mid-download.
    """
    path = Path(path).expanduser()
    if path.exists():
        verify_artifact(path, artifact)
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".part", dir=path.parent
    )
    temporary = Path(temporary)
    try:
        with os.fdopen(fd, "wb") as destination:
            request = Request(
                artifact.url, headers={"User-Agent": "DeepfakeDetection/1.0"}
            )
            try:
                with urlopen(request, timeout=30) as source:
                    received = 0
                    while chunk := source.read(1024 * 1024):
                        received += len(chunk)
                        if received > artifact.size:
                            raise ValueError(
                                "Download exceeds the published checkpoint size"
                            )
                        destination.write(chunk)
            except (URLError, TimeoutError) as exc:
                raise RuntimeError(
                    f"Could not download {artifact.filename}; check your connection and retry"
                ) from exc
        verify_artifact(temporary, artifact)
        try:
            os.link(temporary, path)
        except FileExistsError:
            verify_artifact(path, artifact)
            return False
        return True
    finally:
        temporary.unlink(missing_ok=True)


def download_config_weights(
    config_path: str | Path, *, models=None, missing_only: bool = False
) -> list[tuple[Path, bool]]:
    """Download selected releases without constructing models.

    By default, verify existing files as official release artifacts. Evaluation
    uses missing_only=True to preserve arbitrary existing trained checkpoints.
    """
    from deepfake_detection.settings import load_config

    return prepare_weights(
        load_config(config_path).selected(models),
        download_missing=True,
        verify_existing=not missing_only,
    )


def prepare_weights(resolved, *, download_missing: bool, verify_existing: bool = False):
    """Validate the full selected plan before any download; never build models."""
    plan = []
    for settings in resolved.values():
        if not settings.weights:
            require_weights_path(None)
        path = Path(settings.weights).expanduser()
        artifact = None
        if not path.is_file() or verify_existing:
            if not download_missing:
                require_weights_path(path)
            validate_release_labels(settings.labels)
            artifact = artifact_for_model(settings)
        plan.append((path, artifact))
    return [
        (path, download_artifact(path, artifact) if artifact is not None else False)
        for path, artifact in plan
    ]
