"""Pinned release artifacts and opt-in, atomic checkpoint downloads."""

from __future__ import annotations

import hashlib
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen

RELEASE_URL = "https://github.com/thourihan/DeepfakeDetection/releases/download/v0.3.0/"


@dataclass(frozen=True)
class ReleaseArtifact:
    filename: str
    size: int
    sha256: str

    @property
    def url(self) -> str:
        return RELEASE_URL + self.filename


# Sizes and SHA-256 digests published by GitHub's v0.3.0 release asset API.
ARTIFACTS = {
    "efficientformerv2_s1": ReleaseArtifact(
        "efficientformerv2_s1_v0.3.0.pth",
        23494523,
        "cc779dad1b4e797e40c0dd4f5fb2be91dd7e9cd69da0bf15fa961413fbb1db89",
    ),
    "efficientnet_b3": ReleaseArtifact(
        "efficientnet_b3_v0.3.0.pth",
        43344895,
        "80b52c4cc473c1024ba524ecc9adb564512e9fb29ae50d1057e58f49fbdc7309",
    ),
    "faster_vit_2_224": ReleaseArtifact(
        "faster_vit_2_224_v0.3.0.pth",
        304261791,
        "331333cc2208efb9cb3ecfd8db2263ab6c0b0ac8c75555acb1a259f1135c9d71",
    ),
}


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


def artifact_for_model(model, num_classes: int, image_size: int) -> ReleaseArtifact:
    """Only map the known released topologies; never guess from an alias/name."""
    kwargs = model.kwargs or {}
    kind = model.kind or "timm"
    key = None
    if num_classes == 2 and image_size == 224:
        if (
            kind == "timm"
            and model.id == "efficientformerv2_s1"
            and set(kwargs) <= {"img_size"}
            and kwargs.get("img_size", 224) == 224
        ):
            key = "efficientformerv2_s1"
        elif (
            kind == "import"
            and model.builder
            == "orchestration.model_registry:build_released_efficientnet"
            and not kwargs
        ):
            key = "efficientnet_b3"
        elif (
            kind == "import"
            and model.builder == "orchestration.model_registry:build_fastervit"
            and kwargs.get("model_name", "faster_vit_2_224") == "faster_vit_2_224"
            and set(kwargs) <= {"model_name", "pretrained"}
        ):
            key = "faster_vit_2_224"
    if key is None:
        raise ValueError(
            "No compatible v0.3.0 release weights for this configuration. "
            "Provide your trained checkpoint through inference.weights."
        )
    return ARTIFACTS[key]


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
    from .config import load_config, merge_model_config, select_models
    from .model_factory import resolve_image_size
    from .runtime import require_weights_path

    cfg = load_config(Path(config_path))
    names = select_models(
        cfg.selection if models is None else models, tuple(cfg.models)
    )
    plan = []
    for name in names:
        resolved = merge_model_config(
            name, cfg=cfg.models[name], defaults=cfg.defaults, data_cfg=cfg.data
        )
        if not resolved.inference.weights:
            require_weights_path(None)
        path = Path(resolved.inference.weights).expanduser()
        if missing_only and path.is_file():
            plan.append((path, None))
            continue
        validate_release_labels(cfg.data.class_labels)
        artifact = artifact_for_model(
            resolved.model,
            resolved.num_classes,
            resolve_image_size(
                resolved.model, resolved.training, resolved.inference, cfg.data
            ),
        )
        plan.append((path, artifact))
    return [
        (path, download_artifact(path, artifact) if artifact is not None else False)
        for path, artifact in plan
    ]
