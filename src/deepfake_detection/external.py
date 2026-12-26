"""Pinned, verified loading of third-party image detectors (issue #97).

The repository does not vouch for these weights. A spec records everything that has gone
wrong with public detectors: unpinned revisions, wrong class order, wrong normalization,
and checkpoints that disagree with their own model cards.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn


@dataclass(frozen=True)
class ExternalDetector:
    name: str
    repo: str
    revision: str  # full commit hash, never a branch name
    filename: str
    sha256: str
    size: int
    labels: dict[int, str]  # output index -> "real" / "fake"
    mean: tuple[float, float, float]
    std: tuple[float, float, float]
    threshold: float | None  # upstream's suggested P(fake) cutoff, if any
    license: str
    source_url: str


IMAGER_1_PRO = ExternalDetector(
    name="imager-1-pro",
    repo="Imagers/imager-1-pro",
    revision="7da4f313afc5cb691feb41a31156a7477ffa5781",
    filename="pytorch_model.bin",
    sha256="2f21c83c5d1e8e60f23a242dcb3a2007e00c4ad73cbb2f412a3f02c32cba82e7",
    size=350384947,
    labels={0: "real", 1: "fake"},  # upstream: 0 = real, 1 = ai_generated
    mean=(0.485, 0.456, 0.406),
    std=(0.229, 0.224, 0.225),
    threshold=0.64,
    license="Apache-2.0",
    source_url="https://huggingface.co/Imagers/imager-1-pro",
)

EXTERNAL_DETECTORS = {IMAGER_1_PRO.name: IMAGER_1_PRO}


def verify_file(spec: ExternalDetector, path: Path) -> Path:
    """Refuse any file whose size or SHA-256 differs from the pinned release."""
    path = Path(path)
    if path.stat().st_size != spec.size:
        raise ValueError(f"{spec.name}: unexpected file size for {path}")
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    if digest.hexdigest() != spec.sha256:
        raise ValueError(f"{spec.name}: SHA-256 mismatch for {path}")
    return path


def fetch(spec: ExternalDetector) -> Path:
    """Download (or reuse the cached) pinned file from the Hugging Face Hub, verified."""
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(spec.repo, spec.filename, revision=spec.revision)
    return verify_file(spec, Path(path))


def load_state_dict(path: Path) -> dict[str, torch.Tensor]:
    """Read tensors only; pickled objects are refused (weights_only)."""
    path = Path(path)
    if path.suffix == ".safetensors":
        from safetensors.torch import load_file

        return load_file(str(path))
    payload = torch.load(path, map_location="cpu", weights_only=True)
    state = payload.get("state_dict", payload) if isinstance(payload, dict) else None
    if not state or not all(isinstance(v, torch.Tensor) for v in state.values()):
        raise ValueError(f"{path}: expected a state dict of tensors")
    return state


def build_imager_pro(state: dict[str, torch.Tensor]) -> nn.Module:
    """ConvNeXt-Base with a two-class head; strict loading catches any shape mismatch."""
    from torchvision import models

    model = models.convnext_base(weights=None)
    model.classifier[2] = nn.Linear(model.classifier[2].in_features, 2)
    model.load_state_dict(state, strict=True)
    return model.eval()


def load_external(name: str, path: Path | None = None) -> nn.Module:
    """Return the verified model for a registered external detector."""
    if name not in EXTERNAL_DETECTORS:
        raise ValueError(f"Unknown external detector {name!r}")
    spec = EXTERNAL_DETECTORS[name]
    verified = verify_file(spec, path) if path is not None else fetch(spec)
    return build_imager_pro(load_state_dict(verified))


def frame_scorer(name: str, device: str = "cpu", path: Path | None = None):
    """Callable mapping RGB frames to P(fake), using the spec's own normalization."""
    from torchvision import transforms

    spec = EXTERNAL_DETECTORS[name]
    fake_index = next(i for i, label in spec.labels.items() if label == "fake")
    model = load_external(name, path).to(device)
    prepare = transforms.Compose(
        [
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(spec.mean, spec.std),
        ]
    )

    def score(frames):
        batch = torch.stack([prepare(frame) for frame in frames]).to(device)
        with torch.inference_mode():
            return model(batch).softmax(-1)[:, fake_index].cpu().tolist()

    return score
