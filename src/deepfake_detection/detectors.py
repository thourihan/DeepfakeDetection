"""Video detector specs, separate from the still-image model catalog (issue #96).

A video detector is a frame scorer plus the rules that turn frame scores into a verdict:
how many frames to sample, how to combine them, and the cutoff. Two kinds exist:

* ``external``: third-party weights registered in ``external.py`` (pinned and verified).
* ``frozen-head``: a frozen timm backbone with a small logistic-regression head we trained.
  Stored as a directory with ``detector.json`` and ``head.npz`` (plain arrays, no pickle).

``deepfake-detection predict-video --detector NAME_OR_PATH`` loads either kind.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from .video import AGGREGATORS

KINDS = ("external", "frozen-head")
SPEC_FILE = "detector.json"
HEAD_FILE = "head.npz"


@dataclass(frozen=True)
class DetectorSpec:
    name: str
    kind: str
    threshold: float = 0.5
    frames: int = 8
    aggregation: str = "mean"
    # Re-encode the clip through the training chain (clips.normalize) before sampling frames.
    normalize_clips: bool = False
    license: str = ""
    notes: str = ""
    # external
    external: str | None = None
    # frozen-head
    backbone: str | None = None
    mean: tuple[float, float, float] = (0.485, 0.456, 0.406)
    std: tuple[float, float, float] = (0.229, 0.224, 0.225)
    image_size: int = 224
    head: str = HEAD_FILE
    trained_on: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}, got {self.kind!r}")
        if not 0.0 <= self.threshold <= 1.0:
            raise ValueError("threshold must be in [0, 1]")
        if self.frames < 1:
            raise ValueError("frames must be at least 1")
        if self.aggregation not in AGGREGATORS:
            raise ValueError(
                f"aggregation must be one of {sorted(AGGREGATORS)}, got {self.aggregation!r}"
            )
        if self.kind == "external" and not self.external:
            raise ValueError("an external detector needs `external`")
        if self.kind == "frozen-head" and not self.backbone:
            raise ValueError("a frozen-head detector needs `backbone`")
        if "/" in self.head or "\\" in self.head:
            raise ValueError("head must be a file name inside the detector directory")


PACKAGED = Path(__file__).parent / "detector_data"


def builtin_detectors() -> dict[str, DetectorSpec]:
    from .external import EXTERNAL_DETECTORS

    registry = {
        name: DetectorSpec(
            name=name,
            kind="external",
            external=name,
            threshold=spec.threshold if spec.threshold is not None else 0.5,
            license=spec.license,
            notes=f"Third-party weights from {spec.source_url}",
        )
        for name, spec in EXTERNAL_DETECTORS.items()
    }
    for directory in sorted(PACKAGED.glob(f"*/{SPEC_FILE}")):
        registry[directory.parent.name] = (
            None  # resolved from its directory in load_spec
        )
    return registry


def load_spec(reference: str | Path) -> tuple[DetectorSpec, Path | None]:
    """Resolve a built-in name, a detector directory, or a detector.json path."""
    registry = builtin_detectors()
    if str(reference) in registry and registry[str(reference)] is not None:
        return registry[str(reference)], None
    path = PACKAGED / str(reference) if str(reference) in registry else Path(reference)
    if path.is_dir():
        path = path / SPEC_FILE
    if not path.is_file():
        raise ValueError(
            f"Unknown detector {str(reference)!r}: not one of {sorted(registry)} "
            "and not a detector directory"
        )
    data = json.loads(path.read_text())
    unknown = set(data) - set(DetectorSpec.__dataclass_fields__)
    if unknown:
        raise ValueError(f"{path}: unknown fields {sorted(unknown)}")
    for key in ("mean", "std"):
        if key in data:
            data[key] = tuple(data[key])
    return DetectorSpec(**data), path.parent


def fit_head(features, labels, c: float = 0.1, device: str = "cpu"):
    """L2 logistic regression (sklearn's objective, C * sum(loss) + |w|^2 / 2) via LBFGS.

    Returns (feature_mean, feature_std, weight, bias) for ``save_frozen_head``.
    """
    import torch

    x = np.asarray(features, dtype=np.float64)
    mean, std = x.mean(0), x.std(0) + 1e-6
    z = torch.as_tensor((x - mean) / std, dtype=torch.float32, device=device)
    t = torch.as_tensor(np.asarray(labels), dtype=torch.float32, device=device)
    w = torch.zeros(z.shape[1], device=device, requires_grad=True)
    b = torch.zeros(1, device=device, requires_grad=True)
    optimizer = torch.optim.LBFGS([w, b], max_iter=200, line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        loss = (
            c
            * torch.nn.functional.binary_cross_entropy_with_logits(
                z @ w + b, t, reduction="sum"
            )
            + 0.5 * (w * w).sum()
        )
        loss.backward()
        return loss

    optimizer.step(closure)
    return (
        mean.astype(np.float32),
        std.astype(np.float32),
        w.detach().cpu().numpy(),
        b.detach().cpu().numpy(),
    )


def save_frozen_head(directory: Path, spec: DetectorSpec, head) -> Path:
    """Write ``detector.json`` and ``head.npz`` (mean, std, weight, bias) to a directory."""
    if spec.kind != "frozen-head":
        raise ValueError("save_frozen_head needs a frozen-head spec")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    mean, std, weight, bias = head
    np.savez(directory / spec.head, mean=mean, std=std, weight=weight, bias=bias)
    (directory / SPEC_FILE).write_text(json.dumps(asdict(spec), indent=2) + "\n")
    return directory


def build_scorer(
    spec: DetectorSpec,
    base: Path | None = None,
    device: str = "cpu",
    weights: Path | None = None,
):
    """Callable mapping RGB frames to P(fake) for any detector kind."""
    if spec.kind == "external":
        from .external import frame_scorer

        return frame_scorer(spec.external, device, weights)

    import timm
    import torch
    from torchvision import transforms

    arrays = np.load(Path(base) / spec.head, allow_pickle=False)
    mean, std, weight, bias = (arrays[k] for k in ("mean", "std", "weight", "bias"))
    model = timm.create_model(spec.backbone, pretrained=True, num_classes=0)
    model.eval().to(device)
    if weight.shape[0] != model.num_features:
        raise ValueError(
            f"{spec.name}: head expects {weight.shape[0]} features, "
            f"backbone {spec.backbone} gives {model.num_features}"
        )
    prepare = transforms.Compose(
        [
            transforms.CenterCrop(spec.image_size),
            transforms.ToTensor(),
            transforms.Normalize(spec.mean, spec.std),
        ]
    )
    mean_t, std_t, weight_t, bias_t = (
        torch.as_tensor(a, device=device) for a in (mean, std, weight, bias)
    )

    def score(frames):
        batch = torch.stack([prepare(frame) for frame in frames]).to(device)
        with torch.inference_mode():
            z = (model(batch).float() - mean_t) / std_t
            return torch.sigmoid(z @ weight_t + bias_t).cpu().tolist()

    return score
