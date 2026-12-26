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
    limits: tuple[str, ...] = ()  # known weaknesses, shown to people using the verdict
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
            limits=(
                "Trained by its authors on other data; not trained or modified here.",
                "On re-encoded GenVidBench clips it flagged most real clips as fake at its own cutoff.",
            ),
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
    for key in ("mean", "std", "limits"):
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


class _FrameSet:
    """Center-cropped, normalized frame tensors for a list of image paths."""

    def __init__(self, root, paths, spec_or_stats, image_size):
        from torchvision import transforms

        mean, std = spec_or_stats
        self.root, self.paths = Path(root), paths
        self.prepare = transforms.Compose(
            [
                transforms.CenterCrop(image_size),
                transforms.ToTensor(),
                transforms.Normalize(mean, std),
            ]
        )

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        from PIL import Image

        with Image.open(self.root / self.paths[index]) as image:
            return self.prepare(image.convert("RGB"))


def extract_features(model, root, paths, stats, image_size, device, workers=4):
    import torch
    from torch.utils.data import DataLoader

    loader = DataLoader(
        _FrameSet(root, paths, stats, image_size), batch_size=64, num_workers=workers
    )
    out = []
    with torch.inference_mode():
        for batch in loader:
            out.append(model(batch.to(device)).float().cpu())
    return torch.cat(out).numpy()


def train_frozen_head(
    frames: Path,
    output: Path,
    *,
    backbone: str = "vit_base_patch16_clip_224.openai",
    name: str | None = None,
    device: str = "cpu",
    c_grid: tuple[float, ...] = (0.003, 0.01, 0.03, 0.1),
    normalize_clips: bool = True,
    limits: tuple[str, ...] = (),
    hold_out: tuple[str, ...] = (),
    license: str = "",
    workers: int = 4,
) -> DetectorSpec:
    """Fit a frozen-backbone logistic head on a prepared frames directory and save it.

    Only the train and val splits are read. The regularization strength and the cutoff are
    chosen on val (video-level AUC, then balanced accuracy); the test split, which holds the
    unseen generator, is never opened here.
    """
    import timm
    from sklearn.metrics import roc_auc_score

    frames = Path(frames)
    manifest = json.loads((frames / "manifest.json").read_text())
    held = set(hold_out)
    rows = [
        r
        for r in manifest["videos"]
        if r["split"] in {"train", "val"} and r["generator"] not in held
    ]
    if held - {r["generator"] for r in manifest["videos"]}:
        raise ValueError(f"Unknown generator in hold_out: {sorted(held)}")
    for split in ("train", "val"):
        if not any(r["split"] == split for r in rows):
            raise ValueError(f"{frames}: no {split} videos")
    model = timm.create_model(backbone, pretrained=True, num_classes=0)
    model.eval().to(device)
    config = model.pretrained_cfg
    mean = tuple(float(v) for v in config["mean"])
    std = tuple(float(v) for v in config["std"])
    size = int(config["input_size"][-1])

    def gather(split):
        subset = [r for r in rows if r["split"] == split]
        paths = [f["path"] for r in subset for f in r["frames"]]
        owner = np.repeat(np.arange(len(subset)), [len(r["frames"]) for r in subset])
        labels = np.array([int(r["label"] == "fake") for r in subset])
        features = extract_features(
            model, frames, paths, (mean, std), size, device, workers
        )
        return subset, features, owner, labels

    train_rows, train_x, train_owner, train_y = gather("train")
    val_rows, val_x, val_owner, val_y = gather("val")
    best = None
    for c in c_grid:
        head = fit_head(train_x, train_y[train_owner], c, device)
        m, s_, w, b = head
        frame_p = 1 / (1 + np.exp(-(((val_x - m) / s_) @ w + b)))
        video_p = np.bincount(val_owner, frame_p) / np.bincount(val_owner)
        auc = float(roc_auc_score(val_y, video_p))
        if best is None or auc > best[0]:
            best = (auc, c, head, video_p)
    auc, c, head, video_p = best
    cutoffs = np.linspace(0.05, 0.95, 91)
    balanced = [
        0.5 * ((video_p[val_y == 0] < t).mean() + (video_p[val_y == 1] >= t).mean())
        for t in cutoffs
    ]
    threshold = round(float(cutoffs[int(np.argmax(balanced))]), 2)
    generators = sorted({r["generator"] for r in train_rows if r["label"] == "fake"})
    spec = DetectorSpec(
        name=name or f"{backbone.split('.')[0]}-probe",
        kind="frozen-head",
        backbone=backbone,
        mean=mean,
        std=std,
        image_size=size,
        threshold=threshold,
        normalize_clips=normalize_clips
        and bool(manifest["recipe"].get("normalized_clips")),
        notes=(
            f"Logistic-regression head on frozen {backbone} features; C={c} and the "
            "cutoff were chosen on validation data only."
        ),
        limits=limits,
        license=license,
        trained_on={
            "dataset": f"{manifest['recipe'].get('repository')} @ {manifest['recipe'].get('revision', '')[:10]}",
            "frames_dir": frames.name,
            "fake_generators": generators,
            "videos": {
                "real": int(sum(r["label"] == "real" for r in train_rows)),
                "fake": int(sum(r["label"] == "fake" for r in train_rows)),
            },
            "held_out": sorted(held),
            "val_auc": round(auc, 4),
            "regularization_C": c,
        },
    )
    save_frozen_head(output, spec, head)
    return spec
