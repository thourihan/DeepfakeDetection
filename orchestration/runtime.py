from __future__ import annotations

import json
import os
import random
import tempfile
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np
import torch

from .weights import require_weights_path


def load_inference_weights(
    model: torch.nn.Module, path: Path | None, *, expected: dict | None = None
) -> dict[str, int] | None:
    """Load exact model parameters and return optional training class_to_idx metadata."""
    path = require_weights_path(path)
    state = torch.load(path, map_location="cpu", weights_only=True)
    from deepfake_detection.checkpoints import read_payload

    state, class_to_idx, _ = read_payload(state, expected=expected)
    try:
        model.load_state_dict(state, strict=True)
    except RuntimeError as exc:
        raise ValueError(
            f"Checkpoint '{path}' is incompatible with the configured model. "
            "Use the matching architecture and number of classes. "
            f"Details: {exc}"
        ) from exc
    return class_to_idx


def resolve_class_labels(metadata, configured, num_classes: int) -> dict[int, str]:
    checkpoint_labels = None
    if metadata is not None:
        if (
            not isinstance(metadata, Mapping)
            or not metadata
            or any(
                not isinstance(k, str) or not isinstance(v, int) or isinstance(v, bool)
                for k, v in metadata.items()
            )
        ):
            raise ValueError(
                "Checkpoint class_to_idx must map class names to integer indices"
            )
        checkpoint_labels = {index: label for label, index in metadata.items()}
        if len(checkpoint_labels) != len(metadata):
            raise ValueError("Checkpoint class_to_idx contains duplicate indices")
    labels = (
        {int(k): str(v) for k, v in configured.items()}
        if configured is not None
        else checkpoint_labels
    )
    if configured is not None and len(labels) != len(configured):
        raise ValueError("data.class_labels contains duplicate output indices")
    if labels is None:
        raise ValueError(
            "Checkpoint has no class_to_idx metadata; set data.class_labels explicitly"
        )
    if (
        set(labels) != set(range(num_classes))
        or len(set(labels.values())) != num_classes
        or any(not label for label in labels.values())
    ):
        raise ValueError("Class labels must uniquely cover every model output index")
    if checkpoint_labels is not None and labels != checkpoint_labels:
        raise ValueError("data.class_labels conflicts with checkpoint class_to_idx")
    return labels


@dataclass
class RunContext:
    """Filesystem + runtime info for a single model run."""

    model_name: str
    run_dir: Path
    checkpoints_dir: Path
    logs_dir: Path
    plots_dir: Path
    device: torch.device
    seed: int | None

    @classmethod
    def create(cls, settings, data, device, seed):
        run_dir = (
            (
                settings.output_dir
                / (datetime.now().strftime("%Y%m%d-%H%M%S-%f") + "-" + uuid4().hex[:8])
            )
            .expanduser()
            .resolve()
        )
        run_dir.mkdir(parents=True, exist_ok=False)
        paths = [run_dir / part for part in ("checkpoints", "logs", "plots")]
        for path in paths:
            path.mkdir()
        snapshot = {
            "model": settings.name,
            "model_cfg": settings.model_dump(mode="json"),
            "training": settings.training.model_dump()
            if settings.training is not None
            else None,
            "inference": {
                "weights": settings.weights,
                "split": settings.split,
                "batch_size": settings.batch_size,
                "num_workers": settings.num_workers,
                "img_size": settings.image_size,
            },
            "transforms": settings.transform_settings,
            "data": data.model_dump(),
            "num_classes": settings.num_classes,
            "effective_device": str(device),
            "seed": seed,
            "model_fingerprint": settings.model_fingerprint,
        }
        (run_dir / "config_snapshot.json").write_text(
            json.dumps(snapshot, indent=2), encoding="utf-8"
        )
        return cls(settings.name, run_dir, *paths, device, seed)


def resolve_device(requested: str | None = None) -> torch.device:
    device = torch.device(requested or ("cuda" if torch.cuda.is_available() else "cpu"))
    if device.type == "cuda" and not torch.cuda.is_available():
        warnings.warn(
            "CUDA unavailable; using CPU for inference/training", stacklevel=2
        )
        device = torch.device("cpu")
    return device


class CheckpointManager:
    """Save/load checkpoints with fingerprint validation."""

    def __init__(
        self, run_context: RunContext, fingerprint: dict[str, Any], metadata=None
    ):
        self.run_context = run_context
        self.fingerprint = fingerprint
        self.metadata = metadata
        self.latest_path = run_context.checkpoints_dir / "latest.ckpt"
        self.best_path = run_context.checkpoints_dir / "best.ckpt"

    def save(
        self,
        *,
        epoch: int,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer | None,
        scheduler: torch.optim.lr_scheduler.LRScheduler | None,
        best_metric: float,
        best_epoch: int,
        extra: dict[str, Any] | None = None,
        is_best: bool = False,
        scaler=None,
    ) -> dict[str, Any]:
        state: dict[str, Any] = {
            "epoch": epoch,
            "optimizer": optimizer.state_dict() if optimizer else None,
            "scheduler": scheduler.state_dict() if scheduler else None,
            "best_metric": best_metric,
            "best_epoch": best_epoch,
            "fingerprint": self.fingerprint,
            "saved_at": datetime.now().isoformat(),
            "scaler": scaler.state_dict() if scaler is not None else None,
            "rng": capture_rng(),
        }
        if extra:
            state.update(extra)
        if self.metadata is None:
            raise ValueError("New checkpoints require complete detector metadata")
        from deepfake_detection.checkpoints import envelope

        state = envelope(
            model,
            self.metadata,
            **state,
        )
        atomic_save(state, self.latest_path)
        if is_best:
            atomic_save(state, self.best_path)
        return state

    def load(
        self, *, path: Path, model, optimizer, scheduler, scaler, signature: dict
    ) -> dict:
        """Strict epoch-boundary resume from one explicit, complete checkpoint."""
        from deepfake_detection.checkpoints import read_payload

        path = Path(path).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"Resume checkpoint not found: {path}")
        state = torch.load(path, map_location="cpu", weights_only=True)
        read_payload(state, expected=self.metadata.model_dump())
        required = {
            "format_version",
            "epoch",
            "optimizer",
            "scheduler",
            "scaler",
            "rng",
            "epochs_no_improve",
            "training_signature",
            "warmup_completed",
            "best_metric",
            "best_epoch",
        }
        if not isinstance(state, dict) or not required <= state.keys():
            raise ValueError(
                "Checkpoint lacks complete training state; use it as inference weights or start a new run"
            )
        if (
            state.get("fingerprint") != self.fingerprint
            or state["training_signature"] != signature
        ):
            raise ValueError(
                "Checkpoint training settings/topology mismatch. Resume with the original schedule, data, transforms and controls"
            )
        best_state = self._historical_best(path, state, signature)
        # Check the companion weights too, before publishing them in this run.
        model.load_state_dict(best_state["model"], strict=True)
        model.load_state_dict(state["model"], strict=True)
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        restore_rng(state["rng"])
        atomic_save(best_state, self.best_path)
        return state

    def _historical_best(self, path: Path, state: dict, signature: dict) -> dict:
        """Preserve the actual best epoch, never relabel a later latest checkpoint."""
        from deepfake_detection.checkpoints import read_payload

        if state["epoch"] == state["best_epoch"]:
            best = state
        else:
            companion = path.with_name("best.ckpt")
            if not companion.is_file():
                raise ValueError(
                    "Resume requires the historical best.ckpt beside the supplied checkpoint; "
                    "latest.ckpt is from a different epoch. Restore the original companion file."
                )
            best = torch.load(companion, map_location="cpu", weights_only=True)
        read_payload(best, expected=self.metadata.model_dump())
        if (
            best.get("epoch") != state["best_epoch"]
            or best.get("best_epoch") != state["best_epoch"]
            or best.get("best_metric") != state["best_metric"]
            or best.get("fingerprint") != self.fingerprint
            or best.get("training_signature") != signature
        ):
            raise ValueError(
                "Historical best.ckpt does not match the resumed run's best epoch, metric or settings"
            )
        return best


def capture_rng() -> dict:
    numpy_state = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": [numpy_state[0], numpy_state[1].tolist(), *numpy_state[2:]],
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }


def restore_rng(state: dict) -> None:
    random.setstate(state["python"])
    numpy_state = state["numpy"]
    np.random.set_state(
        (numpy_state[0], np.array(numpy_state[1], dtype=np.uint32), *numpy_state[2:])
    )
    torch.set_rng_state(state["torch"])
    if state["cuda"] and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


def atomic_save(state, path: Path):
    fd, temporary = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".part", dir=path.parent
    )
    try:
        with os.fdopen(fd, "wb") as handle:
            torch.save(state, handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# Shared seed and dataset validation utilities
# ---------------------------------------------------------------------------


def apply_seed(seed: int | None) -> None:
    """Seed Python, NumPy, and PyTorch for reproducibility."""
    if seed is None:
        return
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def require_num_classes(
    dataset: Any,
    expected: int,
    *,
    split: str,
    dataset_root: Path | str | None = None,
) -> None:
    """Raise if an ImageFolder-style dataset exposes the wrong number of classes."""
    if expected <= 0:
        raise ValueError("expected number of classes must be positive")

    classes: Sequence[Any] | None = getattr(dataset, "classes", None)
    if classes is None:
        return

    actual = len(classes)
    if actual == expected:
        return

    preview = ", ".join(str(n) for n in classes[: min(5, actual)])
    if actual > 5:
        preview += ", …"
    root_hint = f" at {Path(dataset_root)}" if dataset_root is not None else ""
    raise ValueError(
        f"Class count mismatch for split '{split}'{root_hint}: "
        f"dataset exposes {actual} classes ({preview}) but config expects {expected}. "
        "Update config.data.num_classes to match the dataset."
    )


__all__ = [
    "RunContext",
    "CheckpointManager",
    "apply_seed",
    "require_num_classes",
    "require_weights_path",
    "load_inference_weights",
]
