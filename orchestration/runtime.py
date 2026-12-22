from __future__ import annotations

import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch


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
    ) -> dict[str, Any]:
        state: dict[str, Any] = {
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict() if optimizer else None,
            "scheduler": scheduler.state_dict() if scheduler else None,
            "best_metric": best_metric,
            "best_epoch": best_epoch,
            "fingerprint": self.fingerprint,
            "saved_at": datetime.now().isoformat(),
        }
        if extra:
            state.update(extra)
        if self.metadata is None:
            raise ValueError("New checkpoints require complete detector metadata")
        from deepfake_detection.checkpoints import envelope

        state = envelope(
            model,
            self.metadata,
            **{key: value for key, value in state.items() if key != "model"},
        )
        torch.save(state, self.latest_path)
        if is_best:
            torch.save(state, self.best_path)
        return state

    def load(
        self,
        *,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer | None = None,
        scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
        prefer_best: bool = False,
        strict: bool = True,
    ) -> dict[str, Any] | None:
        path = (
            self.best_path
            if prefer_best and self.best_path.exists()
            else self.latest_path
        )
        if not path.exists():
            return None
        state = torch.load(path, map_location="cpu", weights_only=True)
        stored_fp = state.get("fingerprint")
        if stored_fp and stored_fp != self.fingerprint:
            if strict:
                msg = (
                    "Checkpoint fingerprint mismatch. Refusing to resume. "
                    f"expected={self.fingerprint} stored={stored_fp}"
                )
                raise ValueError(msg)
            return None
        model.load_state_dict(state["model"])
        if optimizer and state.get("optimizer"):
            optimizer.load_state_dict(state["optimizer"])
        if scheduler and state.get("scheduler"):
            scheduler.load_state_dict(state["scheduler"])
        return state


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
