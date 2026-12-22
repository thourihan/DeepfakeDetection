"""Dataset evaluation adapter and compatibility exports for training helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from torch.utils.data import DataLoader
from torchvision import datasets

from deepfake_detection.images import open_rgb

from .config import ResolvedModelConfig as EngineConfig
from .model_factory import resolve_image_size
from .runtime import RunContext, require_num_classes, require_weights_path
from .training import _find_head as _find_head
from .training import _run_epoch as _run_epoch
from .training import build_dataloaders as build_dataloaders
from .training import train_model as train_model
from .transforms import build_transforms

# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------


def run_inference(
    *,
    run_context: RunContext,
    data_cfg: Any,
    model_cfg: EngineConfig,
    weights_path: Path | None,
) -> dict[str, Any]:
    weights_path = require_weights_path(weights_path)
    device = run_context.device
    image_size = resolve_image_size(
        model_cfg.model, model_cfg.training, model_cfg.inference, data_cfg
    )
    eval_tf = build_transforms(image_size, model_cfg.transforms.eval, train=False)

    split = model_cfg.inference.split or data_cfg.test_split
    dataset = datasets.ImageFolder(
        Path(data_cfg.root) / split, transform=eval_tf, loader=open_rgb
    )
    require_num_classes(dataset, model_cfg.num_classes, split=split)
    if len(dataset) == 0:
        raise FileNotFoundError(f"No images found under {dataset.root}")

    num_workers = (
        model_cfg.inference.num_workers
        if model_cfg.inference.num_workers is not None
        else model_cfg.training.num_workers
    )
    loader = DataLoader(
        dataset,
        batch_size=model_cfg.inference.batch_size or model_cfg.training.batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=num_workers > 0,
    )

    from deepfake_detection.detector import load_detector

    detector = load_detector(
        model_cfg,
        image_size=image_size,
        weights=weights_path,
        labels=model_cfg.class_labels,
        device=device,
    )
    labels = detector.labels
    expected_mapping = {label: index for index, label in labels.items()}
    if dataset.class_to_idx != expected_mapping:
        raise ValueError(
            "Evaluation class mapping disagrees with checkpoint/configured labels"
        )

    from .evaluation import evaluate_classifier

    val_path = Path(data_cfg.root).expanduser() / data_cfg.val_split
    validation = None
    if model_cfg.num_classes == 2 and val_path.is_dir() and split != data_cfg.val_split:
        validation = datasets.ImageFolder(val_path, transform=eval_tf, loader=open_rgb)
        require_num_classes(validation, model_cfg.num_classes, split=data_cfg.val_split)
        if validation.class_to_idx != dataset.class_to_idx:
            raise ValueError("Validation and evaluation class mappings differ")
    val_loader = (
        DataLoader(validation, batch_size=loader.batch_size, num_workers=num_workers)
        if validation
        else None
    )
    return evaluate_classifier(
        detector, loader, val_loader, device, run_context, model_cfg.name, split
    )


__all__ = ["EngineConfig", "build_dataloaders", "train_model", "run_inference"]
