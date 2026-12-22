"""Dataset evaluation with validation-only threshold selection and plot exports."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import matplotlib
from torch.utils.data import DataLoader
from torchvision import datasets

from deepfake_detection.images import open_rgb
from deepfake_detection.settings import DataConfig, DetectorSettings

from .runtime import RunContext, require_num_classes, require_weights_path
from .transforms import build_transforms

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    balanced_accuracy_score,
    confusion_matrix,
    roc_auc_score,
)


def collect_predictions(model, loader, device):
    probabilities, targets = [], []
    with torch.inference_mode():
        for images, labels in loader:
            probabilities.append(model.probabilities(images).cpu())
            targets.append(labels)
    return torch.cat(probabilities).numpy(), torch.cat(targets).numpy()


def select_threshold(scores, targets):
    """Match the previous 501-point balanced-accuracy grid, including tie order."""
    thresholds = np.linspace(0, 1, 501)
    return float(
        max(thresholds, key=lambda t: balanced_accuracy_score(targets, scores >= t))
    )


def evaluate_classifier(model, loader, validation_loader, device, context, name, split):
    threshold = 0.5
    if validation_loader is not None:
        val_probs, val_targets = collect_predictions(model, validation_loader, device)
        threshold = select_threshold(val_probs[:, 1], val_targets)
    probs, targets = collect_predictions(model, loader, device)
    binary = probs.shape[1] == 2
    predictions = (
        (probs[:, 1] >= threshold).astype(int) if binary else probs.argmax(axis=1)
    )
    labels = list(range(probs.shape[1]))
    cm = confusion_matrix(targets, predictions, labels=labels)
    metrics = {
        "model": name,
        "split": split,
        "accuracy": float(np.mean(predictions == targets)),
        "confusion_matrix": cm.tolist(),
        "timestamp": datetime.now().isoformat(),
    }
    if binary:
        metrics["threshold"] = threshold
    if np.unique(targets).size > 1:
        metrics["roc_auc"] = float(
            roc_auc_score(targets, probs[:, 1])
            if binary
            else roc_auc_score(targets, probs, multi_class="ovr")
        )
    fig, ax = plt.subplots()
    try:
        ConfusionMatrixDisplay(cm, display_labels=loader.dataset.classes).plot(ax=ax)
        fig.savefig(context.plots_dir / "confusion_matrix.png", bbox_inches="tight")
    finally:
        plt.close(fig)
    if binary and np.unique(targets).size > 1:
        fig, ax = plt.subplots()
        try:
            RocCurveDisplay.from_predictions(targets, probs[:, 1], ax=ax)
            fig.savefig(context.plots_dir / "roc_curve.png", bbox_inches="tight")
        finally:
            plt.close(fig)
    with (context.logs_dir / "metrics.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(metrics) + "\n")
    return metrics


def evaluate_model(
    *,
    run_context: RunContext,
    data_cfg: DataConfig,
    model_cfg: DetectorSettings,
    weights_path: Path | None,
) -> dict:
    weights_path = require_weights_path(weights_path)
    device = run_context.device
    eval_tf = build_transforms(
        model_cfg.image_size, model_cfg.preprocessing, train=False
    )

    split = model_cfg.split
    dataset = datasets.ImageFolder(
        Path(data_cfg.root) / split, transform=eval_tf, loader=open_rgb
    )
    require_num_classes(dataset, model_cfg.num_classes, split=split)
    if len(dataset) == 0:
        raise FileNotFoundError(f"No images found under {dataset.root}")

    num_workers = model_cfg.num_workers
    loader = DataLoader(
        dataset,
        batch_size=model_cfg.batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=num_workers > 0,
    )

    from deepfake_detection.detector import load_detector

    detector = load_detector(
        model_cfg,
        weights=weights_path,
        device=device,
    )
    labels = detector.labels
    expected_mapping = {label: index for index, label in labels.items()}
    if dataset.class_to_idx != expected_mapping:
        raise ValueError(
            "Evaluation class mapping disagrees with checkpoint/configured labels"
        )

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
