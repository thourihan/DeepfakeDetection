"""Dataset evaluation with validation-only threshold selection and plot exports."""

from __future__ import annotations

import json
from datetime import datetime

import matplotlib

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
            probabilities.append(model(images.to(device)).softmax(dim=1).cpu())
            targets.append(labels)
    return torch.cat(probabilities).numpy(), torch.cat(targets).numpy()


def select_threshold(scores, targets):
    """Match the previous 501-point balanced-accuracy grid, including tie order."""
    thresholds = np.linspace(0, 1, 501)
    return float(
        max(thresholds, key=lambda t: balanced_accuracy_score(targets, scores >= t))
    )


def evaluate_classifier(model, loader, validation_loader, device, context, name, split):
    model.eval()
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
