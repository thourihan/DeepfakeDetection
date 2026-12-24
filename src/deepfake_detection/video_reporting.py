"""Video-level reporting for the small GenVidBench protocol."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, roc_auc_score
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder

from .detector import load_detector
from .evaluation import collect_predictions, select_threshold
from .images import open_rgb


def video_scores(probabilities, filenames, rows, fake_index):
    """Average frame probabilities within each video; never mix labels or splits."""
    lookup = dict(zip(filenames, probabilities[:, fake_index].tolist(), strict=True))
    return [
        {
            "video_id": row["video_id"],
            "group": row["group"],
            "generator": row["generator"],
            "label": row["label"],
            "split": row["split"],
            "frames": len(row["frames"]),
            "fake_score": float(
                np.mean([lookup[frame["path"]] for frame in row["frames"]])
            ),
        }
        for row in rows
    ]


def report_genvidbench(context, data, settings):
    root = Path(data.root)
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    best = context.checkpoints_dir / "best.ckpt"
    detector = load_detector(settings, weights=best, device=context.device)
    mapping = {label: index for index, label in detector.labels.items()}
    if set(mapping) != {"fake", "real"}:
        raise ValueError("The video recipe requires fake/real checkpoint labels")
    predictions = {}
    for split in ("val", "test"):
        dataset = ImageFolder(
            root / split, transform=detector.transform, loader=open_rgb
        )
        if dataset.class_to_idx != mapping:
            raise ValueError("Report class mapping differs from the checkpoint")
        loader = DataLoader(
            dataset, batch_size=settings.batch_size, num_workers=settings.num_workers
        )
        probabilities, _ = collect_predictions(detector, loader, context.device)
        names = [Path(path).relative_to(root).as_posix() for path, _ in dataset.samples]
        predictions[split] = video_scores(
            probabilities,
            names,
            [row for row in manifest["videos"] if row["split"] == split],
            mapping["fake"],
        )
    validation = predictions["val"]
    threshold = select_threshold(
        np.array([row["fake_score"] for row in validation]),
        np.array([int(row["label"] == "fake") for row in validation]),
    )
    metrics = {
        "recipe": manifest["recipe"],
        "checkpoint": str(best.resolve()),
        "aggregation": "mean frame P(fake)",
        "threshold_source": "validation only",
        "threshold": threshold,
        "splits": {},
    }
    for split, rows in predictions.items():
        labels = np.array([row["label"] == "fake" for row in rows], dtype=int)
        scores = np.array([row["fake_score"] for row in rows])
        classes = (scores >= threshold).astype(int)
        metrics["splits"][split] = {
            "videos": len(rows),
            "roc_auc": float(roc_auc_score(labels, scores)),
            "accuracy": float(np.mean(classes == labels)),
            "balanced_accuracy": float(balanced_accuracy_score(labels, classes)),
            "confusion_matrix_real_fake": confusion_matrix(
                labels, classes, labels=[0, 1]
            ).tolist(),
            "generators": sorted({row["generator"] for row in rows}),
        }
    (context.logs_dir / "video_metrics.json").write_text(json.dumps(metrics, indent=2))
    with (context.logs_dir / "video_predictions.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(validation[0]))
        writer.writeheader()
        writer.writerows([*validation, *predictions["test"]])
    (context.logs_dir / "dataset_manifest.json").write_bytes(manifest_path.read_bytes())
    import matplotlib.pyplot as plt

    history_path = context.logs_dir / "training.jsonl"
    if history_path.is_file():
        history = [json.loads(line) for line in history_path.read_text().splitlines()]
        figure, axis = plt.subplots()
        try:
            for key, label in (("train_loss", "Train"), ("val_loss", "Validation")):
                axis.plot(
                    [row["epoch"] for row in history],
                    [row[key] for row in history],
                    label=label,
                )
            axis.set(xlabel="Epoch", ylabel="Cross-entropy loss")
            axis.legend()
            figure.savefig(context.plots_dir / "loss.png", bbox_inches="tight")
        finally:
            plt.close(figure)
    prediction_config = {
        "mode": "predict",
        "device": str(context.device),
        "models": {
            settings.name: {
                "architecture": settings.architecture,
                "display_name": settings.display_name,
                "weights": str(best.resolve()),
                "image_size": settings.image_size,
                "preprocessing": settings.preprocessing.model_dump(),
            }
        },
    }
    (context.run_dir / "predict.json").write_text(
        json.dumps(prediction_config, indent=2)
    )
    print(
        json.dumps(
            {
                "video_metrics": str(context.logs_dir / "video_metrics.json"),
                "validation_auc": metrics["splits"]["val"]["roc_auc"],
                "held_out_pika_auc": metrics["splits"]["test"]["roc_auc"],
                "predict_config": str(context.run_dir / "predict.json"),
            }
        )
    )
    return metrics
