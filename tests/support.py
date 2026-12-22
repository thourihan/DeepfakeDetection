"""Shared deterministic test factories and repository paths."""

import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SAMPLE_DATA = Path(
    os.environ.get("DEEPFAKE_SAMPLE_DATA", str(ROOT / "data/deepfake_dataset_sample"))
)


def make_dataset(root: Path, *, num_per_class: int = 4, img_size: int = 32) -> None:
    """Create a tiny ImageFolder-compatible dataset under *root*."""
    import PIL.Image

    for split in ("train", "val", "test"):
        for label in ("real", "fake"):
            dest = root / split / label
            dest.mkdir(parents=True, exist_ok=True)
            for idx in range(num_per_class):
                color = (idx * 50 % 255, idx * 30 % 255, idx * 10 % 255)
                img = PIL.Image.new("RGB", (img_size, img_size), color=color)
                img.save(dest / f"{label}_{idx}.png")


def write_config(
    path: Path,
    *,
    data_root: Path,
    output_root: Path,
    model_name: str = "resnet18",
    model_kind: str = "timm",
    epochs: int = 1,
    device: str = "cpu",
    warmup_epochs: int = 0,
    weights: Path | None = None,
) -> None:
    config = {
        "seed": 0,
        "device": device,
        "data": {
            "root": str(data_root),
            "train_split": "train",
            "val_split": "val",
            "test_split": "test",
            "num_classes": 2,
            "img_size": 32,
        },
        "defaults": {
            "model": {
                "kind": model_kind,
                "id": model_name,
                "pretrained": False,
                "img_size": 32,
            },
            "training": {
                "epochs": epochs,
                "batch_size": 4,
                "num_workers": 0,
                "lr": 1e-3,
                "weight_decay": 0.0,
                "img_size": 32,
                "warmup_epochs": warmup_epochs,
            },
            "inference": {"batch_size": 4, "num_workers": 0},
            "transforms": {
                "train": {"random_resized_crop": False, "random_flip": True},
                "eval": {"center_crop": False},
            },
        },
        "models": {
            "model_under_test": {
                "model": {},
                "output_dir": str(output_root / "model_under_test"),
                **({"inference": {"weights": str(weights)}} if weights else {}),
            }
        },
        "selection": ["model_under_test"],
    }
    with path.open("w", encoding="utf-8") as fh:
        json.dump(config, fh)


def run_dataset(config_path, *, mode):
    from deepfake_detection.cli import main

    main(["train" if mode == "training" else "evaluate", "--config", str(config_path)])
