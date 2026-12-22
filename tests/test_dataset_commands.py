"""Integration test exercising orchestrator training and inference."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

# Ensure repository root is importable when tests run from nested paths.

torch = pytest.importorskip("torch")
pytest.importorskip("PIL")

from .support import run_dataset  # noqa: E402


def _latest_run_dir(model_run_root: Path) -> Path:
    runs = sorted(model_run_root.glob("*"))
    assert runs, "no run directories created"
    return runs[-1]


def test_orchestrator_train_then_infer(
    tmp_path: Path, make_dataset, write_config
) -> None:
    dataset_root = tmp_path / "dataset"
    make_dataset(dataset_root, num_per_class=2)

    config_path = tmp_path / "train_config.yaml"
    output_root = tmp_path / "runs"
    write_config(config_path, data_root=dataset_root, output_root=output_root)

    run_dataset(config_path, mode="training")

    model_root = output_root / "model_under_test"
    training_dir = _latest_run_dir(model_root)
    best_ckpt = training_dir / "checkpoints" / "best.ckpt"
    assert best_ckpt.exists(), "training did not persist a best checkpoint"
    saved = torch.load(best_ckpt, weights_only=True)
    assert saved["class_to_idx"] == {"fake": 0, "real": 1}

    # Run inference using the freshly produced checkpoint.
    write_config(
        config_path,
        data_root=dataset_root,
        output_root=output_root,
        weights=best_ckpt,
    )
    run_dataset(config_path, mode="inference")

    inference_dir = _latest_run_dir(model_root)
    metrics_path = inference_dir / "logs" / "metrics.json"
    assert metrics_path.exists(), "inference metrics were not written"
    metrics = json.loads(metrics_path.read_text())
    assert "accuracy" in metrics and 0.0 <= metrics["accuracy"] <= 1.0
    assert metrics.get("split") == "test"

    assert "threshold" in metrics and "roc_auc" in metrics
    assert len(metrics["confusion_matrix"]) == 2
    assert (inference_dir / "plots" / "confusion_matrix.png").is_file()
    assert (inference_dir / "plots" / "roc_curve.png").is_file()
    assert (inference_dir / "logs" / "metrics.jsonl").is_file()


pytestmark = pytest.mark.integration


@pytest.mark.parametrize("command", ["train", "evaluate"])
@pytest.mark.parametrize("training_field", [{}, {"training": None}])
def test_dataset_commands_without_training_block(
    tmp_path, make_dataset, monkeypatch, command, training_field
):
    from deepfake_detection.cli import main
    from deepfake_detection.settings import TrainingConfig, load_config

    def build(*args, **kwargs):
        return torch.nn.Sequential(
            torch.nn.Conv2d(3, 2, 1), torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten()
        )

    from deepfake_detection import training

    original_loaders = training.build_dataloaders

    def serial_loaders(**kwargs):
        # Check the resolved default without spawning workers for this tiny fixture.
        assert kwargs["num_workers"] == TrainingConfig().num_workers
        return original_loaders(**{**kwargs, "num_workers": 0})

    monkeypatch.setattr(training, "build_dataloaders", serial_loaders)
    monkeypatch.setattr("deepfake_detection.training.build_model", build)
    monkeypatch.setattr("deepfake_detection.detector.build_model", build)
    make_dataset(tmp_path / "data", num_per_class=2)
    weights = tmp_path / "weights.ckpt"
    torch.save(
        {"model": build().state_dict(), "class_to_idx": {"fake": 0, "real": 1}}, weights
    )
    raw = {
        "mode": "dataset",
        "device": "cpu",
        "data": {"root": str(tmp_path / "data")},
        "models": {
            "one": {
                "architecture": "timm:resnet18",
                "image_size": 32,
                "weights": str(weights),
                "num_workers": 0,
                "batch_size": 4,
                "output_dir": str(tmp_path / "runs"),
                **training_field,
            }
        },
    }
    path = tmp_path / "config.json"
    path.write_text(json.dumps(raw))
    assert load_config(path).models["one"].training == TrainingConfig()
    main([command, "--config", str(path)])
    snapshot = json.loads(
        next((tmp_path / "runs").rglob("config_snapshot.json")).read_text()
    )
    assert snapshot["training"] == TrainingConfig().model_dump()
    metrics = json.loads(next((tmp_path / "runs").rglob("metrics.json")).read_text())
    if command == "train":
        saved = torch.load(
            next((tmp_path / "runs").rglob("latest.ckpt")), weights_only=True
        )
        assert saved["epoch"] == TrainingConfig().epochs - 1
        assert "best_accuracy" in metrics
    else:
        assert "accuracy" in metrics


def test_evaluation_snapshot_accepts_absent_training_settings(tmp_path):
    from deepfake_detection.runtime import RunContext
    from deepfake_detection.settings import DataConfig, DetectorSettings

    settings = DetectorSettings(
        architecture="timm:resnet18", output_dir=tmp_path / "runs"
    )
    context = RunContext.create(
        settings, DataConfig(root="unused"), torch.device("cpu"), None
    )
    snapshot = json.loads((context.run_dir / "config_snapshot.json").read_text())
    assert snapshot["training"] is None
