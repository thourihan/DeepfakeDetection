"""Integration test exercising orchestrator training and inference."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

# Ensure repository root is importable when tests run from nested paths.

torch = pytest.importorskip("torch")
pytest.importorskip("PIL")

from orchestration.orchestrator import orchestrate  # noqa: E402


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

    orchestrate(config_path, mode="training")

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
    orchestrate(config_path, mode="inference")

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
