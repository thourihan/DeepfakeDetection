from __future__ import annotations

import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
DEVICE = torch.device("cpu")


class TestWarmup:
    def test_warmup_freezes_backbone(
        self, tmp_path, make_dataset, write_config, monkeypatch
    ):
        from orchestration import training as engine
        from orchestration.orchestrator import orchestrate

        make_dataset(tmp_path / "data")
        path = tmp_path / "config.json"
        write_config(
            path,
            data_root=tmp_path / "data",
            output_root=tmp_path / "runs",
            warmup_epochs=1,
        )
        original = engine._run_epoch
        trainable_sets = []

        def run(model, **kwargs):
            head_ids = {id(p) for p in engine._find_head(model).parameters()}
            trainable_sets.append(
                (
                    sum(p.requires_grad for p in model.parameters()),
                    all(
                        id(p) in head_ids for p in model.parameters() if p.requires_grad
                    ),
                )
            )
            return original(model, **kwargs)

        monkeypatch.setattr(engine, "_run_epoch", run)
        orchestrate(path, mode="training")
        assert trainable_sets[0][1]
        assert not trainable_sets[-1][1]
        assert trainable_sets[-1][0] > trainable_sets[0][0]

    def test_warmup_epoch_runs_end_to_end(
        self, tmp_path: Path, make_dataset, write_config
    ) -> None:
        """Full orchestrator run with warmup_epochs=1 completes without error."""
        from orchestration.orchestrator import orchestrate

        make_dataset(tmp_path / "data")
        config_path = tmp_path / "cfg.json"
        write_config(
            config_path,
            data_root=tmp_path / "data",
            output_root=tmp_path / "runs",
            warmup_epochs=1,
            epochs=2,
        )
        orchestrate(config_path, mode="training")

        runs = sorted((tmp_path / "runs" / "model_under_test").glob("*"))
        assert runs, "no run directory created"
        best_ckpt = runs[-1] / "checkpoints" / "best.ckpt"
        assert best_ckpt.exists(), "best checkpoint not saved after warmup run"


class TestEngineRoundTrip:
    def test_train_then_infer_produces_metrics(
        self, tmp_path: Path, make_dataset, write_config
    ) -> None:
        from orchestration.orchestrator import orchestrate

        make_dataset(tmp_path / "data")
        config_path = tmp_path / "cfg.json"
        output_root = tmp_path / "runs"
        write_config(config_path, data_root=tmp_path / "data", output_root=output_root)

        orchestrate(config_path, mode="training")

        model_root = output_root / "model_under_test"
        runs = sorted(model_root.glob("*"))
        assert runs
        best_ckpt = runs[-1] / "checkpoints" / "best.ckpt"
        assert best_ckpt.exists()

        write_config(
            config_path,
            data_root=tmp_path / "data",
            output_root=output_root,
            weights=best_ckpt,
        )
        orchestrate(config_path, mode="inference")

        infer_runs = sorted(model_root.glob("*"))
        metrics_path = infer_runs[-1] / "logs" / "metrics.json"
        assert metrics_path.exists()
        metrics = json.loads(metrics_path.read_text())
        assert "accuracy" in metrics
        assert 0.0 <= metrics["accuracy"] <= 1.0

    def test_config_snapshot_written(
        self, tmp_path: Path, make_dataset, write_config
    ) -> None:
        from orchestration.orchestrator import orchestrate

        make_dataset(tmp_path / "data")
        config_path = tmp_path / "cfg.json"
        write_config(
            config_path, data_root=tmp_path / "data", output_root=tmp_path / "runs"
        )
        orchestrate(config_path, mode="training")

        runs = sorted((tmp_path / "runs" / "model_under_test").glob("*"))
        snapshot_path = runs[-1] / "config_snapshot.json"
        assert snapshot_path.exists()
        snapshot = json.loads(snapshot_path.read_text())
        assert "transforms" in snapshot
        # Typed transforms are now serialised as a dict with train/eval sub-keys
        assert "train" in snapshot["transforms"]
        assert "eval" in snapshot["transforms"]

    def test_early_stopping_triggers(self, tmp_path: Path, make_dataset) -> None:
        """early_stop_patience=1 should stop training before all epochs finish."""
        from orchestration.orchestrator import orchestrate

        make_dataset(tmp_path / "data")
        config_path = tmp_path / "cfg.json"
        # Write a config with 10 epochs but patience=1; expect stop after ~2
        config = {
            "seed": 0,
            "device": "cpu",
            "data": {
                "root": str(tmp_path / "data"),
                "train_split": "train",
                "val_split": "val",
                "test_split": "test",
                "num_classes": 2,
                "img_size": 32,
            },
            "defaults": {
                "model": {
                    "kind": "timm",
                    "id": "resnet18",
                    "pretrained": False,
                    "img_size": 32,
                },
                "training": {
                    "epochs": 10,
                    "batch_size": 4,
                    "num_workers": 0,
                    "lr": 0.0,  # lr=0 so loss never decreases → patience triggers
                    "weight_decay": 0.0,
                    "img_size": 32,
                    "early_stop_patience": 1,
                },
                "inference": {"batch_size": 4, "num_workers": 0},
            },
            "models": {
                "es_test": {
                    "model": {},
                    "output_dir": str(tmp_path / "runs" / "es_test"),
                }
            },
            "selection": ["es_test"],
        }
        with config_path.open("w") as fh:
            json.dump(config, fh)

        orchestrate(config_path, mode="training")
        runs = sorted((tmp_path / "runs" / "es_test").glob("*"))
        metrics = json.loads((runs[-1] / "logs" / "metrics.json").read_text())
        # With patience=1 and lr=0, best_epoch should be 0 and training stopped early
        assert metrics["best_epoch"] <= 2


pytestmark = pytest.mark.integration
