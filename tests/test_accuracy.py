from __future__ import annotations

import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
from .support import SAMPLE_DATA  # noqa: E402

DEVICE = torch.device("cpu")
pytestmark = [pytest.mark.accuracy, pytest.mark.network]


@pytest.mark.skipif(
    not SAMPLE_DATA.exists(),
    reason="data/deepfake_dataset_sample not present; skipping accuracy smoke",
)
class TestAccuracySmoke:
    """Quick accuracy check: pretrained backbone → 2 epochs → val_acc > 60%.

    These tests use the real sample dataset.  They run on GPU if available.
    Expected wall time on a 4070: ~90 s per model.
    """

    @pytest.mark.parametrize("model_id", ["repvit_m1.dist_in1k", "efficientnet_b3"])
    def test_pretrained_model_reaches_threshold(
        self, tmp_path: Path, model_id: str
    ) -> None:
        from orchestration.orchestrator import orchestrate

        clean_id = model_id.replace(".", "_")
        config = {
            "seed": 42,
            "device": "cpu",
            "data": {
                "root": str(SAMPLE_DATA),
                "train_split": "train",
                "val_split": "val",
                "test_split": "test",
                "num_classes": 2,
                "img_size": 224,
            },
            "defaults": {
                "model": {"kind": "timm", "pretrained": True},
                "training": {
                    "epochs": 2,
                    "batch_size": 32,
                    "num_workers": 4,
                    "lr": 1e-4,
                    "weight_decay": 5e-2,
                    "warmup_epochs": 0,
                    "early_stop_patience": 2,
                },
                "inference": {"batch_size": 32, "num_workers": 4},
                "transforms": {
                    "train": {"random_resized_crop": True, "random_flip": True},
                    "eval": {"center_crop": True},
                },
            },
            "models": {
                clean_id: {
                    "model": {"id": model_id},
                    "output_dir": str(tmp_path / clean_id),
                }
            },
            "selection": [clean_id],
        }
        cfg_path = tmp_path / f"cfg_{clean_id}.json"
        with cfg_path.open("w") as fh:
            json.dump(config, fh)

        orchestrate(cfg_path, mode="training")

        runs = sorted((tmp_path / clean_id).glob("*"))
        assert runs, f"{model_id}: no run directory created"
        metrics = json.loads((runs[-1] / "logs" / "metrics.json").read_text())
        acc = metrics["best_accuracy"]
        assert acc > 0.60, (
            f"{model_id}: best_accuracy={acc:.4f} below 0.60 threshold. "
            "Check that pretrained weights loaded correctly and the dataset is valid."
        )

    def test_fastervit_import_builder_accuracy(self, tmp_path: Path) -> None:
        from orchestration.orchestrator import orchestrate

        config = {
            "seed": 42,
            "device": "cpu",
            "data": {
                "root": str(SAMPLE_DATA),
                "train_split": "train",
                "val_split": "val",
                "test_split": "test",
                "num_classes": 2,
                "img_size": 224,
            },
            "defaults": {
                "model": {},
                "training": {
                    "epochs": 2,
                    "batch_size": 32,
                    "num_workers": 4,
                    "lr": 1e-4,
                    "weight_decay": 5e-2,
                    "warmup_epochs": 0,
                },
                "inference": {"batch_size": 32, "num_workers": 4},
                "transforms": {
                    "train": {"random_resized_crop": True, "random_flip": True},
                    "eval": {"center_crop": True},
                },
            },
            "models": {
                "faster_vit_2_224": {
                    "model": {
                        "kind": "import",
                        "builder": "orchestration.model_registry:build_fastervit",
                        "kwargs": {
                            "model_name": "faster_vit_2_224",
                            "pretrained": True,
                        },
                    },
                    "output_dir": str(tmp_path / "faster_vit_2_224"),
                }
            },
            "selection": ["faster_vit_2_224"],
        }
        cfg_path = tmp_path / "cfg_fastervit.json"
        with cfg_path.open("w") as fh:
            json.dump(config, fh)

        orchestrate(cfg_path, mode="training")

        runs = sorted((tmp_path / "faster_vit_2_224").glob("*"))
        assert runs
        metrics = json.loads((runs[-1] / "logs" / "metrics.json").read_text())
        assert metrics["best_accuracy"] > 0.60
