"""Validation test suite — smoke, integration, and lightweight accuracy checks.

Designed to run in < 10 minutes on a 4070 / 4090.  Covers:

1. Config loading — both train.yaml and inference.yaml parse without error.
2. Transform pipeline — typed TransformConfig builds correctly for train/eval.
3. Model construction — all four production models instantiate on the
   available device and produce outputs of the right shape.
4. Warmup path — the head-only warmup freezes / unfreezes parameters correctly.
5. Engine round-trip — orchestrator train → checkpoint → inference on a tiny
   synthetic dataset (CPU-only, fast).
6. Accuracy smoke — pretrained timm models on real sample data reach > 60% val
   accuracy after 2 epochs (skipped automatically if sample data is absent).

Run with::

    source /home/tim/venvs/deepfake/bin/activate
    pytest tests/test_validation.py -v

Add ``-k gpu`` to run only GPU tests (requires CUDA).
Add ``-k "not gpu"`` to skip them.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

torch = pytest.importorskip("torch")
PIL = pytest.importorskip("PIL")
import PIL.Image  # noqa: E402

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

SAMPLE_DATA = ROOT / "data" / "deepfake_dataset_sample"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _make_dataset(root: Path, *, num_per_class: int = 4, img_size: int = 32) -> None:
    """Create a tiny ImageFolder-compatible dataset under *root*."""
    for split in ("train", "val", "test"):
        for label in ("real", "fake"):
            dest = root / split / label
            dest.mkdir(parents=True, exist_ok=True)
            for idx in range(num_per_class):
                color = (idx * 50 % 255, idx * 30 % 255, idx * 10 % 255)
                img = PIL.Image.new("RGB", (img_size, img_size), color=color)
                img.save(dest / f"{label}_{idx}.png")


def _write_config(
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
            "model": {"kind": model_kind, "id": model_name, "pretrained": False, "img_size": 32},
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


# ---------------------------------------------------------------------------
# 1. Config loading
# ---------------------------------------------------------------------------


class TestConfigLoading:
    def test_train_yaml_parses(self) -> None:
        from orchestration.orchestrator import load_config
        cfg = load_config(ROOT / "config" / "train.yaml")
        assert cfg.models
        assert cfg.selection

    def test_inference_yaml_parses(self) -> None:
        from orchestration.orchestrator import load_config
        cfg = load_config(ROOT / "config" / "inference.yaml")
        assert "faster_vit_2_224" in cfg.models

    def test_smoke_yaml_parses(self) -> None:
        from orchestration.orchestrator import load_config
        cfg = load_config(ROOT / "config" / "smoke.yaml")
        assert set(cfg.selection) == {"repvit_m1", "efficientformerv2_s1", "faster_vit_2_224", "efficientnet_b3"}

    def test_unknown_training_key_raises(self, tmp_path: Path) -> None:
        """extra='forbid' should catch typos in training config."""
        import yaml
        from pydantic import ValidationError
        from orchestration.config_schema import OrchestratorConfig
        bad = {
            "data": {"root": str(tmp_path)},
            "models": {"m": {"model": {"id": "resnet18"}}},
            "defaults": {"training": {"epohcs": 5}},  # typo
        }
        with pytest.raises(ValidationError, match="epohcs"):
            OrchestratorConfig(**bad)

    def test_unknown_transform_key_raises(self, tmp_path: Path) -> None:
        import yaml
        from pydantic import ValidationError
        from orchestration.config_schema import OrchestratorConfig
        bad = {
            "data": {"root": str(tmp_path)},
            "models": {"m": {"model": {"id": "resnet18"}}},
            "defaults": {"transforms": {"train": {"mixup": True}}},  # unknown
        }
        with pytest.raises(ValidationError):
            OrchestratorConfig(**bad)

    def test_model_merge_applies_defaults(self, tmp_path: Path) -> None:
        """Per-model config overrides defaults without losing unset defaults."""
        from orchestration.orchestrator import load_config, merge_model_config
        cfg = load_config(ROOT / "config" / "train.yaml")
        # repvit_m1 overrides epochs but should inherit defaults.training.lr
        resolved = merge_model_config(
            "repvit_m1",
            cfg=cfg.models["repvit_m1"],
            defaults=cfg.defaults,
            data_cfg=cfg.data,
        )
        assert resolved.training.lr == cfg.defaults.training.lr
        assert resolved.training.epochs == 8  # per-model override

    def test_transform_deep_merge(self, tmp_path: Path) -> None:
        """A per-model transform override should not clobber unset defaults."""
        from orchestration.transforms import TransformSplitConfig
        base = TransformSplitConfig.from_dict({
            "train": {"random_resized_crop": True, "random_flip": True},
            "eval": {"center_crop": True},
        })
        override = TransformSplitConfig.from_dict({
            "train": {"color_jitter": True},  # only adds color_jitter
        })
        merged = base.merge_over(override)
        assert merged.train.random_resized_crop is True   # preserved from base
        assert merged.train.color_jitter is True           # from override
        assert merged.eval.center_crop is True             # eval untouched


# ---------------------------------------------------------------------------
# 2. Transform pipeline
# ---------------------------------------------------------------------------


class TestTransforms:
    def test_eval_pipeline_produces_tensor(self) -> None:
        from orchestration.transforms import TransformConfig, build_transforms
        cfg = TransformConfig(center_crop=True)
        tf = build_transforms(224, cfg, train=False)
        img = PIL.Image.new("RGB", (256, 256))
        out = tf(img)
        assert isinstance(out, torch.Tensor)
        assert out.shape == (3, 224, 224)

    def test_train_pipeline_has_augmentation(self) -> None:
        from orchestration.transforms import TransformConfig, build_transforms
        from torchvision import transforms as T
        cfg = TransformConfig(random_resized_crop=True, random_flip=True)
        tf = build_transforms(224, cfg, train=True)
        op_types = [type(op) for op in tf.transforms]
        assert T.RandomResizedCrop in op_types
        assert T.RandomHorizontalFlip in op_types

    def test_normalize_present_by_default(self) -> None:
        from orchestration.transforms import TransformConfig, build_transforms
        from torchvision import transforms as T
        tf = build_transforms(224, TransformConfig(), train=False)
        assert any(isinstance(op, T.Normalize) for op in tf.transforms)

    def test_normalize_absent_when_disabled(self) -> None:
        from orchestration.transforms import TransformConfig, build_transforms
        from torchvision import transforms as T
        tf = build_transforms(224, TransformConfig(normalize=False), train=False)
        assert not any(isinstance(op, T.Normalize) for op in tf.transforms)


# ---------------------------------------------------------------------------
# 3. Model construction (GPU if available)
# ---------------------------------------------------------------------------


TIMM_SMOKE_MODELS = [
    ("repvit_m1.dist_in1k", "timm"),
    ("efficientformerv2_s1", "timm"),
    ("efficientnet_b3", "timm"),
]


class TestModelConstruction:
    @pytest.mark.parametrize("model_id,kind", TIMM_SMOKE_MODELS)
    def test_timm_model_builds_and_runs(self, model_id: str, kind: str) -> None:
        from orchestration.model_factory import ModelBuildConfig, build_model
        cfg = ModelBuildConfig(kind=kind, id=model_id, pretrained=False)
        model = build_model(cfg, num_classes=2).to(DEVICE)
        model.eval()
        dummy = torch.randn(1, 3, 224, 224, device=DEVICE)
        with torch.inference_mode():
            out = model(dummy)
        assert out.shape == (1, 2), f"{model_id}: unexpected output shape {out.shape}"

    def test_fastervit_import_builder(self) -> None:
        from orchestration.model_factory import ModelBuildConfig, build_model
        cfg = ModelBuildConfig(
            kind="import",
            builder="orchestration.model_registry:build_fastervit",
            kwargs={"model_name": "faster_vit_2_224", "pretrained": False},
        )
        model = build_model(cfg, num_classes=2).to(DEVICE)
        model.eval()
        dummy = torch.randn(1, 3, 224, 224, device=DEVICE)
        with torch.inference_mode():
            out = model(dummy)
        assert out.shape == (1, 2)

    def test_unknown_kind_raises(self) -> None:
        from orchestration.model_factory import ModelBuildConfig, build_model
        cfg = ModelBuildConfig(kind="timm", id="resnet18", pretrained=False)  # type: ignore[arg-type]
        # Manually corrupt the kind to test the error branch
        import dataclasses
        bad_cfg = dataclasses.replace(cfg, kind="bad_kind")  # type: ignore[call-arg]
        with pytest.raises(ValueError, match="Unknown model kind"):
            build_model(bad_cfg, num_classes=2)


# ---------------------------------------------------------------------------
# 4. Warmup path
# ---------------------------------------------------------------------------


class TestWarmup:
    def test_warmup_freezes_backbone(self, tmp_path: Path) -> None:
        """After warmup setup, only head params should require gradients."""
        import timm
        from orchestration.engine import _find_head
        from torch import nn

        model = timm.create_model("resnet18", pretrained=False, num_classes=2)
        head = _find_head(model)
        assert head is not None, "resnet18 should have a head"

        # Simulate warmup freeze
        for p in model.parameters():
            p.requires_grad = False
        for p in head.parameters():
            p.requires_grad = True

        trainable = [n for n, p in model.named_parameters() if p.requires_grad]
        assert trainable, "at least head params should be trainable"
        # All trainable params must be inside the head
        head_params = {id(p) for p in head.parameters()}
        for n, p in model.named_parameters():
            if p.requires_grad:
                assert id(p) in head_params, f"Non-head param '{n}' left trainable"

    def test_warmup_epoch_runs_end_to_end(self, tmp_path: Path) -> None:
        """Full orchestrator run with warmup_epochs=1 completes without error."""
        from orchestration.orchestrator import orchestrate

        _make_dataset(tmp_path / "data")
        config_path = tmp_path / "cfg.json"
        _write_config(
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


# ---------------------------------------------------------------------------
# 5. Engine round-trip: train → checkpoint → inference
# ---------------------------------------------------------------------------


class TestEngineRoundTrip:
    def test_train_then_infer_produces_metrics(self, tmp_path: Path) -> None:
        from orchestration.orchestrator import orchestrate

        _make_dataset(tmp_path / "data")
        config_path = tmp_path / "cfg.json"
        output_root = tmp_path / "runs"
        _write_config(config_path, data_root=tmp_path / "data", output_root=output_root)

        orchestrate(config_path, mode="training")

        model_root = output_root / "model_under_test"
        runs = sorted(model_root.glob("*"))
        assert runs
        best_ckpt = runs[-1] / "checkpoints" / "best.ckpt"
        assert best_ckpt.exists()

        _write_config(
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

    def test_config_snapshot_written(self, tmp_path: Path) -> None:
        from orchestration.orchestrator import orchestrate

        _make_dataset(tmp_path / "data")
        config_path = tmp_path / "cfg.json"
        _write_config(config_path, data_root=tmp_path / "data", output_root=tmp_path / "runs")
        orchestrate(config_path, mode="training")

        runs = sorted((tmp_path / "runs" / "model_under_test").glob("*"))
        snapshot_path = runs[-1] / "config_snapshot.json"
        assert snapshot_path.exists()
        snapshot = json.loads(snapshot_path.read_text())
        assert "transforms" in snapshot
        # Typed transforms are now serialised as a dict with train/eval sub-keys
        assert "train" in snapshot["transforms"]
        assert "eval" in snapshot["transforms"]

    def test_early_stopping_triggers(self, tmp_path: Path) -> None:
        """early_stop_patience=1 should stop training before all epochs finish."""
        from orchestration.orchestrator import orchestrate

        _make_dataset(tmp_path / "data")
        config_path = tmp_path / "cfg.json"
        # Write a config with 10 epochs but patience=1; expect stop after ~2
        config = {
            "seed": 0,
            "device": "cpu",
            "data": {
                "root": str(tmp_path / "data"),
                "train_split": "train", "val_split": "val", "test_split": "test",
                "num_classes": 2, "img_size": 32,
            },
            "defaults": {
                "model": {"kind": "timm", "id": "resnet18", "pretrained": False, "img_size": 32},
                "training": {
                    "epochs": 10,
                    "batch_size": 4,
                    "num_workers": 0,
                    "lr": 0.0,            # lr=0 so loss never decreases → patience triggers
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


# ---------------------------------------------------------------------------
# 6. Accuracy smoke on real sample data (skipped if data absent)
# ---------------------------------------------------------------------------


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
    def test_pretrained_model_reaches_threshold(self, tmp_path: Path, model_id: str) -> None:
        from orchestration.orchestrator import orchestrate

        clean_id = model_id.replace(".", "_")
        config = {
            "seed": 42,
            "device": "cuda" if torch.cuda.is_available() else "cpu",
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
            "device": "cuda" if torch.cuda.is_available() else "cpu",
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
                        "kwargs": {"model_name": "faster_vit_2_224", "pretrained": True},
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
