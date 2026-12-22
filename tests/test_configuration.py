from __future__ import annotations

from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
from .support import ROOT  # noqa: E402

DEVICE = torch.device("cpu")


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
        assert set(cfg.selection) == {
            "repvit_m1",
            "efficientformerv2_s1",
            "faster_vit_2_224",
            "efficientnet_b3",
        }

    def test_unknown_training_key_raises(self, tmp_path: Path) -> None:
        """extra='forbid' should catch typos in training config."""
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

        base = TransformSplitConfig.from_dict(
            {
                "train": {"random_resized_crop": True, "random_flip": True},
                "eval": {"center_crop": True},
            }
        )
        override = TransformSplitConfig.from_dict(
            {
                "train": {"color_jitter": True},  # only adds color_jitter
            }
        )
        merged = base.merge_over(override)
        assert merged.train.random_resized_crop is True  # preserved from base
        assert merged.train.color_jitter is True  # from override
        assert merged.eval.center_crop is True  # eval untouched
