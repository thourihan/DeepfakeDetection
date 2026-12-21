"""Regressions from the final external review: spawned workers and config inheritance."""

from __future__ import annotations

import pickle
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
torch = pytest.importorskip("torch")


@pytest.mark.parametrize("train", [False, True])
def test_transforms_work_with_spawned_workers(tmp_path, train):
    from PIL import Image
    from torchvision.datasets import ImageFolder

    from orchestration.transforms import TransformSplitConfig, build_transforms

    for label in ("fake", "real"):
        dest = tmp_path / label
        dest.mkdir()
        Image.new("L", (48, 48), 120).save(dest / "gray.png")
    split = TransformSplitConfig()
    transform = build_transforms(32, split.train if train else split.eval, train=train)
    pickle.dumps(transform)
    dataset = ImageFolder(tmp_path, transform=transform)
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=2, num_workers=1, multiprocessing_context="spawn"
    )
    batches = list(loader)
    assert batches[0][0].shape == (2, 3, 32, 32)
    assert torch.isfinite(batches[0][0]).all()


@pytest.mark.parametrize("overridden", ["train", "eval"])
def test_absent_transform_split_does_not_override_defaults(overridden):
    from orchestration.transforms import TransformSplitConfig

    base = TransformSplitConfig.from_dict(
        {
            "train": {
                "random_resized_crop": False,
                "random_flip": False,
                "center_crop": True,
            },
            "eval": {"random_flip": True, "center_crop": False},
        }
    )
    override = TransformSplitConfig.from_dict({overridden: {"color_jitter": True}})
    merged = base.merge_over(override)
    untouched = "eval" if overridden == "train" else "train"
    assert getattr(merged, untouched) == getattr(base, untouched)
    assert getattr(merged, overridden).color_jitter is True
    assert (
        getattr(merged, overridden).random_flip == getattr(base, overridden).random_flip
    )
    assert base.merge_over(TransformSplitConfig()) == base


@pytest.mark.parametrize(
    "model",
    [
        {},
        {"kwargs": {"model_name": "resnet18", "pretrained": False}},
        {"kind": "timm", "id": "resnet18", "kwargs": {}},
    ],
)
def test_import_model_kind_is_inherited_unless_explicitly_overridden(model):
    from orchestration.config_schema import OrchestratorConfig
    from orchestration.model_factory import build_model
    from orchestration.orchestrator import merge_model_config

    cfg = OrchestratorConfig.model_validate(
        {
            "data": {"root": "unused"},
            "defaults": {
                "model": {
                    "kind": "import",
                    "builder": "orchestration.model_registry:build_timm",
                    "kwargs": {"model_name": "resnet18", "pretrained": False},
                }
            },
            "models": {"test": {"model": model}},
        }
    )
    resolved = merge_model_config(
        "test", cfg=cfg.models["test"], defaults=cfg.defaults, data_cfg=cfg.data
    )
    assert resolved.model.kind == model.get("kind", "import")
    assert build_model(resolved.model, 2).get_classifier().out_features == 2
