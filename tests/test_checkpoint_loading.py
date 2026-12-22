"""Regression coverage for required weights and released checkpoint compatibility."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from .support import ROOT  # noqa: E402

torch = pytest.importorskip("torch")

from orchestration.runtime import (  # noqa: E402
    load_inference_weights,
    require_weights_path,
)


@pytest.mark.parametrize("wrapper", [None, "model", "state_dict"])
def test_load_raw_and_wrapped_weights(tmp_path, wrapper):
    source = torch.nn.Linear(3, 2)
    target = torch.nn.Linear(3, 2)
    state = source.state_dict()
    path = tmp_path / "weights.pth"
    torch.save({wrapper: state} if wrapper else state, path)
    load_inference_weights(target, path)
    for name, value in source.state_dict().items():
        torch.testing.assert_close(target.state_dict()[name], value)


def test_missing_path_is_rejected():
    with pytest.raises(ValueError, match="requires trained weights"):
        require_weights_path(None)


def test_missing_file_is_rejected(tmp_path):
    with pytest.raises(FileNotFoundError, match="Download the matching checkpoint"):
        require_weights_path(tmp_path / "missing.pth")


@pytest.mark.parametrize(
    "problem", ["missing_key", "unexpected_key", "wrong_classes", "empty"]
)
def test_incompatible_checkpoint_is_rejected(tmp_path, problem):
    model = torch.nn.Linear(3, 2)
    state = model.state_dict()
    if problem == "missing_key":
        state.pop("bias")
    elif problem == "unexpected_key":
        state["unrelated.weight"] = torch.zeros(1)
    elif problem == "wrong_classes":
        state = torch.nn.Linear(3, 4).state_dict()
    else:
        state = {}
    path = tmp_path / "bad.pth"
    torch.save(state, path)
    with pytest.raises(ValueError, match="incompatible|nonempty"):
        load_inference_weights(model, path)


def test_cli_requires_weights_before_dataset_access(tmp_path):
    from orchestration.orchestrator import orchestrate

    config = {
        "device": "cpu",
        "data": {"root": str(tmp_path / "absent_data")},
        "models": {
            "test": {"model": {"id": "resnet18"}, "output_dir": str(tmp_path / "runs")}
        },
    }
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="requires trained weights"):
        orchestrate(path, mode="inference")


def test_ui_requires_weights_before_model_build(tmp_path, monkeypatch):
    import web_ui

    config = {
        "device": "cpu",
        "data": {"root": str(tmp_path)},
        "models": {"test": {"model": {"id": "resnet18"}}},
    }
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))

    def unexpected_build(*args, **kwargs):
        pytest.fail("Model was built without trained weights")

    monkeypatch.setattr("deepfake_detection.detector.build_model", unexpected_build)
    with pytest.raises(ValueError, match="requires trained weights"):
        web_ui.initialize_from_config(path)


def test_default_selection_only_uses_released_models():
    from orchestration.orchestrator import load_config

    cfg = load_config(ROOT / "config/inference.yaml")
    assert cfg.selection == ["efficientformerv2_s1"]
    assert set(cfg.models) == {
        "efficientformerv2_s1",
        "faster_vit_2_224",
        "efficientnet_b3",
    }


@pytest.mark.parametrize(
    "name", ["efficientformerv2_s1", "efficientnet_b3", "faster_vit_2_224"]
)
@pytest.mark.artifact
def test_released_checkpoint_loads_and_predicts(name, release_config):
    from PIL import Image

    from orchestration.model_factory import build_model
    from orchestration.orchestrator import load_config, merge_model_config
    from orchestration.transforms import build_transforms

    cfg = load_config(release_config)
    resolved = merge_model_config(
        name, cfg=cfg.models[name], defaults=cfg.defaults, data_cfg=cfg.data
    )
    path = ROOT / resolved.inference.weights
    if not path.is_file():
        pytest.skip(
            "Download v0.3.0 release weights to exercise artifact compatibility"
        )
    model = build_model(resolved.model, resolved.num_classes)
    load_inference_weights(model, path)
    model.eval()
    transform = build_transforms(
        resolved.inference.img_size, resolved.transforms.eval, train=False
    )
    with Image.open(ROOT / "docs/images/donald-trump-real.jpg") as image:
        batch = transform(image).unsqueeze(0)
    with torch.inference_mode():
        logits = model(batch)
    assert logits.shape == (1, 2)
    assert torch.isfinite(logits).all()


@pytest.mark.artifact
def test_ui_loads_released_default_and_generates_gradcam(
    tmp_path, monkeypatch, release_config
):
    import web_ui
    from orchestration.config import load_config

    weights_path = Path(
        load_config(release_config).models["efficientformerv2_s1"].inference.weights
    )
    if not weights_path.is_file():
        pytest.skip("Download v0.3.0 release weights to exercise Grad-CAM")
    monkeypatch.chdir(ROOT)
    monkeypatch.setattr(web_ui, "EXPORT_DIR", tmp_path)
    web_ui.initialize_from_config(release_config)
    from PIL import Image

    with Image.open(ROOT / "docs/images/donald-trump-real.jpg") as image:
        overlay, summary = web_ui.predict_and_visualize(image.convert("RGB"))
    assert overlay.ndim == 3 and overlay.shape[-1] == 3
    assert "efficientformerv2_s1" in summary
    assert list(tmp_path.glob("prediction_*.png"))
