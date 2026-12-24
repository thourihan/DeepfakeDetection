"""Regression coverage for required weights and released checkpoint compatibility."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from .support import ROOT  # noqa: E402

torch = pytest.importorskip("torch")

from deepfake_detection.runtime import (  # noqa: E402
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
    from .support import run_dataset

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
        run_dataset(path, mode="inference")


def test_ui_requires_weights_before_model_build(tmp_path, monkeypatch):
    from io import BytesIO

    from fastapi.testclient import TestClient
    from PIL import Image

    from deepfake_detection.studio import create_app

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
    image = BytesIO()
    Image.new("RGB", (32, 32)).save(image, format="PNG")
    with TestClient(create_app(path), base_url="http://localhost") as client:
        response = client.post(
            "/api/analyze?model=test",
            content=image.getvalue(),
            headers={"Content-Type": "image/png", "X-Studio-Request": "1"},
        )
        assert response.status_code == 503
        assert "configured weights" in response.json()["detail"]


def test_default_selection_only_uses_released_models():
    from deepfake_detection.settings import load_config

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

    from deepfake_detection.catalog import build_model
    from deepfake_detection.settings import load_config
    from deepfake_detection.transforms import build_transforms

    cfg = load_config(release_config)
    resolved = cfg.models[name]
    path = ROOT / resolved.weights
    if not path.is_file():
        pytest.skip(
            "Download v0.3.0 release weights to exercise artifact compatibility"
        )
    model = build_model(resolved)
    load_inference_weights(model, path)
    model.eval()
    transform = build_transforms(
        resolved.image_size, resolved.preprocessing, train=False
    )
    with Image.open(ROOT / "samples/real/neil_armstrong.jpg") as image:
        batch = transform(image).unsqueeze(0)
    with torch.inference_mode():
        logits = model(batch)
    assert logits.shape == (1, 2)
    assert torch.isfinite(logits).all()


@pytest.mark.artifact
@pytest.mark.parametrize(
    "name", ["efficientformerv2_s1", "efficientnet_b3", "faster_vit_2_224"]
)
def test_ui_loads_released_models_and_generates_gradcam(name, release_config):
    import base64
    from io import BytesIO

    from fastapi.testclient import TestClient
    from PIL import Image

    from deepfake_detection.settings import load_config
    from deepfake_detection.studio import create_app

    weights_path = Path(load_config(release_config).models[name].weights)
    if not weights_path.is_file():
        pytest.skip("Download v0.3.0 release weights to exercise Grad-CAM")
    with TestClient(create_app(release_config), base_url="http://localhost") as client:
        response = client.post(
            f"/api/analyze?model={name}",
            content=(ROOT / "samples/real/neil_armstrong.jpg").read_bytes(),
            headers={"Content-Type": "image/jpeg", "X-Studio-Request": "1"},
        )
        assert response.status_code == 200
        result = response.json()
        assert result["effective_device"] == "cpu"
        assert result["predictions"][0]["model_name"] == name
        comparison = Image.open(
            BytesIO(base64.b64decode(result["comparison"].split(",")[1]))
        )
        assert comparison.mode == "RGB"
        assert comparison.width > 0 and comparison.height > 0
