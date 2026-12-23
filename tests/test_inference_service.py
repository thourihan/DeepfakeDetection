"""Public service behavior, class semantics, caching, CLI and UI integration."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from .support import ROOT  # noqa: E402

torch = pytest.importorskip("torch")


@pytest.fixture
def configured_service(tmp_path):
    from deepfake_detection.catalog import build_model
    from deepfake_detection.settings import DetectorSettings

    model = build_model(DetectorSettings(architecture="timm:resnet18"))
    weights = tmp_path / "trained.ckpt"
    # Reversed indices deliberately differ from the old fake/real convention.
    torch.save(
        {"model": model.state_dict(), "class_to_idx": {"real": 0, "fake": 1}}, weights
    )
    cfg = {
        "device": "cpu",
        "data": {"root": str(tmp_path / "absent_dataset"), "img_size": 64},
        "defaults": {"model": {"id": "resnet18", "pretrained": False}},
        "models": {
            "small": {
                "model": {},
                "inference": {"weights": str(weights), "img_size": 64},
            },
            "large": {
                "model": {},
                "display_name": "Large detector",
                "inference": {"weights": str(weights), "img_size": 96},
            },
        },
        "selection": ["small", "large"],
    }
    path = tmp_path / "config.json"
    path.write_text(json.dumps(cfg))
    return path, cfg


def test_cached_models_subsets_and_serializable_scores(configured_service, monkeypatch):
    from PIL import Image

    import deepfake_detection.service as module

    path, cfg = configured_service
    cfg["defaults"]["model"]["pretrained"] = True
    path.write_text(json.dumps(cfg))
    import deepfake_detection.detector as detector_module

    original = detector_module.build_model
    calls = []

    def build(*args, **kwargs):
        assert kwargs["pretrained"] is False
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(detector_module, "build_model", build)
    service = module.InferenceService.from_config(configured_service[0])
    image = Image.new("L", (128, 128), 80)
    first = service.predict(image, gradcam=False)
    second = service.predict(image, models=["large"], gradcam=False)
    assert len(calls) == 2
    assert service.model_names == ("small", "large")
    assert second.predictions[0] == first.predictions[1]
    for p in first.predictions:
        assert p.label == {0: "real", 1: "fake"}[p.class_index]
        assert p.heatmap is None and p.overlay is None
        assert sum(s.probability for s in p.scores) == pytest.approx(1)
        assert p.confidence == max(s.probability for s in p.scores)
    json.dumps(first.to_dict())
    for names in ([], ["missing"], ["small", "small"], "small"):
        with pytest.raises(ValueError):
            service.predict(image, models=names, gradcam=False)


def test_gradcam_mixed_sizes_no_grad_and_concurrent_requests(configured_service):
    from PIL import Image

    from deepfake_detection import InferenceService
    from deepfake_detection.visualization import render_comparison

    service = InferenceService.from_config(configured_service[0])
    image = Image.new("RGB", (128, 128), "red")
    expected = service.predict(image, gradcam=False)
    with torch.inference_mode():
        result = service.predict(image)
    assert [p.confidence for p in result.predictions] == pytest.approx(
        [p.confidence for p in expected.predictions]
    )
    assert result.predictions[0].heatmap.shape == (64, 64)
    assert result.predictions[1].overlay.shape == (96, 96, 3)
    assert render_comparison(result).shape == (192, 384, 3)
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(
            pool.map(lambda _: service.predict(image, models=["small"]), range(2))
        )
    assert results[0].predictions[0].confidence == pytest.approx(
        results[1].predictions[0].confidence
    )
    # Hooks are released after each CAM; subsequent classification is unchanged.
    assert service.predict(image, gradcam=False).to_dict() == expected.to_dict()


def test_model_selection_paths_and_streaming(configured_service, tmp_path):
    from PIL import Image

    from deepfake_detection import InferenceService

    service = InferenceService.from_config(configured_service[0], models=["large"])
    image = tmp_path / "gray.png"
    Image.new("L", (128, 128), 100).save(image)
    results = list(service.predict_many([image, image], gradcam=False))
    assert len(results) == 2
    assert results[0].source == str(image)
    assert [p.model_name for p in results[0].predictions] == ["large"]
    with pytest.raises(TypeError):
        service.predict(None)
    with pytest.raises(TypeError):
        list(service.predict_many(str(image)))
    with pytest.raises(ValueError):
        InferenceService.from_config(configured_service[0], models=[])


def test_missing_and_conflicting_labels(configured_service, tmp_path):
    from deepfake_detection import InferenceService

    path, cfg = configured_service
    cfg["data"]["class_labels"] = {"0": "fake", "1": "real"}
    path.write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match="conflicts"):
        InferenceService.from_config(path)
    checkpoint = torch.load(
        cfg["models"]["small"]["inference"]["weights"], weights_only=True
    )
    raw = tmp_path / "raw.pth"
    torch.save(checkpoint["model"], raw)
    cfg["selection"] = ["small"]
    cfg["models"]["small"]["inference"]["weights"] = str(raw)
    del cfg["data"]["class_labels"]
    path.write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match="set data.class_labels"):
        InferenceService.from_config(path)
    cfg["data"]["class_labels"] = {"0": "fake", "1": "real"}
    path.write_text(json.dumps(cfg))
    assert InferenceService.from_config(path).model_names == ("small",)


def test_ui_displays_the_same_service_result(configured_service, tmp_path, monkeypatch):
    from PIL import Image

    from deepfake_detection import InferenceService, web_ui

    service = InferenceService.from_config(configured_service[0])
    monkeypatch.setattr(web_ui, "_SERVICE", service)
    monkeypatch.setattr(web_ui, "EXPORT_DIR", tmp_path / "exports")
    image = Image.new("RGB", (128, 128), "red")
    reference = service.predict(image)
    overlay, text = web_ui.predict_and_visualize(image)
    assert overlay.shape == (192, 384, 3)
    assert "Large detector" in text
    for p in reference.predictions:
        assert p.label in text and f"{p.confidence:.2%}" in text
    metadata = json.loads(next((tmp_path / "exports").glob("*.json")).read_text())
    assert metadata == reference.to_dict()


def test_image_cli_uses_service_without_dataset(configured_service, tmp_path):
    from PIL import Image

    image = tmp_path / "image.png"
    Image.new("RGB", (128, 128), "red").save(image)
    run = subprocess.run(
        [
            sys.executable,
            "-I",
            "-m",
            "deepfake_detection",
            "predict",
            "--config",
            str(configured_service[0]),
            "--image",
            str(image),
            "--models",
            "large",
            "--no-cam",
            "--output-dir",
            str(tmp_path / "out"),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
        env={**os.environ, "OMP_NUM_THREADS": "2"},
    )
    payload = json.loads(run.stdout)
    assert payload["predictions"][0]["model_name"] == "large"
    assert Path(payload["exports"]["metadata"]).is_file()
    assert "comparison" not in payload["exports"]


def test_service_import_does_not_load_ui_or_training_engine():
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import deepfake_detection; import sys; "
            'assert "gradio" not in sys.modules; assert "deepfake_detection.training" not in sys.modules; '
            'assert "pytorch_grad_cam" not in sys.modules',
        ],
        cwd=ROOT,
        check=True,
    )


@pytest.mark.parametrize(
    "name", ["efficientformerv2_s1", "efficientnet_b3", "faster_vit_2_224"]
)
@pytest.mark.artifact
def test_released_models_through_public_service(name, release_config):
    from deepfake_detection import InferenceService

    cfg = release_config
    from deepfake_detection.settings import load_config

    if not (ROOT / load_config(cfg).models[name].weights).is_file():
        pytest.skip(
            "Download release weights to verify the public service with this artifact"
        )
    service = InferenceService.from_config(cfg, models=[name], device="cpu")
    path = ROOT / "docs/images/donald-trump-real.jpg"
    scores = service.predict(path, gradcam=False).predictions[0]
    visualized = service.predict(path).predictions[0]
    assert scores.confidence == pytest.approx(visualized.confidence)
    assert scores.label == visualized.label
    assert visualized.overlay.shape == (224, 224, 3)
    assert visualized.heatmap.shape == (224, 224)
    import numpy as np

    assert np.isfinite(visualized.heatmap).all()


def test_interfaces_keep_their_own_service(tmp_path, monkeypatch):
    from types import SimpleNamespace

    import numpy as np
    from PIL import Image

    from deepfake_detection import InferenceResult, ModelPrediction, web_ui

    def create(path, **kwargs):
        result = InferenceResult(
            (
                ModelPrediction(
                    str(path),
                    str(path),
                    0,
                    "fake",
                    0.8,
                    (),
                    overlay=np.zeros((32, 32, 3), dtype=np.uint8),
                ),
            )
        )
        return SimpleNamespace(predict=lambda image: result)

    monkeypatch.setattr(web_ui.InferenceService, "from_config", create)
    monkeypatch.setattr(
        web_ui.gr, "Interface", lambda **kwargs: SimpleNamespace(fn=kwargs["fn"])
    )
    monkeypatch.setattr(web_ui, "EXPORT_DIR", tmp_path)
    first = web_ui.build_interface(Path("first"))
    second = web_ui.build_interface(Path("second"))
    image = Image.new("RGB", (32, 32))
    assert "first:" in first.fn(image)[1]
    assert "second:" in second.fn(image)[1]


@pytest.mark.parametrize(
    "mapping",
    [
        {"real": True, "fake": 0},
        {"real": 0, "fake": 0},
        {"real": 0, "fake": 2},
        {"real": "0", "fake": "1"},
    ],
)
def test_invalid_checkpoint_labels_are_rejected(mapping):
    from deepfake_detection.runtime import resolve_class_labels as _class_labels

    with pytest.raises(ValueError):
        _class_labels(mapping, None, 2)


def test_each_model_keeps_its_own_checkpoint_class_order(configured_service, tmp_path):
    from PIL import Image

    from deepfake_detection import InferenceService

    path, cfg = configured_service
    checkpoint = torch.load(
        cfg["models"]["large"]["inference"]["weights"], weights_only=True
    )
    checkpoint["class_to_idx"] = {"fake": 0, "real": 1}
    alternate = tmp_path / "alternate.ckpt"
    torch.save(checkpoint, alternate)
    cfg["models"]["large"]["inference"]["weights"] = str(alternate)
    path.write_text(json.dumps(cfg))
    service = InferenceService.from_config(path)
    result = service.predict(Image.new("RGB", (128, 128)), gradcam=False)
    assert [s.label for s in result.predictions[0].scores] == ["real", "fake"]
    assert [s.label for s in result.predictions[1].scores] == ["fake", "real"]


pytestmark = pytest.mark.integration


def test_prediction_config_bypasses_legacy_adapter(configured_service, monkeypatch):
    """Normal prediction must never fabricate dataset or training settings."""
    from PIL import Image

    from deepfake_detection import InferenceService
    from deepfake_detection.settings import load_config

    path, _ = configured_service
    image = Image.new("RGB", (80, 80), "red")
    expected = InferenceService.from_config(path, models=["small"]).predict(
        image, gradcam=False
    )
    legacy = load_config(path).models["small"]
    raw = {
        "mode": "predict",
        "device": "cpu",
        "models": {
            "small": {
                "architecture": legacy.architecture,
                "weights": legacy.weights,
                "labels": legacy.labels,
                "image_size": legacy.image_size,
            }
        },
    }
    path.write_text(json.dumps(raw))

    def unexpected(*args, **kwargs):
        pytest.fail("Dataset-free prediction entered the legacy config adapter")

    monkeypatch.setattr(
        "deepfake_detection.config_schema._Legacy.model_validate", unexpected
    )
    config = load_config(path)
    assert not hasattr(config, "data")
    assert config.models["small"].training is None
    assert (
        InferenceService(config).predict(image, gradcam=False).to_dict()
        == expected.to_dict()
    )
    assert (
        InferenceService.from_config(path).predict(image, gradcam=False).to_dict()
        == expected.to_dict()
    )
