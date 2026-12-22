"""Public behavioral contract independent of the service's private helper layout."""

from __future__ import annotations

import json

import pytest

torch = pytest.importorskip("torch")


@pytest.fixture
def constructed_models():
    return []


@pytest.fixture
def service(tmp_path, monkeypatch, constructed_models):
    from deepfake_detection import InferenceService
    from deepfake_detection.config_schema import OrchestratorConfig

    def build(*args, **kwargs):
        torch.manual_seed(7)
        model = torch.nn.Sequential(
            torch.nn.Conv2d(3, 2, 3, padding=1),
            torch.nn.ReLU(),
            torch.nn.AdaptiveAvgPool2d(1),
            torch.nn.Flatten(),
        )
        constructed_models.append(model)
        return model

    checkpoint = tmp_path / "detector.ckpt"
    torch.save(
        {"model": build().state_dict(), "class_to_idx": {"real": 0, "fake": 1}},
        checkpoint,
    )
    monkeypatch.setattr("deepfake_detection.detector.build_model", build)
    # The fake topology has an explicit test-only CAM capability.
    monkeypatch.setattr(
        "deepfake_detection.detector._cam_target", lambda model: model[0]
    )
    config = OrchestratorConfig.model_validate(
        {
            "device": "cpu",
            "data": {"root": str(tmp_path / "unused"), "img_size": 32},
            "defaults": {"model": {"id": "resnet18", "pretrained": False}},
            "models": {
                name: {"model": {}, "inference": {"weights": str(checkpoint)}}
                for name in ("first", "second")
            },
        }
    )
    return InferenceService(config)


def test_metadata_contract_and_ordered_streams(service, tmp_path):
    from PIL import Image

    path = tmp_path / "gray.png"
    Image.new("L", (48, 64), 90).save(path)
    results = list(
        service.predict_many([path, path], models=["second", "first"], gradcam=False)
    )
    assert len(results) == 2
    for result in results:
        metadata = json.loads(json.dumps(result.to_dict()))
        assert metadata["source"] == str(path)
        assert [p["model_name"] for p in metadata["predictions"]] == ["second", "first"]
        for prediction, serialized in zip(
            result.predictions, metadata["predictions"], strict=True
        ):
            assert {
                "model_name",
                "display_name",
                "class_index",
                "label",
                "confidence",
                "scores",
            } <= serialized.keys()
            assert [s["label"] for s in serialized["scores"]] == ["real", "fake"]
            assert sum(s["probability"] for s in serialized["scores"]) == pytest.approx(
                1
            )
            selected = serialized["scores"][serialized["class_index"]]
            assert serialized["label"] == selected["label"]
            assert serialized["confidence"] == selected["probability"]
            assert prediction.heatmap is None and prediction.overlay is None


def test_exif_orientation_matches_explicitly_oriented_input(service, tmp_path):
    import numpy as np
    from PIL import Image, ImageOps

    pixels = np.zeros((48, 80, 3), dtype=np.uint8)
    pixels[:, :20] = [240, 60, 10]
    original = Image.fromarray(pixels)
    exif = original.getexif()
    exif[274] = 6
    path = tmp_path / "oriented.png"
    original.save(path, exif=exif)
    with Image.open(path) as opened:
        expected = service.predict(ImageOps.exif_transpose(opened), gradcam=False)
    actual = service.predict(path, gradcam=False)
    for a, b in zip(actual.predictions, expected.predictions, strict=True):
        np.testing.assert_allclose(
            [s.probability for s in a.scores],
            [s.probability for s in b.scores],
            rtol=1e-5,
            atol=1e-6,
        )
        assert a.label == b.label


def test_cam_restores_model_state_and_does_not_change_scores(
    service, constructed_models
):
    import numpy as np
    from PIL import Image

    image = Image.new("RGB", (64, 48), "red")
    scores = service.predict(image, gradcam=False)
    explained = service.predict(image)
    repeated = service.predict(image, gradcam=False)
    for before, cam, after in zip(
        scores.predictions, explained.predictions, repeated.predictions, strict=True
    ):
        assert cam.label == before.label == after.label
        np.testing.assert_allclose(
            [s.probability for s in cam.scores],
            [s.probability for s in before.scores],
            rtol=1e-5,
            atol=1e-6,
        )
        np.testing.assert_allclose(
            [s.probability for s in after.scores],
            [s.probability for s in before.scores],
            rtol=1e-5,
            atol=1e-6,
        )
        assert cam.heatmap.shape == (32, 32)
        assert cam.overlay.shape == (32, 32, 3)
        assert cam.overlay.dtype == np.uint8
        assert np.isfinite(cam.heatmap).all()
        assert 0 <= cam.heatmap.min() <= cam.heatmap.max() <= 1

    for model in constructed_models:
        assert all(parameter.grad is None for parameter in model.parameters())
        assert all(
            not module._forward_hooks and not module._backward_hooks
            for module in model.modules()
        )
