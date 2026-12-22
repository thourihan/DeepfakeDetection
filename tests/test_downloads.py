"""Download integrity, cache behavior, offline defaults, and demo provenance."""

from __future__ import annotations

import hashlib
import io
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from urllib.error import URLError

import pytest

from deepfake_detection.weights import ReleaseArtifact, download_artifact  # noqa: E402

from .support import ROOT  # noqa: E402


def artifact(payload):
    return ReleaseArtifact(
        "fixture.pth", len(payload), hashlib.sha256(payload).hexdigest()
    )


def test_download_verified_cache_and_concurrent_publication(tmp_path, monkeypatch):
    payload = b"known checkpoint bytes"
    monkeypatch.setattr(
        "deepfake_detection.weights.urlopen", lambda *args, **kwargs: io.BytesIO(payload)
    )
    path = tmp_path / "weights/model.pth"
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(
            pool.map(lambda _: download_artifact(path, artifact(payload)), range(2))
        )
    assert sorted(results) == [False, True]
    assert path.read_bytes() == payload
    monkeypatch.setattr(
        "deepfake_detection.weights.urlopen",
        lambda *a, **kw: pytest.fail("Cache hit used network"),
    )
    assert download_artifact(path, artifact(payload)) is False
    assert not list(path.parent.glob("*.part"))


@pytest.mark.parametrize(
    "problem", ["truncated", "oversized", "wrong_digest", "network"]
)
def test_failed_download_is_never_published(tmp_path, monkeypatch, problem):
    expected = b"expected"

    def open_response(*args, **kwargs):
        if problem == "network":
            raise URLError("offline")
        return io.BytesIO(
            {
                "truncated": b"ex",
                "oversized": b"too much data",
                "wrong_digest": b"wrong!!!",
            }[problem]
        )

    monkeypatch.setattr("deepfake_detection.weights.urlopen", open_response)
    path = tmp_path / "model.pth"
    with pytest.raises((ValueError, RuntimeError)):
        download_artifact(path, artifact(expected))
    assert not path.exists()
    assert not list(tmp_path.glob("*.part"))


def test_existing_custom_weights_are_not_replaced(tmp_path, monkeypatch):
    path = tmp_path / "model.pth"
    path.write_bytes(b"user-trained weights")
    monkeypatch.setattr(
        "deepfake_detection.weights.urlopen",
        lambda *a, **kw: pytest.fail("Existing file used network"),
    )
    with pytest.raises(ValueError):
        download_artifact(path, artifact(b"release"))
    assert path.read_bytes() == b"user-trained weights"


def test_file_created_mid_download_is_not_replaced(tmp_path, monkeypatch):
    path = tmp_path / "model.pth"
    payload = b"release"

    def response(*args, **kwargs):
        path.write_bytes(b"user file")
        return io.BytesIO(payload)

    monkeypatch.setattr("deepfake_detection.weights.urlopen", response)
    with pytest.raises(ValueError):
        download_artifact(path, artifact(payload))
    assert path.read_bytes() == b"user file"
    assert not list(tmp_path.glob("*.part"))


def test_release_mapping_rejects_unpublished_topologies():
    pytest.importorskip("torch")
    import deepfake_detection.weights as weights
    from deepfake_detection.catalog import ARTIFACTS
    from deepfake_detection.settings import DetectorSettings

    assert (
        weights.artifact_for_model(
            DetectorSettings(architecture="efficientformerv2_s1")
        )
        == ARTIFACTS["efficientformerv2_s1"]
    )
    for config in [
        DetectorSettings(architecture="timm:resnet18"),
        DetectorSettings(architecture="timm:efficientnet_b3"),
        DetectorSettings(architecture="efficientformerv2_s1", num_classes=3),
        DetectorSettings(architecture="efficientformerv2_s1", image_size=256),
    ]:
        with pytest.raises(ValueError, match="No compatible"):
            weights.artifact_for_model(config)


def test_service_downloads_only_missing_selected_weights(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    from deepfake_detection import InferenceService

    def build(*args, **kwargs):
        return torch.nn.Sequential(
            torch.nn.Conv2d(3, 2, 1), torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten()
        )

    buffer = io.BytesIO()
    torch.save(build().state_dict(), buffer)
    payload = buffer.getvalue()
    calls = []

    def response(*args, **kwargs):
        calls.append(1)
        return io.BytesIO(payload)

    monkeypatch.setattr("deepfake_detection.weights.urlopen", response)
    monkeypatch.setattr(
        "deepfake_detection.weights.artifact_for_model", lambda *a: artifact(payload)
    )
    monkeypatch.setattr("deepfake_detection.detector.build_model", build)
    existing = tmp_path / "existing.pth"
    existing.write_bytes(payload)
    missing = tmp_path / "missing.pth"
    config = {
        "device": "cpu",
        "data": {"root": "unused", "class_labels": {"0": "fake", "1": "real"}},
        "defaults": {"model": {"id": "efficientformerv2_s1"}},
        "models": {
            "existing": {"model": {}, "inference": {"weights": str(existing)}},
            "missing": {"model": {}, "inference": {"weights": str(missing)}},
            "unselected": {
                "model": {},
                "inference": {"weights": str(tmp_path / "unselected.pth")},
            },
        },
        "selection": ["existing", "missing"],
    }
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    with pytest.raises(FileNotFoundError):
        InferenceService.from_config(path)
    assert calls == []
    service = InferenceService.from_config(path, download_missing=True)
    assert service.model_names == ("existing", "missing")
    assert len(calls) == 1
    assert missing.read_bytes() == payload
    assert not (tmp_path / "unselected.pth").exists()


def test_demo_images_have_provenance_and_two_samples_per_label():
    Image = pytest.importorskip("PIL.Image")
    manifest = json.loads((ROOT / "samples/manifest.json").read_text())
    assert sorted(entry["label"] for entry in manifest) == [
        "fake",
        "fake",
        "real",
        "real",
    ]
    for entry in manifest:
        assert entry["source"].startswith("https://commons.wikimedia.org/wiki/File:")
        assert entry["author"] and entry["rights_designation"]
        path = ROOT / "samples" / entry["path"]
        assert path.is_file()
        with Image.open(path) as image:
            assert min(image.size) >= 224
            image.verify()


@pytest.mark.parametrize(
    "labels", [None, {"0": "cat", "1": "dog"}, {"0": "real", "1": "fake"}]
)
def test_release_download_rejects_custom_label_semantics(labels):
    from deepfake_detection.weights import validate_release_labels

    with pytest.raises(ValueError, match="Custom label mappings"):
        validate_release_labels(labels)


@pytest.mark.parametrize("existing_id", ["resnet18", "efficientformerv2_s1"])
def test_evaluation_downloads_preserve_existing_custom_checkpoints(
    tmp_path, monkeypatch, existing_id
):
    pytest.importorskip("torch")
    import deepfake_detection.weights as weights
    import inference

    existing = tmp_path / "custom.pth"
    existing.write_bytes(b"user fine-tuned checkpoint")
    missing = tmp_path / "release.pth"
    payload = b"published checkpoint"
    cfg = {
        "device": "cpu",
        "data": {"root": "unused", "class_labels": {"0": "fake", "1": "real"}},
        "models": {
            "custom": {
                "model": {"id": existing_id},
                "inference": {"weights": str(existing)},
            },
            "release": {
                "model": {"id": "efficientformerv2_s1"},
                "inference": {"weights": str(missing)},
            },
        },
    }
    config = tmp_path / "config.json"
    for name, model in cfg["models"].items():
        model["output_dir"] = str(tmp_path / "runs" / name)
    config.write_text(json.dumps(cfg))
    monkeypatch.setattr(weights, "artifact_for_model", lambda *a: artifact(payload))
    network = []

    def response(*args, **kwargs):
        network.append(1)
        return io.BytesIO(payload)

    monkeypatch.setattr(weights, "urlopen", response)
    evaluations = []

    def evaluate(**kwargs):
        assert kwargs["model_cfg"].name in {"custom", "release"}
        assert existing.read_bytes() == b"user fine-tuned checkpoint"
        assert missing.read_bytes() == payload
        evaluations.append(1)
        return {"accuracy": 1.0}

    monkeypatch.setattr("deepfake_detection.evaluation.evaluate_model", evaluate)
    monkeypatch.setattr(
        sys, "argv", ["inference.py", "--config", str(config), "--download-weights"]
    )
    inference.main()
    assert network == [1] and evaluations == [1, 1]
    # The explicit download command still rejects non-release existing bytes.
    with pytest.raises(ValueError, match="mismatch"):
        weights.download_config_weights(config)
    assert existing.read_bytes() == b"user fine-tuned checkpoint"


def test_missing_only_downloads_skip_release_validation_for_existing_custom_models(
    tmp_path, monkeypatch
):
    pytest.importorskip("torch")
    from deepfake_detection.weights import download_config_weights

    existing = tmp_path / "custom.pth"
    existing.write_bytes(b"custom")
    config = tmp_path / "config.json"
    config.write_text(
        json.dumps(
            {
                "data": {"root": "unused"},
                "models": {
                    "custom": {
                        "model": {"id": "resnet18"},
                        "inference": {"weights": str(existing)},
                    }
                },
            }
        )
    )
    monkeypatch.setattr(
        "deepfake_detection.weights.artifact_for_model",
        lambda *a: pytest.fail("Existing model checked for release eligibility"),
    )
    monkeypatch.setattr(
        "deepfake_detection.weights.urlopen",
        lambda *a, **kw: pytest.fail("Existing model used network"),
    )
    assert download_config_weights(config, missing_only=True) == [(existing, False)]
