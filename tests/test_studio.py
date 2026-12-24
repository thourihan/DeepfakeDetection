"""The browser adapter preserves service results and bounds local inputs."""

from __future__ import annotations

import base64
import json
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from threading import Event

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from deepfake_detection import ClassScore, InferenceResult, ModelPrediction
from deepfake_detection.studio import create_app

HEADERS = {"Content-Type": "image/png", "X-Studio-Request": "1"}


@pytest.fixture
def image_bytes():
    buffer = BytesIO()
    Image.new("RGB", (32, 32), "red").save(buffer, format="PNG")
    return buffer.getvalue()


@pytest.fixture
def studio(tmp_path, monkeypatch):
    calls = []

    class Service:
        device = "cpu"

        def __init__(self, config, *, models, download_missing):
            self.name = models[0]
            calls.append((self.name, download_missing))

        def predict(self, image):
            image.load()
            return InferenceResult(
                (
                    ModelPrediction(
                        self.name,
                        self.name.title(),
                        0,
                        "real",
                        0.75,
                        (ClassScore(0, "real", 0.75), ClassScore(1, "fake", 0.25)),
                        overlay=np.zeros((32, 32, 3), dtype=np.uint8),
                    ),
                )
            )

    monkeypatch.setattr("deepfake_detection.InferenceService", Service)
    path = tmp_path / "models.json"
    path.write_text(
        json.dumps(
            {
                "mode": "predict",
                "device": "cpu",
                "selection": ["first"],
                "models": {
                    name: {
                        "architecture": "timm:resnet18",
                        "weights": "private/weights.ckpt",
                    }
                    for name in ("first", "second")
                },
            }
        )
    )
    return path, calls, Service


def test_packaged_page_and_model_list_work_outside_checkout(
    studio, monkeypatch, tmp_path
):
    path, calls, _ = studio
    monkeypatch.chdir(tmp_path)
    with TestClient(create_app(path), base_url="http://localhost") as client:
        assert client.get("/").status_code == 200
        for asset in ("app.js", "api.js", "styles.css"):
            response = client.get(f"/{asset}")
            assert response.status_code == 200
            assert response.headers["x-content-type-options"] == "nosniff"
        assert client.get("/api/models").json()["selection"] == ["first"]
        assert "private" not in client.get("/api/models").text
        assert not calls  # Choosing a model does not load it or download weights.


def test_predictions_preserve_order_labels_and_reuse_models(studio, image_bytes):
    path, calls, _ = studio
    with TestClient(
        create_app(path, download_missing=True), base_url="http://localhost"
    ) as client:
        first = client.post(
            "/api/analyze?model=second&model=first",
            content=image_bytes,
            headers=HEADERS,
        )
        assert first.status_code == 200
        result = first.json()
        assert [p["model_name"] for p in result["predictions"]] == ["second", "first"]
        assert result["predictions"][0]["scores"][0] == {
            "index": 0,
            "label": "real",
            "probability": 0.75,
        }
        assert result["effective_device"] == "cpu"
        assert result["source"] is None
        comparison = Image.open(
            BytesIO(base64.b64decode(result["comparison"].split(",")[1]))
        )
        assert comparison.size == (128, 64)
        assert result["predictions"][0]["overlay"].startswith("data:image/png;base64,")
        second = client.post(
            "/api/analyze?model=first", content=image_bytes, headers=HEADERS
        )
        assert second.status_code == 200
        assert second.json()["id"] != result["id"]
        assert calls == [("second", True), ("first", True)]
    # A second application owns a fresh model cache.
    with TestClient(create_app(path), base_url="http://localhost") as client:
        assert (
            client.post(
                "/api/analyze?model=first", content=image_bytes, headers=HEADERS
            ).status_code
            == 200
        )
        assert calls[-1] == ("first", False)


@pytest.mark.parametrize("query", ["", "?model=missing", "?model=first&model=first"])
def test_invalid_model_selection_does_not_load_models(studio, image_bytes, query):
    path, calls, _ = studio
    with TestClient(create_app(path), base_url="http://localhost") as client:
        assert (
            client.post(
                f"/api/analyze{query}", content=image_bytes, headers=HEADERS
            ).status_code
            == 400
        )
        assert not calls


def test_upload_validation_and_limits(studio, image_bytes, monkeypatch):
    path, calls, _ = studio
    with TestClient(create_app(path), base_url="http://localhost") as client:
        url = "/api/analyze?model=first"
        assert (
            client.post(url, content=b"not an image", headers=HEADERS).status_code
            == 400
        )
        assert (
            client.post(
                url,
                content=image_bytes,
                headers={**HEADERS, "Content-Type": "text/plain"},
            ).status_code
            == 415
        )
        monkeypatch.setattr("deepfake_detection.studio.server.MAX_IMAGE_PIXELS", 10)
        assert client.post(url, content=image_bytes, headers=HEADERS).status_code == 400
        monkeypatch.setattr("deepfake_detection.studio.server.MAX_UPLOAD_BYTES", 10)
        assert (
            client.post(
                url, content=iter([b"123456", b"789012"]), headers=HEADERS
            ).status_code
            == 413
        )
        assert not calls


def test_cross_origin_requests_and_untrusted_hosts_are_rejected(studio, image_bytes):
    path, calls, _ = studio
    with TestClient(create_app(path), base_url="http://localhost") as client:
        url = "/api/analyze?model=first"
        assert (
            client.post(
                url, content=image_bytes, headers={"Content-Type": "image/png"}
            ).status_code
            == 403
        )
        assert (
            client.post(
                url,
                content=image_bytes,
                headers={**HEADERS, "Origin": "https://other.example"},
            ).status_code
            == 403
        )
        assert (
            client.post(
                url,
                content=image_bytes,
                headers={**HEADERS, "Sec-Fetch-Site": "cross-site"},
            ).status_code
            == 403
        )
        assert (
            client.get("/api/models", headers={"Host": "other.example"}).status_code
            == 400
        )
        assert not calls


@pytest.mark.parametrize("host", ["192.168.1.20", "studio.lan", "::1"])
def test_explicit_hosts_accept_only_same_origin_analysis(studio, image_bytes, host):
    path, _, _ = studio
    address = f"[{host}]" if ":" in host else host
    origin = f"http://{address}:8765"
    with TestClient(
        create_app(path, allowed_hosts=[host]),
        base_url="http://localhost:8765",
        headers={"Host": f"{address}:8765"},
    ) as client:
        assert client.get("/api/models").status_code == 200
        assert (
            client.post(
                "/api/analyze?model=first",
                content=image_bytes,
                headers={**HEADERS, "Origin": origin},
            ).status_code
            == 200
        )
        assert (
            client.post(
                "/api/analyze?model=first",
                content=image_bytes,
                headers={**HEADERS, "Origin": "http://other.lan:8765"},
            ).status_code
            == 403
        )
        assert (
            client.get("/api/models", headers={"Host": "other.lan"}).status_code == 400
        )


@pytest.mark.parametrize(
    "hosts", [["*"], ["http://studio.lan"], ["studio.lan:8765"], "studio.lan"]
)
def test_host_configuration_rejects_wildcards_and_urls(studio, hosts):
    with pytest.raises(ValueError, match="host|port"):
        create_app(studio[0], allowed_hosts=hosts)


def test_busy_analysis_rejects_second_request_and_recovers(
    studio, image_bytes, monkeypatch
):
    path, calls, service = studio
    entered, release = Event(), Event()
    predict = service.predict

    def wait(self, image):
        entered.set()
        assert release.wait(10)
        return predict(self, image)

    monkeypatch.setattr(service, "predict", wait)
    with (
        TestClient(create_app(path), base_url="http://localhost") as client,
        ThreadPoolExecutor() as pool,
    ):

        def analyze():
            return client.post(
                "/api/analyze?model=first", content=image_bytes, headers=HEADERS
            )

        future = pool.submit(analyze)
        try:
            assert entered.wait(10)
            assert analyze().status_code == 409
            assert client.get("/api/models").status_code == 200
        finally:
            release.set()
        assert future.result().status_code == 200
        assert analyze().status_code == 200
        assert len(calls) == 1


def test_model_failure_does_not_leak_paths_or_poison_cache(
    studio, image_bytes, monkeypatch
):
    path, _, service = studio
    initialize = service.__init__

    def missing(*args, **kwargs):
        raise FileNotFoundError("/private/weights.ckpt")

    monkeypatch.setattr(service, "__init__", missing)
    with TestClient(create_app(path), base_url="http://localhost") as client:
        response = client.post(
            "/api/analyze?model=first", content=image_bytes, headers=HEADERS
        )
        assert response.status_code == 503
        assert "/private" not in response.text
        monkeypatch.setattr(service, "__init__", initialize)
        assert (
            client.post(
                "/api/analyze?model=first", content=image_bytes, headers=HEADERS
            ).status_code
            == 200
        )


@pytest.mark.integration
def test_studio_uses_real_service_scores_and_gradcam(tmp_path, image_bytes):
    import torch

    from deepfake_detection import InferenceService
    from deepfake_detection.catalog import build_model
    from deepfake_detection.settings import DetectorSettings

    weights = tmp_path / "weights.ckpt"
    model = build_model(DetectorSettings(architecture="timm:resnet18"))
    torch.save(
        {"model": model.state_dict(), "class_to_idx": {"real": 0, "fake": 1}}, weights
    )
    config = tmp_path / "model.json"
    config.write_text(
        json.dumps(
            {
                "mode": "predict",
                "device": "cpu",
                "models": {
                    "test": {
                        "architecture": "timm:resnet18",
                        "weights": str(weights),
                        "image_size": 32,
                    },
                },
            }
        )
    )
    reference = InferenceService.from_config(config).predict(
        Image.open(BytesIO(image_bytes))
    )
    with TestClient(create_app(config), base_url="http://localhost") as client:
        response = client.post(
            "/api/analyze?model=test", content=image_bytes, headers=HEADERS
        )
        assert response.status_code == 200
        prediction = response.json()["predictions"][0]
        overlay = prediction.pop("overlay")
        assert prediction == reference.predictions[0].to_dict()
        decoded = np.asarray(
            Image.open(BytesIO(base64.b64decode(overlay.split(",")[1])))
        )
        np.testing.assert_array_equal(decoded, reference.predictions[0].overlay)
