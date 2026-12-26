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


# ---- video ---------------------------------------------------------------------------------


@pytest.fixture
def video_bytes(tmp_path):
    import cv2

    path = tmp_path / "clip.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 8, (64, 48))
    for number in range(24):
        writer.write(np.full((48, 64, 3), 10 + number * 8, dtype=np.uint8))
    writer.release()
    return path.read_bytes()


@pytest.fixture
def video_studio(studio, monkeypatch):
    """The real detector spec and clip handling, with a fake frame scorer."""
    path, calls, _ = studio
    loads = []

    def fake_build_scorer(spec, base, device, weights=None):
        loads.append(spec.name)
        # Brighter frames look more fake, so later frames score higher.
        return lambda frames: [float(np.asarray(f).mean()) / 255 for f in frames]

    monkeypatch.setattr("deepfake_detection.detectors.build_scorer", fake_build_scorer)
    return path, loads


VIDEO_HEADERS = {"Content-Type": "video/mp4", "X-Studio-Request": "1"}


def test_detector_list_exposes_limits_but_no_local_paths(video_studio):
    path, _ = video_studio
    with TestClient(create_app(path), base_url="http://localhost") as client:
        payload = client.get("/api/detectors").json()
    names = [d["name"] for d in payload["detectors"]]
    assert payload["default"] in names and "imager-1-pro" in names
    probe = next(d for d in payload["detectors"] if d["name"] == "clip-probe-mixed")
    assert probe["limits"] and probe["trained_on_generators"] == ["ms", "t2vz", "vc2"]
    assert str(path.parent) not in json.dumps(payload)
    assert payload["max_video_bytes"] > 0 and payload["max_video_seconds"] > 0


def test_video_verdict_has_timeline_ranking_and_warnings(video_studio, video_bytes):
    path, loads = video_studio
    with TestClient(create_app(path), base_url="http://localhost") as client:
        response = client.post(
            "/api/analyze-video?detector=clip-probe-mixed",
            content=video_bytes,
            headers=VIDEO_HEADERS,
        )
        again = client.post(
            "/api/analyze-video", content=video_bytes, headers=VIDEO_HEADERS
        )
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["detector"]["name"] == "clip-probe-mixed"
    assert result["label"] in {"real", "fake"}
    expected = result["p_fake"] if result["label"] == "fake" else 1 - result["p_fake"]
    assert result["confidence"] == pytest.approx(expected)
    assert len(result["frames"]) == result["detector"]["frames"] == 8
    scores = [f["score"] for f in result["frames"]]
    assert result["p_fake"] == pytest.approx(np.mean(scores))
    top = result["most_suspicious"]
    assert top == sorted(range(8), key=lambda i: scores[i], reverse=True)[:3]
    assert all(
        f["thumbnail"].startswith("data:image/jpeg;base64,") for f in result["frames"]
    )
    assert result["frames"][0]["timestamp"] <= result["frames"][-1]["timestamp"]
    assert any("Small video" in w for w in result["warnings"])  # 64x48 source
    assert result["source"]["width"] == 64 and result["source"]["duration"] == 3.0
    assert again.status_code == 200 and loads == ["clip-probe-mixed"]  # scorer reused
    assert "overlay" not in json.dumps(result) and "/tmp" not in json.dumps(result)


def test_video_upload_validation_and_limits(video_studio, video_bytes, monkeypatch):
    path, loads = video_studio
    url = "/api/analyze-video"
    with TestClient(create_app(path), base_url="http://localhost") as client:
        assert (
            client.post(
                url,
                content=video_bytes,
                headers={**VIDEO_HEADERS, "Content-Type": "text/plain"},
            ).status_code
            == 415
        )
        assert (
            client.post(
                f"{url}?detector=nope", content=video_bytes, headers=VIDEO_HEADERS
            ).status_code
            == 400
        )
        assert (
            client.post(
                url, content=b"not a video at all", headers=VIDEO_HEADERS
            ).status_code
            == 400
        )
        monkeypatch.setattr("deepfake_detection.studio.video.MAX_VIDEO_SECONDS", 1)
        assert (
            client.post(url, content=video_bytes, headers=VIDEO_HEADERS).status_code
            == 400
        )
        monkeypatch.setattr("deepfake_detection.studio.video.MAX_VIDEO_SECONDS", 60)
        monkeypatch.setattr("deepfake_detection.studio.video.MAX_VIDEO_BYTES", 10)
        assert (
            client.post(
                url, content=iter([b"123456", b"789012"]), headers=VIDEO_HEADERS
            ).status_code
            == 413
        )
    assert not loads  # nothing was loaded for rejected uploads


def test_video_requests_need_same_origin_header(video_studio, video_bytes):
    path, loads = video_studio
    with TestClient(create_app(path), base_url="http://localhost") as client:
        denied = client.post(
            "/api/analyze-video",
            content=video_bytes,
            headers={"Content-Type": "video/mp4"},
        )
        cross = client.post(
            "/api/analyze-video",
            content=video_bytes,
            headers={**VIDEO_HEADERS, "Origin": "http://evil.example"},
        )
    assert denied.status_code == cross.status_code == 403 and not loads


def test_video_failure_does_not_leak_paths_or_poison_the_cache(
    studio, video_bytes, monkeypatch
):
    path, _, _ = studio
    attempts = []

    def flaky(spec, base, device, weights=None):
        attempts.append(spec.name)
        if len(attempts) == 1:
            raise RuntimeError("secret /home/someone/weights.bin missing")
        return lambda frames: [0.9] * len(frames)

    monkeypatch.setattr("deepfake_detection.detectors.build_scorer", flaky)
    with TestClient(create_app(path), base_url="http://localhost") as client:
        failed = client.post(
            "/api/analyze-video", content=video_bytes, headers=VIDEO_HEADERS
        )
        assert failed.status_code == 503
        assert "secret" not in failed.text and "/home" not in failed.text
        retry = client.post(
            "/api/analyze-video", content=video_bytes, headers=VIDEO_HEADERS
        )
    assert retry.status_code == 200 and retry.json()["label"] == "fake"
    assert len(attempts) == 2  # the failure was not cached


def test_busy_studio_rejects_a_second_video_and_recovers(
    studio, video_bytes, monkeypatch
):
    path, _, _ = studio
    entered, release = Event(), Event()

    def slow(spec, base, device, weights=None):
        def score(frames):
            entered.set()
            assert release.wait(10)
            return [0.2] * len(frames)

        return score

    monkeypatch.setattr("deepfake_detection.detectors.build_scorer", slow)
    with (
        TestClient(create_app(path), base_url="http://localhost") as client,
        ThreadPoolExecutor() as pool,
    ):

        def analyze():
            return client.post(
                "/api/analyze-video", content=video_bytes, headers=VIDEO_HEADERS
            )

        future = pool.submit(analyze)
        try:
            assert entered.wait(20)
            assert analyze().status_code == 409
            assert client.get("/api/detectors").status_code == 200
        finally:
            release.set()
        assert future.result().status_code == 200
        assert analyze().status_code == 200


def test_upload_temp_files_are_removed(
    video_studio, video_bytes, tmp_path, monkeypatch
):
    import tempfile

    monkeypatch.setenv("TMPDIR", str(tmp_path / "tmp"))
    (tmp_path / "tmp").mkdir()
    monkeypatch.setattr(tempfile, "tempdir", None)
    path, _ = video_studio
    with TestClient(create_app(path), base_url="http://localhost") as client:
        assert (
            client.post(
                "/api/analyze-video", content=video_bytes, headers=VIDEO_HEADERS
            ).status_code
            == 200
        )
        assert (
            client.post(
                "/api/analyze-video", content=b"junk", headers=VIDEO_HEADERS
            ).status_code
            == 400
        )
    assert list((tmp_path / "tmp").iterdir()) == []


def test_page_offers_video_tab_and_csp_allows_local_preview(studio):
    path, _, _ = studio
    with TestClient(create_app(path), base_url="http://localhost") as client:
        page = client.get("/")
        assert 'id="tab-video"' in page.text and "/video.js" in page.text
        assert "media-src 'self' blob:" in page.headers["content-security-policy"]
        assert client.get("/video.js").status_code == 200
