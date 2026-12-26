"""Video detector specs: built-in names, detector directories, and the frozen-head scorer."""

import json

import numpy as np
import pytest
import torch
from PIL import Image
from torch import nn

from deepfake_detection import detectors


def head_spec(**changes):
    values = {"name": "toy", "kind": "frozen-head", "backbone": "toy-net"}
    return detectors.DetectorSpec(**{**values, **changes})


def test_builtin_name_resolves_and_unknown_name_is_rejected():
    spec, base = detectors.load_spec("clip-probe-mixed")
    assert (spec.kind, spec.name) == ("frozen-head", "clip-probe-mixed")
    assert base is not None and (base / detectors.HEAD_FILE).is_file()
    with pytest.raises(ValueError, match="Unknown detector"):
        detectors.load_spec("no-such-detector")


@pytest.mark.parametrize(
    "changes",
    [
        {"kind": "other"},
        {"threshold": 1.5},
        {"frames": 0},
        {"aggregation": "max"},
        {"backbone": None},
        {"head": "../head.npz"},
    ],
)
def test_invalid_specs_are_refused(changes):
    with pytest.raises(ValueError):
        head_spec(**changes)


def test_spec_file_with_unknown_field_is_refused(tmp_path):
    (tmp_path / "detector.json").write_text(
        json.dumps({"name": "x", "kind": "frozen-head", "backbone": "a", "oops": 1})
    )
    with pytest.raises(ValueError, match="unknown fields"):
        detectors.load_spec(tmp_path)


def test_head_round_trip_and_scorer_match_manual_computation(tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    features = np.concatenate([rng.normal(-1, 1, (60, 6)), rng.normal(1, 1, (60, 6))])
    labels = np.array([0] * 60 + [1] * 60)
    head = detectors.fit_head(features, labels, c=0.1)
    spec = head_spec(threshold=0.4, frames=4, aggregation="median", image_size=8)
    detectors.save_frozen_head(tmp_path, spec, head)

    loaded, base = detectors.load_spec(tmp_path)
    assert loaded == spec and base == tmp_path

    class Toy(nn.Module):
        num_features = 6

        def forward(self, x):  # fixed, input-dependent features
            return x.mean((2, 3)).repeat(1, 2)

    monkeypatch.setattr(
        "timm.create_model", lambda name, pretrained, num_classes: Toy()
    )
    score = detectors.build_scorer(loaded, base)
    frames = [Image.new("RGB", (16, 16), (v, 255 - v, 40)) for v in (10, 120, 240)]
    got = np.array(score(frames))
    assert got.shape == (3,) and ((0 <= got) & (got <= 1)).all()

    mean, std, weight, bias = head
    batch = torch.stack(
        [
            torch.as_tensor(
                np.asarray(f.crop((4, 4, 12, 12)), dtype=np.float32) / 255
            ).permute(2, 0, 1)
            for f in frames
        ]
    )
    batch = (batch - torch.tensor(loaded.mean)[:, None, None]) / torch.tensor(
        loaded.std
    )[:, None, None]
    z = (Toy()(batch).numpy() - mean) / std
    expected = 1 / (1 + np.exp(-(z @ weight + bias)))
    np.testing.assert_allclose(got, expected, atol=1e-4)


def test_head_with_wrong_feature_count_is_refused(tmp_path, monkeypatch):
    head = detectors.fit_head(
        np.random.default_rng(1).normal(size=(20, 3)), [0, 1] * 10
    )
    detectors.save_frozen_head(tmp_path, head_spec(), head)

    class Toy(nn.Module):
        num_features = 5

    monkeypatch.setattr(
        "timm.create_model", lambda name, pretrained, num_classes: Toy()
    )
    with pytest.raises(ValueError, match="expects 3 features"):
        detectors.build_scorer(*detectors.load_spec(tmp_path))


def test_predict_video_uses_the_detector_directory_and_normalizes_clips(
    tmp_path, monkeypatch, capsys
):
    import cv2

    from deepfake_detection.cli import main

    head = detectors.fit_head(
        np.random.default_rng(2).normal(size=(40, 6)), [0, 1] * 20
    )
    detectors.save_frozen_head(
        tmp_path / "det",
        head_spec(image_size=8, frames=3, normalize_clips=True, threshold=0.3),
        head,
    )

    class Toy(nn.Module):
        num_features = 6

        def forward(self, x):
            return x.mean((2, 3)).repeat(1, 2)

    monkeypatch.setattr(
        "timm.create_model", lambda name, pretrained, num_classes: Toy()
    )
    video = tmp_path / "in.mp4"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 8, (64, 48))
    for number in range(24):
        writer.write(np.full((48, 64, 3), 10 + number * 5, dtype=np.uint8))
    writer.release()

    main(
        [
            "predict-video",
            str(video),
            "--detector",
            str(tmp_path / "det"),
            "--device",
            "cpu",
        ]
    )
    out = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert out["detector"] == "toy" and out["threshold"] == 0.3
    assert len(out["frame_scores"]) == 3  # the detector's own frame count
    assert out["label"] in {"real", "fake"} and 0.5 <= out["confidence"] <= 1


def test_packaged_detector_is_listed_and_loads_without_a_path():
    spec, base = detectors.load_spec("clip-probe-mixed")
    assert spec.kind == "frozen-head" and spec.normalize_clips
    assert (base / spec.head).is_file()
    assert "clip-probe-mixed" in detectors.builtin_detectors()
