"""Saved class semantics must agree with labeled evaluation targets."""

from __future__ import annotations

import json

import pytest

torch = pytest.importorskip("torch")


@pytest.mark.parametrize(
    "metadata,configured,per_model,folders,valid",
    [
        ({"fake": 0, "real": 1}, None, None, ("fake", "real"), True),
        ({"real": 0, "fake": 1}, None, None, ("fake", "real"), False),
        ({"cat": 0, "dog": 1}, None, None, ("fake", "real"), False),
        (None, {"0": "fake", "1": "real"}, None, ("fake", "real"), True),
        (None, None, None, ("fake", "real"), False),
        (None, None, {"0": "fake", "1": "real"}, ("fake", "real"), True),
        (
            None,
            {"0": "cat", "1": "dog"},
            {"0": "fake", "1": "real"},
            ("fake", "real"),
            True,
        ),
        (
            {"real": 0, "fake": 1},
            None,
            {"0": "fake", "1": "real"},
            ("fake", "real"),
            False,
        ),
    ],
)
def test_evaluation_rejects_wrong_checkpoint_mapping(
    tmp_path, monkeypatch, metadata, configured, per_model, folders, valid
):
    from PIL import Image

    from .support import run_dataset

    model = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(3 * 32 * 32, 2))
    for split in ("val", "test"):
        for label in folders:
            path = tmp_path / "data" / split / label
            path.mkdir(parents=True)
            Image.new("RGB", (32, 32)).save(path / "a.png")
    weights = tmp_path / "weights.pth"
    state = {
        "model": model.state_dict(),
        **({"class_to_idx": metadata} if metadata is not None else {}),
    }
    torch.save(state, weights)
    cfg = {
        "device": "cpu",
        "data": {
            "root": str(tmp_path / "data"),
            "img_size": 32,
            **({"class_labels": configured} if configured else {}),
        },
        "defaults": {
            "inference": {"num_workers": 0},
            "transforms": {"eval": {"resize": False, "center_crop": False}},
        },
        "models": {
            "test": {
                "model": {"id": "resnet18"},
                **({"class_labels": per_model} if per_model is not None else {}),
                "inference": {"weights": str(weights)},
                "output_dir": str(tmp_path / "runs"),
            }
        },
    }
    config = tmp_path / "config.json"
    config.write_text(json.dumps(cfg))
    monkeypatch.setattr(
        "deepfake_detection.detector.build_model", lambda *a, **kw: model
    )
    observed = []

    def evaluate(*args):
        observed.append(1)
        return {"accuracy": 1.0}

    monkeypatch.setattr("deepfake_detection.evaluation.evaluate_classifier", evaluate)
    if valid:
        run_dataset(config, mode="inference")
        assert observed == [1]
    else:
        with pytest.raises(ValueError, match="mapping|metadata|conflicts"):
            run_dataset(config, mode="inference")
        assert not observed
