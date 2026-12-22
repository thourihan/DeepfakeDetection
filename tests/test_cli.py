"""Explicit command dispatch, compatibility wrappers, and JSON output."""

import json
import os
import subprocess
import sys

import pytest
import torch
from PIL import Image

from deepfake_detection.catalog import build_model
from deepfake_detection.cli import main
from deepfake_detection.settings import DetectorSettings

from .support import ROOT


@pytest.mark.parametrize("command", ["predict", "evaluate", "train", "weights"])
def test_command_help_is_lightweight(command, tmp_path):
    script = (
        "from deepfake_detection.cli import main; import sys; "
        + f"\ntry: main([{command!r},'--help'])\nexcept SystemExit as e: assert e.code == 0\nassert 'torch' not in sys.modules\nassert 'gradio' not in sys.modules"
    )
    subprocess.run(
        [sys.executable, "-I", "-c", script], cwd=tmp_path, check=True, capture_output=True, text=True
    )


def test_predict_requires_images():
    with pytest.raises(SystemExit) as error:
        main(["predict"])
    assert error.value.code == 2


@pytest.mark.parametrize(
    "script", ["inference.py", "train.py", "download_weights.py", "web_ui.py"]
)
def test_checkout_entrypoints_delegate_to_installed_package(script, tmp_path):
    subprocess.run(
        [sys.executable, "-I", str(ROOT / script), "--help"],
        cwd=tmp_path,
        check=True,
        capture_output=True,
        text=True,
    )


def test_predict_json_reports_effective_cpu(tmp_path):
    model = build_model(DetectorSettings(architecture="timm:resnet18"))
    weights = tmp_path / "model.ckpt"
    torch.save(
        {"model": model.state_dict(), "class_to_idx": {"fake": 0, "real": 1}}, weights
    )
    config = tmp_path / "predict.json"
    config.write_text(
        json.dumps(
            {
                "mode": "predict",
                "models": {
                    "one": {
                        "architecture": "timm:resnet18",
                        "weights": str(weights),
                        "image_size": 32,
                    }
                },
            }
        )
    )
    image = tmp_path / "one.png"
    Image.new("RGB", (40, 40), "red").save(image)
    run = subprocess.run(
        [
            sys.executable,
            "-I",
            "-m",
            "deepfake_detection",
            "predict",
            "--config",
            str(config),
            "--image",
            str(image),
            str(image),
            "--device",
            "cpu",
            "--no-cam",
            "--output-dir",
            str(tmp_path / "out"),
        ],
        cwd=tmp_path,
        check=True,
        capture_output=True,
        text=True,
        env={**os.environ, "OMP_NUM_THREADS": "2"},
    )
    rows = [json.loads(line) for line in run.stdout.splitlines()]
    assert len(rows) == 2
    assert all(
        row["effective_device"] == "cpu" and row["source"] == str(image) for row in rows
    )
    assert rows[0]["predictions"] == rows[1]["predictions"]
    assert rows[0]["exports"]["metadata"] != rows[1]["exports"]["metadata"]


def test_legacy_evaluation_warns_and_delegates(monkeypatch, capsys):
    from deepfake_detection.cli import legacy_inference

    observed = []
    monkeypatch.setattr(
        "deepfake_detection.cli.main", lambda args: observed.append(args)
    )
    legacy_inference(["--config", "eval.yaml"])
    assert observed == [["evaluate", "--config", "eval.yaml"]]
    assert "Deprecated" in capsys.readouterr().err


def test_evaluation_rejects_predict_only_settings(tmp_path):
    config = tmp_path / "predict.json"
    config.write_text(
        json.dumps(
            {
                "mode": "predict",
                "models": {
                    "one": {"architecture": "timm:resnet18", "weights": "missing.ckpt"}
                },
            }
        )
    )
    with pytest.raises(ValueError, match="explicit dataset root"):
        main(["evaluate", "--config", str(config)])


def test_cuda_fallback_is_reported(tmp_path, monkeypatch, capsys):
    from types import SimpleNamespace

    class Service:
        device = torch.device("cpu")

        def predict_many(self, images, gradcam):
            yield SimpleNamespace(
                to_dict=lambda: {"source": str(images[0]), "predictions": []}
            )

    monkeypatch.setattr(
        "deepfake_detection.InferenceService.from_config", lambda *a, **kw: Service()
    )
    monkeypatch.setattr("deepfake_detection.visualization.save_result", lambda *a: {})
    main(["predict", "--image", str(tmp_path / "image.png"), "--device", "cuda"])
    assert json.loads(capsys.readouterr().out)["effective_device"] == "cpu"
