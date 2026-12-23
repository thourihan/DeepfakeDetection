"""Installed CLI dispatch, bundled defaults, and JSON output."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from PIL import Image

from deepfake_detection.catalog import build_model
from deepfake_detection.cli import main
from deepfake_detection.settings import DetectorSettings


@pytest.mark.parametrize("command", ["predict", "evaluate", "train", "weights", "ui"])
def test_command_help_is_lightweight(command, tmp_path):
    script = (
        "from deepfake_detection.cli import main; import sys; "
        + f"\ntry: main([{command!r},'--help'])\nexcept SystemExit as e: assert e.code == 0\nassert 'torch' not in sys.modules\nassert 'gradio' not in sys.modules"
    )
    subprocess.run(
        [sys.executable, "-I", "-c", script],
        cwd=tmp_path,
        check=True,
        capture_output=True,
        text=True,
    )


def test_predict_requires_images():
    with pytest.raises(SystemExit) as error:
        main(["predict"])
    assert error.value.code == 2


@pytest.mark.parametrize("module", [False, True])
def test_installed_launcher_from_unrelated_directory(module, tmp_path):
    launcher = (
        [sys.executable, "-I", "-m", "deepfake_detection"]
        if module
        else [str(Path(sys.executable).with_name("deepfake-detection"))]
    )
    subprocess.run(
        [*launcher, "--help"], cwd=tmp_path, check=True, capture_output=True, text=True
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


def test_ui_subcommand_delegates_without_its_own_parser(monkeypatch, tmp_path):
    from types import SimpleNamespace

    seen = []

    def create(path, *, download_missing):
        seen.append((path, download_missing))
        return SimpleNamespace(launch=lambda: seen.append("launched"))

    monkeypatch.setattr("deepfake_detection.web_ui.build_interface", create)
    path = tmp_path / "custom.yaml"
    main(["ui", "--config", str(path), "--download-weights"])
    assert seen == [(path, True), "launched"]


def test_dataset_command_without_checkout_requests_config(
    tmp_path, monkeypatch, capsys
):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit) as error:
        main(["evaluate"])
    assert error.value.code == 2
    assert "--config PATH" in capsys.readouterr().err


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


def test_bundled_prediction_defaults_work_without_checkout(tmp_path, monkeypatch):
    from deepfake_detection import InferenceService
    from deepfake_detection.settings import load_config

    model = build_model(DetectorSettings(architecture="efficientformerv2_s1"))
    weights = tmp_path / "weights/efficientformerv2_s1.pth"
    weights.parent.mkdir()
    torch.save(model.state_dict(), weights)
    image = tmp_path / "one.png"
    Image.new("RGB", (64, 64), "red").save(image)
    # A cwd-relative config must not shadow the installed default resource.
    (tmp_path / "config").mkdir()
    (tmp_path / "config/predict.yaml").write_text("invalid: config")
    monkeypatch.chdir(tmp_path)
    assert load_config().selection == ["efficientformerv2_s1"]
    expected = (
        InferenceService.from_config(device="cpu")
        .predict(image, gradcam=False)
        .predictions[0]
        .to_dict()
    )
    result = subprocess.run(
        [
            sys.executable,
            "-I",
            "-m",
            "deepfake_detection",
            "predict",
            "--image",
            str(image),
            "--device",
            "cpu",
            "--no-cam",
        ],
        cwd=tmp_path,
        check=True,
        capture_output=True,
        text=True,
        env={**os.environ, "OMP_NUM_THREADS": "2"},
    )
    payload = json.loads(result.stdout)
    assert payload["predictions"] == [expected]
    assert Path(payload["exports"]["metadata"]).is_file()
