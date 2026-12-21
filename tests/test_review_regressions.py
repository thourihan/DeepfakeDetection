"""Behavioral regressions identified by the independent PR review."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
torch = pytest.importorskip("torch")


def test_custom_resolution_forward():
    from orchestration.model_factory import ModelBuildConfig, build_model

    model = build_model(
        ModelBuildConfig(id="efficientformerv2_s1", pretrained=False), 2, image_size=256
    ).eval()
    with torch.inference_mode():
        assert model(torch.zeros(1, 3, 256, 256)).shape == (1, 2)


def test_shared_resolution_precedence():
    from orchestration.model_factory import ModelBuildConfig, resolve_image_size

    model = ModelBuildConfig(id="resnet18")
    training, inference, data = (
        SimpleNamespace(img_size=None),
        SimpleNamespace(img_size=None),
        SimpleNamespace(img_size=128),
    )
    assert resolve_image_size(model, training, inference, data, train=True) == 128
    assert resolve_image_size(model, training, inference, data) == 128
    training.img_size = 160
    assert resolve_image_size(model, training, inference, data) == 160
    inference.img_size = 192
    assert resolve_image_size(model, training, inference, data) == 192
    assert resolve_image_size(model, training, inference, data, train=True) == 160


def test_one_class_evaluation_rejected(tmp_path):
    from PIL import Image

    from orchestration.orchestrator import orchestrate

    path = tmp_path / "data/test/real"
    path.mkdir(parents=True)
    Image.new("RGB", (32, 32)).save(path / "real.png")
    weights = tmp_path / "weights.pth"
    torch.save(torch.nn.Linear(2, 2).state_dict(), weights)
    cfg = {
        "device": "cpu",
        "data": {"root": str(tmp_path / "data")},
        "models": {
            "test": {
                "model": {"id": "resnet18"},
                "inference": {"weights": str(weights)},
                "output_dir": str(tmp_path / "runs"),
            }
        },
    }
    config = tmp_path / "config.json"
    config.write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match="Class count mismatch"):
        orchestrate(config, mode="inference")


def test_validation_threshold_metrics_and_plots(tmp_path):
    from orchestration.evaluation import evaluate_classifier

    class Scores(torch.nn.Module):
        def forward(self, x):
            return torch.stack((1 - x, x), dim=1).log()

    class Samples(torch.utils.data.Dataset):
        classes = ["fake", "real"]

        def __init__(self, scores):
            self.scores = scores

        def __len__(self):
            return 4

        def __getitem__(self, i):
            return torch.tensor(self.scores[i]), torch.tensor(i // 2)

    # Both classes are below 0.5: validation calibration must improve over argmax.
    validation = torch.utils.data.DataLoader(
        Samples([0.1, 0.2, 0.3, 0.4]), batch_size=4
    )
    testing = torch.utils.data.DataLoader(
        Samples([0.05, 0.15, 0.35, 0.45]), batch_size=4
    )
    ctx = SimpleNamespace(plots_dir=tmp_path, logs_dir=tmp_path)
    result = evaluate_classifier(
        Scores(), testing, validation, torch.device("cpu"), ctx, "test", "test"
    )
    assert result["threshold"] == pytest.approx(0.202)
    assert result["accuracy"] == 1.0
    assert result["roc_auc"] == 1.0
    assert result["confusion_matrix"] == [[2, 0], [0, 2]]
    assert (tmp_path / "confusion_matrix.png").is_file()
    assert (tmp_path / "roc_curve.png").is_file()
    assert json.loads((tmp_path / "metrics.jsonl").read_text()) == result


def test_mixed_resolution_gradcam_panels(tmp_path, monkeypatch):
    from PIL import Image
    from torchvision import transforms

    import web_ui
    from orchestration.model_factory import ModelBuildConfig, build_model

    model = build_model(ModelBuildConfig(id="resnet18", pretrained=False), 2).eval()
    bundles = [
        web_ui.ModelBundle(
            str(size),
            str(size),
            model,
            transforms.Compose(
                [transforms.Resize((size, size)), transforms.ToTensor()]
            ),
            False,
            torch.device("cpu"),
            web_ui._resolve_cam_target(model),
        )
        for size in (64, 96)
    ]
    monkeypatch.setattr(web_ui, "MODEL_CACHE", bundles)
    monkeypatch.setattr(web_ui, "EXPORT_DIR", tmp_path)
    output, summary = web_ui.predict_and_visualize(Image.new("RGB", (128, 128), "red"))
    assert output.shape == (192, 384, 3)
    assert "64:" in summary and "96:" in summary
