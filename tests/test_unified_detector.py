import json

import pytest
import torch
from PIL import Image
from torchvision.datasets import ImageFolder

from deepfake_detection import InferenceService
from deepfake_detection.detector import LoadedDetector
from deepfake_detection.images import open_rgb
from orchestration.orchestrator import orchestrate


def test_image_and_dataset_use_identical_runtime(tmp_path, monkeypatch):
    def build(*args, **kwargs):
        torch.manual_seed(3)
        return torch.nn.Sequential(
            torch.nn.Conv2d(3, 2, 1), torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten()
        )

    monkeypatch.setattr("deepfake_detection.detector.build_model", build)
    weights = tmp_path / "weights.ckpt"
    torch.save(
        {"model": build().state_dict(), "class_to_idx": {"fake": 0, "real": 1}}, weights
    )
    for label in ("fake", "real"):
        folder = tmp_path / "data/test" / label
        folder.mkdir(parents=True)
        exif = Image.Exif()
        exif[274] = 6
        Image.new("RGB", (80, 48), "red").save(folder / "one.jpg", exif=exif)
    config = {
        "device": "cpu",
        "data": {"root": str(tmp_path / "data"), "img_size": 32},
        "defaults": {"inference": {"num_workers": 0}},
        "models": {
            "one": {
                "model": {"id": "resnet18"},
                "inference": {"weights": str(weights)},
                "output_dir": str(tmp_path / "runs"),
            }
        },
    }
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    service = InferenceService.from_config(path)
    image = tmp_path / "data/test/fake/one.jpg"
    prediction = service.predict(image, gradcam=False).predictions[0]
    expected = torch.tensor([score.probability for score in prediction.scores])
    observed = []

    def evaluate(detector, loader, *args):
        assert isinstance(detector, LoadedDetector)
        assert loader.dataset.loader is open_rgb
        tensor, _ = loader.dataset[0]
        torch.testing.assert_close(
            detector.probabilities(tensor.unsqueeze(0))[0], expected, rtol=0, atol=0
        )
        observed.append(True)
        return {"accuracy": 1.0}

    monkeypatch.setattr("orchestration.evaluation.evaluate_classifier", evaluate)
    orchestrate(path, mode="inference")
    assert observed == [True]
    assert isinstance(
        ImageFolder(tmp_path / "data/test", loader=open_rgb)[0][0], Image.Image
    )


def test_shared_probabilities_reject_invalid_logits():
    model = torch.nn.Linear(2, 2)
    detector = LoadedDetector(
        "one", "one", model, None, False, {0: "fake", 1: "real"}, torch.device("cpu")
    )
    with torch.no_grad():
        model.weight.fill_(float("nan"))
    with pytest.raises(ValueError, match="finite logits"):
        detector.probabilities(torch.ones(2, 2))
