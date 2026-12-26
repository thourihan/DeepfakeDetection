"""The video benchmark protocol and the detector training command, on tiny synthetic frames."""

import json

import numpy as np
import pytest
from PIL import Image
from torch import nn

from deepfake_detection import benchmark, detectors
from deepfake_detection.cli import main


class Toy(nn.Module):
    """Features are the per-channel means, repeated: separable by image brightness."""

    num_features = 6
    pretrained_cfg = {  # noqa: RUF012
        "mean": (0.5, 0.5, 0.5),
        "std": (0.5, 0.5, 0.5),
        "input_size": (3, 8, 8),
    }

    def forward(self, x):
        return x.mean((2, 3)).repeat(1, 2)


@pytest.fixture
def frames(tmp_path, monkeypatch):
    """real = dark, fakes = bright (gen_a, gen_b in train/val; gen_c only in test)."""
    monkeypatch.setattr(
        "timm.create_model", lambda name, pretrained, num_classes: Toy()
    )
    rng = np.random.default_rng(0)
    rows = []

    def add(split, label, generator, count):
        for i in range(count):
            paths = []
            for j in range(2):
                level = (200 if label == "fake" else 50) + int(rng.integers(-30, 30))
                path = f"{split}/{label}/{generator}-{i}-{j}.png"
                (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
                Image.new("RGB", (16, 16), (level, level, level)).save(tmp_path / path)
                paths.append({"path": path})
            rows.append(
                {
                    "video_id": f"{generator}/{split}{i}",
                    "split": split,
                    "label": label,
                    "generator": generator,
                    "frames": paths,
                }
            )

    for split, count in (("train", 12), ("val", 8), ("test", 8)):
        add(split, "real", "vript", count)
    for generator in ("gen_a", "gen_b"):
        add("train", "fake", generator, 6)
        add("val", "fake", generator, 8)
    add("test", "fake", "gen_c", 8)
    (tmp_path / "manifest.json").write_text(
        json.dumps({"recipe": {"normalized_clips": {"size": 8}}, "videos": rows})
    )
    return tmp_path


def test_train_detector_selects_on_validation_and_records_what_it_saw(frames, tmp_path):
    out = tmp_path / "det"
    spec = detectors.train_frozen_head(
        frames, out, backbone="toy", name="toy-probe", hold_out=("gen_b",)
    )
    assert spec.trained_on["fake_generators"] == ["gen_a"]
    assert spec.trained_on["held_out"] == ["gen_b"]
    assert spec.trained_on["videos"] == {"real": 12, "fake": 6}
    assert spec.normalize_clips and 0 < spec.threshold < 1
    assert (out / "head.npz").is_file() and (out / "detector.json").is_file()
    with pytest.raises(ValueError, match="Unknown generator"):
        detectors.train_frozen_head(frames, out, backbone="toy", hold_out=("nope",))


def test_benchmark_reports_per_generator_and_marks_seen_generators(frames, tmp_path):
    out = tmp_path / "det"
    detectors.train_frozen_head(frames, out, backbone="toy", hold_out=("gen_b",))
    report = benchmark.benchmark_detector(out, frames)
    assert set(report["generators"]) == {"gen_a", "gen_b", "gen_c"}
    seen = {k: v["seen_in_training"] for k, v in report["generators"].items()}
    assert seen == {"gen_a": True, "gen_b": False, "gen_c": False}
    assert report["generators"]["gen_a"]["split"] == "val"
    assert report["generators"]["gen_c"]["split"] == "test"
    for entry in report["generators"].values():
        low, high = entry["auc_ci95"]
        assert 0.9 <= entry["auc"] <= 1.0 and low <= entry["auc"] <= high
    assert report["ms_per_frame"] > 0
    assert "| gen_b | no |" in benchmark.format_table([report])


def test_cutoff_comes_from_validation_only(frames, tmp_path):
    out = tmp_path / "det"
    detectors.train_frozen_head(frames, out, backbone="toy")
    base = benchmark.benchmark_detector(out, frames)["val_cutoff"]
    for path in (frames / "test").rglob("*.png"):  # invert every test image
        with Image.open(path) as image:
            inverted = Image.eval(image.convert("RGB"), lambda v: 255 - v)
        inverted.save(path)
    assert benchmark.benchmark_detector(out, frames)["val_cutoff"] == base


def test_cli_trains_then_benchmarks_and_writes_json(frames, tmp_path, capsys):
    out, report = tmp_path / "det", tmp_path / "report.json"
    main(
        [
            "train-detector", "--frames", str(frames), "--output", str(out),
            "--backbone", "toy", "--device", "cpu", "--hold-out", "gen_b",
            "--limit", "toy data",
        ]
    )  # fmt: skip
    summary = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert summary["fake_generators"] == ["gen_a"]
    main(
        [
            "benchmark-video", "--frames", str(frames), "--detector", str(out),
            "--device", "cpu", "--output", str(report),
        ]
    )  # fmt: skip
    assert "| gen_a | yes |" in capsys.readouterr().out
    assert (
        json.loads(report.read_text())[0]["generators"]["gen_c"]["seen_in_training"]
        is False
    )
    assert json.loads((out / "detector.json").read_text())["limits"] == ["toy data"]
