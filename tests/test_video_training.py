"""Small video recipe, split isolation, cached learning and checkpoint/CAM parity."""

from __future__ import annotations

import hashlib
import json
import shutil
import zipfile
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from deepfake_detection import InferenceService
from deepfake_detection import video_dataset as module
from deepfake_detection.cli import main
from deepfake_detection.runtime import RunContext, apply_seed
from deepfake_detection.settings import DataConfig, DetectorSettings, TrainingConfig
from deepfake_detection.training import train_model
from deepfake_detection.video_reporting import video_scores


def labels():
    lines = []
    for index in range(150):
        for scene in (1, 2):
            lines.append(f"Pair1/vript/source{index}-Scene-{scene:03}.mp4 0")
        for generator in ("ms", "pika"):
            lines.append(f"Pair1/{generator}/{generator}-prompt{index}.mp4 1")
    return "\n".join(lines)


def available(text):
    result = {name: {} for name in module.ARCHIVES}
    for line in text.splitlines():
        path = Path(line.split()[0])
        result[path.parts[1]][path.name] = str(path)
    return result


def test_protocol_is_source_disjoint_balanced_and_generator_held_out():
    text = labels()
    rows = module.select_videos(
        text, available(text), {"train": 10, "val": 5, "test": 5}
    )
    assert len(rows) == 40
    assert len({row["group"] for row in rows}) == 40
    for split, count in (("train", 10), ("val", 5), ("test", 5)):
        subset = [row for row in rows if row["split"] == split]
        assert sum(row["label"] == "fake" for row in subset) == count
        assert sum(row["label"] == "real" for row in subset) == count
        assert {row["generator"] for row in subset} == {
            "vript",
            "pika" if split == "test" else "ms",
        }
    assert rows == module.select_videos(
        "\n".join(reversed(text.splitlines())),
        available(text),
        {"train": 10, "val": 5, "test": 5},
    )


def test_missing_inputs_and_bad_labels_fail_before_training(tmp_path):
    with pytest.raises(FileNotFoundError, match="download"):
        module.prepare_genvidbench(tmp_path)
    with pytest.raises(ValueError, match="Unexpected label"):
        module.select_videos(
            labels().replace(".mp4 1", ".mp4 0"),
            available(labels()),
            {"train": 1, "val": 1, "test": 1},
        )
    with pytest.raises(ValueError, match="found 0"):
        module.select_videos(
            labels(),
            {name: {} for name in module.ARCHIVES},
            {"train": 1, "val": 1, "test": 1},
        )


@pytest.mark.integration
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_cached_probe_freezes_backbone_saves_full_model_and_supports_cam(
    tmp_path, make_dataset, device
):
    from deepfake_detection.catalog import build_model

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")

    data = DataConfig(root=str(tmp_path / "images"))
    make_dataset(Path(data.root), num_per_class=3, img_size=48)
    settings = DetectorSettings(
        architecture="mobilenetv4_conv_small",
        image_size=32,
        output_dir=tmp_path / "runs",
        name="small",
        training=TrainingConfig(
            strategy="linear_probe", epochs=2, batch_size=3, num_workers=0, lr=0.01
        ),
    )
    apply_seed(7)
    original = build_model(settings)
    initial = {name: value.clone() for name, value in original.state_dict().items()}
    context = RunContext.create(settings, data, torch.device(device), 7)
    train_model(run_context=context, data_cfg=data, model_cfg=settings)
    payload = torch.load(
        context.checkpoints_dir / "latest.ckpt", weights_only=True, map_location="cpu"
    )
    for name, value in initial.items():
        if not name.startswith("classifier."):
            torch.testing.assert_close(payload["model"][name], value, rtol=0, atol=0)
    assert not torch.equal(
        payload["model"]["classifier.weight"], initial["classifier.weight"]
    )
    log = [
        json.loads(line)
        for line in (context.logs_dir / "training.jsonl").read_text().splitlines()
    ]
    assert len(log) == 2 and np.isfinite(log[-1]["train_loss"])
    from deepfake_detection.settings import PredictSettings

    configured = settings.model_copy(
        update={"weights": str(context.checkpoints_dir / "latest.ckpt")}
    )
    service = InferenceService(
        PredictSettings(models={"small": configured}), device=device
    )
    image = Image.new("RGB", (64, 64), "red")
    score = service.predict(image, gradcam=False).predictions[0]
    cam = service.predict(image).predictions[0]
    assert cam.confidence == pytest.approx(score.confidence)
    assert cam.overlay.shape == (32, 32, 3)
    assert np.isfinite(cam.heatmap).all()


def test_video_aggregation_uses_labels_and_mean_frame_scores():
    rows = [
        {
            "video_id": "first",
            "group": "source",
            "generator": "ms",
            "label": "fake",
            "split": "test",
            "frames": [{"path": "a"}, {"path": "b"}],
        }
    ]
    result = video_scores(np.array([[0.1, 0.9], [0.3, 0.7]]), ["a", "b"], rows, 1)
    assert result[0]["fake_score"] == pytest.approx(0.8)
    with pytest.raises(KeyError):
        video_scores(np.array([[0.1, 0.9]]), ["a"], rows, 1)


@pytest.mark.integration
def test_one_command_prepares_trains_and_reports(tmp_path, monkeypatch):
    if shutil.which("7z") is None:
        pytest.skip("7z is required for the archive preparation integration test")
    import cv2

    text = labels()
    counts = {"train": 2, "val": 1, "test": 1}
    monkeypatch.setattr(module, "VIDEOS_PER_CLASS", counts)
    monkeypatch.setattr(module, "FRAMES_PER_VIDEO", 2)
    monkeypatch.setattr(
        module, "LABEL_SHA256", hashlib.sha256(text.encode()).hexdigest()
    )
    raw = tmp_path / "data/genvidbench/raw"
    label_path = raw / module.LABEL_FILE
    label_path.parent.mkdir(parents=True)
    label_path.write_text(text)
    rows = module.select_videos(text, available(text), counts)
    sources = {}
    for generator in module.ARCHIVES:
        path = tmp_path / f"{generator}.mp4"
        writer = cv2.VideoWriter(
            str(path), cv2.VideoWriter_fourcc(*"mp4v"), 4, (64, 48)
        )
        assert writer.isOpened()
        for number in range(12):
            writer.write(
                np.full(
                    (48, 64, 3),
                    (20 + number, 40, 200)
                    if generator == "vript"
                    else (200, 40, 20 + number),
                    dtype=np.uint8,
                )
            )
        writer.release()
        archive = raw / f"{generator}.zip"
        with zipfile.ZipFile(archive, "w") as output:
            for row in rows:
                if row["generator"] == generator:
                    output.write(path, arcname=f"folder/{row['filename']}")
        sources[generator] = (archive.name, archive.stat().st_size)
    monkeypatch.setattr(module, "ARCHIVES", sources)
    make_config = module.recipe_config

    def small_config(path):
        cfg = make_config(path)
        model = next(iter(cfg.models.values()))
        model.pretrained = False
        model.image_size = model.train_image_size = 32
        model.training.epochs = 2
        model.training.num_workers = model.num_workers = 0
        return cfg

    monkeypatch.setattr(module, "recipe_config", small_config)
    monkeypatch.chdir(tmp_path)
    main(
        [
            "train",
            "--recipe",
            "genvidbench-fast",
            "--data-root",
            str(tmp_path / "data"),
            "--device",
            "cpu",
        ]
    )
    prepared = tmp_path / "data/genvidbench/frames-v1"
    assert len(list(prepared.rglob("*.jpg"))) == len(rows) * 2
    assert not list(prepared.parent.glob("preparing-*"))
    metrics_path = next((tmp_path / "runs").rglob("video_metrics.json"))
    metrics = json.loads(metrics_path.read_text())
    assert metrics["threshold_source"] == "validation only"
    assert metrics["splits"]["test"]["generators"] == ["pika", "vript"]
    assert metrics["splits"]["test"]["videos"] == 2
    assert next((tmp_path / "runs").rglob("loss.png")).stat().st_size > 0
    prediction = next((tmp_path / "runs").rglob("predict.json"))
    service = InferenceService.from_config(prediction)
    assert (
        service.predict(next(prepared.rglob("*.jpg"))).predictions[0].overlay
        is not None
    )
    # A deleted prepared dataset is rebuilt from the frame cache without extraction.
    shutil.rmtree(prepared)
    monkeypatch.setattr(
        module, "_extract", lambda *args: pytest.fail("Re-extracted cached videos")
    )
    module.prepare_genvidbench(tmp_path / "data")
    assert len(list(prepared.rglob("*.jpg"))) == len(rows) * 2
    # Cache reuse must not invoke another archive extraction.
    monkeypatch.setattr(
        module, "_inventory", lambda *args: pytest.fail("Re-extracted prepared data")
    )
    module.prepare_genvidbench(tmp_path / "data")
    # A completed checkpoint can be reported without a new training log.
    latest = next((tmp_path / "runs").rglob("latest.ckpt"))
    main(
        [
            "train",
            "--recipe",
            "genvidbench-fast",
            "--data-root",
            str(tmp_path / "data"),
            "--device",
            "cpu",
            "--resume",
            str(latest),
        ]
    )
    reports = list((tmp_path / "runs").rglob("video_metrics.json"))
    assert len(reports) == 2
    assert all(
        json.loads(path.read_text())["splits"] == metrics["splits"] for path in reports
    )
    next(prepared.rglob("*.jpg")).unlink()
    with pytest.raises(FileNotFoundError, match="incomplete"):
        module.prepare_genvidbench(tmp_path / "data")


def test_finetune_variant_keeps_typed_settings(tmp_path):
    cfg = module.finetune_variant(module.recipe_config(tmp_path))
    model = next(iter(cfg.models.values()))
    assert isinstance(model.output_dir, Path)
    assert model.training.strategy == "finetune"
    assert model.training.monitor == "loss"
    assert model.train_preprocessing.random_flip is True


def test_multigen_selection_mixes_train_generators_and_holds_out_pika():
    fakes = ("ms", "t2vz", "vc2", "pika")
    lines, available = [], {name: set() for name in (*fakes, "vript")}
    for index in range(400):
        real = f"src{index}-Scene-001.mp4"
        lines.append(f"Pair1/vript/{real} 0")
        available["vript"].add(real)
        for name in fakes:
            fake = f"{name}-{index:04d}.mp4"
            lines.append(f"Pair1/{name}/{fake} 1")
            available[name].add(fake)
    counts = {"train": 20, "val": 5, "test": 5}
    rows = module.select_videos(
        "\n".join(lines),
        available,
        counts,
        1,
        ("ms", "t2vz", "vc2"),
    )
    train = {
        r["generator"] for r in rows if r["split"] == "train" and r["label"] == "fake"
    }
    assert train == {"ms", "t2vz", "vc2"}
    assert {
        r["generator"] for r in rows if r["split"] == "test" and r["label"] == "fake"
    } == {"pika"}
    assert "pika" not in {r["generator"] for r in rows if r["split"] != "test"}
