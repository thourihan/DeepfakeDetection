import json

import pytest
import torch
from pydantic import ValidationError

from deepfake_detection.runtime import (
    CheckpointManager,
    apply_seed,
    capture_rng,
    restore_rng,
)
from deepfake_detection.settings import TrainingConfig

from .support import run_dataset


@pytest.mark.parametrize("resume", [True, False, "auto", "true", "", "yes"])
def test_resume_requires_explicit_path(resume):
    with pytest.raises(ValidationError, match="explicit checkpoint"):
        TrainingConfig(resume=resume)


def test_rng_restores_python_numpy_and_torch():
    import random

    import numpy as np

    apply_seed(3)
    state = capture_rng()
    expected = (random.random(), np.random.rand(), torch.rand(3))
    apply_seed(9)
    restore_rng(state)
    assert (random.random(), np.random.rand()) == expected[:2]
    torch.testing.assert_close(torch.rand(3), expected[2], rtol=0, atol=0)


class Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.features = torch.nn.Sequential(
            torch.nn.Conv2d(3, 2, 1),
            torch.nn.AdaptiveAvgPool2d(1),
            torch.nn.Flatten(),
            torch.nn.Dropout(0.2),
        )
        self.fc = torch.nn.Linear(2, 2)
        self._deepfake_architecture = "timm:resnet18"

    def forward(self, x):
        return self.fc(self.features(x))


@pytest.mark.parametrize("strategy", ["finetune", "linear_probe"])
def test_interrupted_resume_matches_uninterrupted(
    tmp_path, make_dataset, write_config, monkeypatch, strategy
):
    monkeypatch.setattr(
        "deepfake_detection.training.build_model", lambda *a, **kw: Tiny()
    )
    make_dataset(tmp_path / "data")
    path = tmp_path / "config.json"

    def config(output):
        write_config(
            path,
            data_root=tmp_path / "data",
            output_root=output,
            epochs=3,
            warmup_epochs=1 if strategy == "finetune" else 0,
        )
        raw = json.loads(path.read_text())
        raw["defaults"]["training"].update(
            batch_size=3, accum_steps=2, strategy=strategy
        )
        path.write_text(json.dumps(raw))
        return raw

    config(tmp_path / "full")
    run_dataset(path, mode="training")
    full_path = next((tmp_path / "full").rglob("latest.ckpt"))
    full = torch.load(full_path, weights_only=True)
    config(tmp_path / "partial")
    save = CheckpointManager.save

    def interrupted(self, **kwargs):
        result = save(self, **kwargs)
        if kwargs["epoch"] == 0:
            raise InterruptedError(
                "simulated process interruption after epoch checkpoint"
            )
        return result

    monkeypatch.setattr(CheckpointManager, "save", interrupted)
    with pytest.raises(InterruptedError):
        run_dataset(path, mode="training")
    checkpoint = next((tmp_path / "partial").rglob("latest.ckpt"))
    monkeypatch.setattr(CheckpointManager, "save", save)
    raw = config(tmp_path / "resumed")
    raw["defaults"]["training"]["resume"] = str(checkpoint)
    # Initialization flags must not change resume topology identity.
    raw["defaults"]["model"]["pretrained"] = True
    path.write_text(json.dumps(raw))
    from deepfake_detection import training

    original_epoch = training._run_epoch
    calls = []

    def tracked_epoch(*args, **kwargs):
        calls.append(1)
        return original_epoch(*args, **kwargs)

    monkeypatch.setattr(training, "_run_epoch", tracked_epoch)
    run_dataset(path, mode="training")
    assert len(calls) == 2, "resume must not rerun warmup or completed epochs"
    resumed = torch.load(
        next((tmp_path / "resumed").rglob("latest.ckpt")), weights_only=True
    )
    for name, value in full["model"].items():
        torch.testing.assert_close(resumed["model"][name], value, rtol=0, atol=0)
    for key in (
        "epoch",
        "best_metric",
        "best_epoch",
        "epochs_no_improve",
        "scheduler",
        "scaler",
    ):
        assert resumed[key] == full[key]
    torch.testing.assert_close(
        resumed["rng"]["torch"], full["rng"]["torch"], rtol=0, atol=0
    )
    assert resumed["optimizer"]["param_groups"] == full["optimizer"]["param_groups"]
    for state_id, values in full["optimizer"]["state"].items():
        for key, value in values.items():
            torch.testing.assert_close(
                resumed["optimizer"]["state"][state_id][key], value, rtol=0, atol=0
            )
    snapshots = list((tmp_path / "resumed").rglob("config_snapshot.json"))
    snapshot = json.loads(snapshots[0].read_text())
    assert snapshot["effective_device"] == "cpu"
    assert snapshot["seed"] == raw["seed"]


def test_run_directories_do_not_collide(tmp_path, write_config):
    from deepfake_detection.runtime import RunContext
    from deepfake_detection.settings import load_config

    path = tmp_path / "cfg.json"
    write_config(path, data_root=tmp_path / "data", output_root=tmp_path / "runs")
    config = load_config(path)
    name = config.selection[0]
    settings = config.models[name]
    first = RunContext.create(settings, config.data, torch.device("cpu"), 1)
    second = RunContext.create(settings, config.data, torch.device("cpu"), 1)
    assert first.run_dir != second.run_dir
    assert first.run_dir.is_dir() and second.run_dir.is_dir()


@pytest.mark.parametrize("problem", ["missing_rng", "changed_controls"])
def test_resume_rejects_incomplete_or_changed_training_state(tmp_path, problem):
    from types import SimpleNamespace

    from deepfake_detection.checkpoints import DetectorMetadata
    from deepfake_detection.transforms import TransformConfig

    model = Tiny()
    optimizer = torch.optim.AdamW(model.parameters())
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=3)
    scaler = torch.amp.GradScaler(enabled=False)
    metadata = DetectorMetadata(
        architecture="timm:resnet18",
        num_classes=2,
        image_size=32,
        preprocessing=TransformConfig(),
        class_to_idx={"fake": 0, "real": 1},
    )
    manager = CheckpointManager(
        SimpleNamespace(checkpoints_dir=tmp_path),
        fingerprint={"one": 1},
        metadata=metadata,
    )
    signature = {"epochs": 3}
    state = manager.save(
        epoch=0,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        scaler=scaler,
        best_metric=0.5,
        best_epoch=0,
        extra={
            "training_signature": signature,
            "epochs_no_improve": 0,
            "warmup_completed": True,
        },
    )
    if problem == "missing_rng":
        state.pop("rng")
        torch.save(state, manager.latest_path)
    with pytest.raises(ValueError, match="complete training state|mismatch"):
        manager.load(
            path=manager.latest_path,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            signature={"epochs": 4} if problem == "changed_controls" else signature,
        )


@pytest.mark.parametrize(
    "resume_case",
    ["continue", "already_stopped", "already_finished", "missing_best", "wrong_best"],
)
def test_resume_preserves_historical_best_weights(
    tmp_path, make_dataset, write_config, monkeypatch, resume_case
):
    monkeypatch.setattr(
        "deepfake_detection.training.build_model", lambda *a, **kw: Tiny()
    )
    evaluations = iter([1.0, 0.25, 0.25])
    monkeypatch.setattr(
        "deepfake_detection.training._evaluate",
        lambda *a, **kw: {"accuracy": next(evaluations), "loss": 1.0},
    )
    make_dataset(tmp_path / "data")
    path = tmp_path / "config.json"
    write_config(
        path, data_root=tmp_path / "data", output_root=tmp_path / "original", epochs=3
    )
    raw = json.loads(path.read_text())
    if resume_case == "already_stopped":
        raw["defaults"]["training"]["early_stop_patience"] = 1
    path.write_text(json.dumps(raw))
    save = CheckpointManager.save
    if resume_case in {"continue", "missing_best", "wrong_best"}:

        def interrupt_after_second_epoch(self, **kwargs):
            result = save(self, **kwargs)
            if kwargs["epoch"] == 1:
                raise InterruptedError("stop after the second checkpoint")
            return result

        monkeypatch.setattr(CheckpointManager, "save", interrupt_after_second_epoch)
        with pytest.raises(InterruptedError):
            run_dataset(path, mode="training")
        monkeypatch.setattr(CheckpointManager, "save", save)
    else:
        run_dataset(path, mode="training")
    latest = next((tmp_path / "original").rglob("latest.ckpt"))
    best = latest.with_name("best.ckpt")
    original_best = torch.load(best, weights_only=True)
    original_latest = torch.load(latest, weights_only=True)
    assert original_best["epoch"] == original_latest["best_epoch"] == 0
    assert original_latest["epoch"] > 0
    assert any(
        not torch.equal(original_best["model"][key], value)
        for key, value in original_latest["model"].items()
    )
    raw["defaults"]["training"]["resume"] = str(latest)
    raw["models"]["model_under_test"]["output_dir"] = str(tmp_path / "resumed")
    path.write_text(json.dumps(raw))
    if resume_case in {"missing_best", "wrong_best"}:
        if resume_case == "missing_best":
            best.unlink()
        else:
            original_best["epoch"] = 99
            torch.save(original_best, best)
        with pytest.raises(ValueError, match="historical best|Historical best"):
            run_dataset(path, mode="training")
        assert not list((tmp_path / "resumed").rglob("best.ckpt"))
        return
    run_dataset(path, mode="training")
    preserved_path = next((tmp_path / "resumed").rglob("best.ckpt"))
    preserved = torch.load(preserved_path, weights_only=True)
    assert preserved["epoch"] == 0
    assert preserved["best_metric"] == 1.0
    for key, value in original_best["model"].items():
        torch.testing.assert_close(preserved["model"][key], value, rtol=0, atol=0)
    from deepfake_detection.runtime import load_inference_weights

    detector = Tiny()
    assert load_inference_weights(detector, preserved_path) == {"fake": 0, "real": 1}
