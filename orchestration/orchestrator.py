"""Unified orchestrator for training and inference using config-driven models."""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from uuid import uuid4

import torch
from rich.console import Console

from .config import ResolvedModelConfig as ResolvedModelConfig
from .config import load_config as load_config
from .config import merge_model_config as merge_model_config

# Re-export the existing config API for callers of earlier releases.
from .config import select_models
from .config_schema import TrainingConfig
from .engine import run_inference, train_model
from .runtime import RunContext

console = Console(stderr=True)


# ---------------------------------------------------------------------------
# Run context creation
# ---------------------------------------------------------------------------


def create_run_context(
    model_cfg: ResolvedModelConfig,
    device: torch.device,
    seed: int | None,
    data_cfg=None,
) -> RunContext:
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f") + "-" + uuid4().hex[:8]
    run_dir = (model_cfg.output_dir / timestamp).expanduser().resolve()
    checkpoints_dir = run_dir / "checkpoints"
    logs_dir = run_dir / "logs"
    plots_dir = run_dir / "plots"
    run_dir.mkdir(parents=True, exist_ok=False)
    for path in (checkpoints_dir, logs_dir, plots_dir):
        path.mkdir(parents=True, exist_ok=True)

    snapshot = {
        "model": model_cfg.name,
        "effective_device": str(device),
        "seed": seed,
        "data": data_cfg.model_dump() if data_cfg is not None else None,
        "model_fingerprint": model_cfg.model_fingerprint,
        "model_cfg": model_cfg.model.__dict__,
        "training": model_cfg.training.model_dump(),
        "inference": model_cfg.inference.model_dump(),
        "transforms": model_cfg.transforms.model_dump(),
        "num_classes": model_cfg.num_classes,
    }
    with (run_dir / "config_snapshot.json").open("w", encoding="utf-8") as handle:
        json.dump(snapshot, handle, indent=2)

    return RunContext(
        model_name=model_cfg.name,
        run_dir=run_dir,
        checkpoints_dir=checkpoints_dir,
        logs_dir=logs_dir,
        plots_dir=plots_dir,
        device=device,
        seed=seed,
    )


# ---------------------------------------------------------------------------
# Main dispatch
# ---------------------------------------------------------------------------


def orchestrate(
    config_path: Path,
    *,
    mode: str,
    models=None,
    device_override: str | None = None,
    resume_path: Path | None = None,
) -> None:
    cfg = load_config(config_path)

    if mode not in {"training", "inference"}:
        raise ValueError(f"Unknown mode {mode!r}")
    if not cfg.data.root.strip():
        raise ValueError(
            "Training/evaluation requires an explicit dataset root; prediction configs are dataset-free"
        )
    names = select_models(
        cfg.selection if models is None else models, tuple(cfg.models)
    )
    if resume_path is not None and (mode != "training" or len(names) != 1):
        raise ValueError("--resume requires exactly one training model")
    device_str = device_override or cfg.device or "cuda"
    if device_str.startswith("cuda") and not torch.cuda.is_available():
        console.print("[yellow]CUDA requested but unavailable; using CPU[/]")
        device_str = "cpu"
    device = torch.device(device_str)

    for name in names:
        resolved = merge_model_config(
            name, cfg=cfg.models[name], defaults=cfg.defaults, data_cfg=cfg.data
        )
        if resume_path is not None:
            resolved.training = TrainingConfig.model_validate(
                {**resolved.training.model_dump(), "resume": str(resume_path)}
            )
        run_context = create_run_context(resolved, device, cfg.seed, cfg.data)
        engine_cfg = resolved.to_engine_config()

        if mode == "training":
            console.rule(f"[bold]Training {name}")
            metrics = train_model(
                run_context=run_context, data_cfg=cfg.data, model_cfg=engine_cfg
            )
        elif mode == "inference":
            console.rule(f"[bold]Inference {name}")
            weights = (
                Path(engine_cfg.inference.weights).expanduser()
                if engine_cfg.inference.weights
                else None
            )
            metrics = run_inference(
                run_context=run_context,
                data_cfg=cfg.data,
                model_cfg=engine_cfg,
                weights_path=weights,
            )
        else:
            raise ValueError(f"Unknown mode '{mode}'")

        metrics_path = run_context.logs_dir / "metrics.json"
        with metrics_path.open("w", encoding="utf-8") as handle:
            json.dump(metrics, handle, indent=2)
        console.print(f"[green]✓ Saved metrics[/] to {metrics_path}")


def run_cli() -> None:
    parser = argparse.ArgumentParser(description="DeepfakeDetection orchestrator")
    parser.add_argument("--mode", choices=["training", "inference"], default="training")
    parser.add_argument("--config", type=Path)
    args = parser.parse_args()

    config_path = args.config
    if config_path is None:
        default = Path(
            "config/train.yaml" if args.mode == "training" else "config/inference.yaml"
        )
        config_path = default

    orchestrate(config_path.resolve(), mode=args.mode)


if __name__ == "__main__":
    run_cli()
