"""Explicit installed commands; imports stay lazy until a command is selected."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _selection(parser):
    parser.add_argument("--config", type=Path)
    parser.add_argument("--models", nargs="+")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="deepfake-detection",
        description="Deepfake image inference and Grad-CAM, with evaluation and training support",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    predict = commands.add_parser("predict", help="Predict images without a dataset")
    _selection(predict)
    predict.add_argument("--image", type=Path, nargs="+", required=True)
    predict.add_argument("--device")
    predict.add_argument("--no-cam", action="store_true")
    predict.add_argument("--download-weights", action="store_true")
    predict.add_argument("--output-dir", type=Path, default=Path("outputs/inference"))
    evaluate = commands.add_parser("evaluate", help="Evaluate a labeled dataset")
    _selection(evaluate)
    evaluate.add_argument("--device")
    evaluate.add_argument("--download-weights", action="store_true")
    train = commands.add_parser("train", help="Train or explicitly resume detectors")
    _selection(train)
    train.add_argument("--device")
    train.add_argument(
        "--resume",
        type=Path,
        help="One explicit complete training checkpoint (single model only)",
    )
    weights = commands.add_parser(
        "weights", help="Prepare and verify pinned release weights"
    )
    _selection(weights)
    args = parser.parse_args(argv)
    if args.command == "predict":
        from . import InferenceService
        from .visualization import save_result

        service = InferenceService.from_config(
            args.config or Path("config/predict.yaml"),
            models=args.models,
            device=args.device,
            download_missing=args.download_weights,
        )
        for result in service.predict_many(args.image, gradcam=not args.no_cam):
            paths = save_result(result, args.output_dir)
            print(
                json.dumps(
                    {
                        **result.to_dict(),
                        "effective_device": str(service.device),
                        "exports": paths,
                    }
                )
            )
    elif args.command == "weights":
        from orchestration.weights import download_config_weights

        for path, downloaded in download_config_weights(
            args.config or Path("config/predict.yaml"), models=args.models
        ):
            print(f"{'Downloaded' if downloaded else 'Verified existing'}: {path}")
    else:
        from orchestration.runtime import RunContext, resolve_device

        from .settings import DatasetSettings, TrainingConfig, load_config

        cfg = load_config(
            args.config
            or Path(
                "config/train.yaml"
                if args.command == "train"
                else "config/inference.yaml"
            )
        )
        if not isinstance(cfg, DatasetSettings) or not cfg.data.root.strip():
            raise ValueError("Training/evaluation requires an explicit dataset root")
        selected = cfg.selected(args.models)
        resume = args.resume if args.command == "train" else None
        if resume is not None and len(selected) != 1:
            raise ValueError("--resume requires exactly one training model")
        device = resolve_device(args.device or cfg.device)
        if args.command == "evaluate" and args.download_weights:
            from orchestration.weights import prepare_weights

            prepare_weights(selected, download_missing=True)
        if args.command == "train":
            from orchestration.training import train_model as run
        else:
            from orchestration.evaluation import evaluate_model as run
        for settings in selected.values():
            if resume is not None:
                settings = settings.model_copy(
                    update={
                        "training": TrainingConfig.model_validate(
                            {**settings.training.model_dump(), "resume": str(resume)}
                        )
                    }
                )
            context = RunContext.create(settings, cfg.data, device, cfg.seed)
            kwargs = (
                {"weights_path": Path(settings.weights) if settings.weights else None}
                if args.command == "evaluate"
                else {}
            )
            metrics = run(
                run_context=context, data_cfg=cfg.data, model_cfg=settings, **kwargs
            )
            (context.logs_dir / "metrics.json").write_text(
                json.dumps(metrics, indent=2), encoding="utf-8"
            )
            print(
                f"Saved metrics: {context.logs_dir / 'metrics.json'}", file=sys.stderr
            )


def legacy_inference(argv: list[str] | None = None) -> None:
    """One-release compatibility for historical no-image dataset evaluation."""
    argv = list(sys.argv[1:] if argv is None else argv)
    if (
        "--help" in argv
        or "-h" in argv
        or "--image" in argv
        or any(arg.startswith("--image=") for arg in argv)
    ):
        main(["predict", *argv])
        return
    print(
        "Deprecated: inference.py without --image evaluates a dataset; use deepfake-detection evaluate.",
        file=sys.stderr,
    )
    main(["evaluate", *argv])
