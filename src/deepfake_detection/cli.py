"""Explicit installed commands; imports stay lazy until a command is selected."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _selection(parser):
    parser.add_argument("--config", type=Path)
    parser.add_argument("--models", nargs="+")


def _frames_dir(args) -> Path:
    """The prepared frames to train or benchmark on; prepares the default set if none is given."""
    if args.frames is not None:
        return args.frames
    from .video_dataset import prepare_genvidbench

    return Path(prepare_genvidbench(args.data_root, "diverse-normalized").data.root)


def main(argv: list[str] | None = None) -> None:
    from .detectors import DEFAULT_DETECTOR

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
    clip = commands.add_parser(
        "predict-video", help="Score a video with a trained detector"
    )
    clip.add_argument("video", type=Path)
    clip.add_argument(
        "--detector",
        default=DEFAULT_DETECTOR,
        help="Built-in name or a detector directory (detector.json + head.npz)",
    )
    clip.add_argument("--frames", type=int, help="Default: the detector's own setting")
    clip.add_argument("--aggregation", help="Default: the detector's own setting")
    clip.add_argument(
        "--threshold", type=float, help="Default: the detector's own cutoff"
    )
    clip.add_argument("--device", default="cuda")
    detector = commands.add_parser(
        "train-detector",
        help="Fit a frozen-backbone video detector from prepared GenVidBench frames",
    )
    detector.add_argument(
        "--frames", type=Path, help="Prepared frames directory (default: prepare it)"
    )
    detector.add_argument(
        "--data-root", type=Path, default=Path("data"), help="Used to prepare frames"
    )
    detector.add_argument("--output", type=Path, required=True)
    detector.add_argument("--name")
    detector.add_argument("--backbone", default="vit_base_patch16_clip_224.openai")
    detector.add_argument("--limit", action="append", default=[], help="Known weakness")
    detector.add_argument("--license", default="", help="License note for the detector")
    detector.add_argument(
        "--hold-out",
        action="append",
        default=[],
        help="Leave this generator out of training and validation; repeat for several",
    )
    detector.add_argument("--device", default="cuda")
    bench = commands.add_parser(
        "benchmark-video",
        help="Score video detectors on the same prepared frames, per generator",
    )
    bench.add_argument(
        "--detector",
        nargs="+",
        default=[DEFAULT_DETECTOR],
        help="Built-in names or detector directories",
    )
    bench.add_argument("--frames", type=Path, help="Prepared frames (default: prepare)")
    bench.add_argument("--data-root", type=Path, default=Path("data"))
    bench.add_argument("--device", default="cuda")
    bench.add_argument(
        "--extra-frames",
        type=Path,
        nargs="+",
        default=[],
        help="More prepared directories; adds cross-source false alarms",
    )
    bench.add_argument("--output", type=Path, help="Also write the full report as JSON")
    prepare = commands.add_parser(
        "prepare-clips", help="Prepare frames from any folder of videos"
    )
    prepare.add_argument("clips", type=Path)
    prepare.add_argument("--output", type=Path, required=True)
    prepare.add_argument("--source", required=True, help="Name of the collection")
    prepare.add_argument("--label", choices=("real", "fake"), required=True)
    prepare.add_argument("--generator", help="Required for fake clips")
    prepare.add_argument("--split", choices=("train", "val", "test"))
    prepare.add_argument("--limit", type=int, help="Deterministic subset of this size")
    prepare.add_argument(
        "--max-side", type=int, help="Shrink every clip to this size first"
    )
    evaluate = commands.add_parser("evaluate", help="Evaluate a labeled dataset")
    _selection(evaluate)
    evaluate.add_argument("--device")
    evaluate.add_argument("--download-weights", action="store_true")
    train = commands.add_parser("train", help="Train or explicitly resume detectors")
    _selection(train)
    train.add_argument("--device")
    train.add_argument(
        "--recipe",
        choices=[
            "genvidbench-fast",
            "genvidbench-finetune",
            "genvidbench-large",
            "genvidbench-multigen",
            "genvidbench-diverse",
        ],
        help="Prepare the pinned small video subset and train a cached-feature baseline",
    )
    train.add_argument(
        "--normalized-clips",
        action="store_true",
        help="--recipe genvidbench-fast/-finetune: use frames from clips re-encoded through one fixed chain",
    )
    train.add_argument(
        "--architecture",
        help="--recipe only: override the recipe's architecture (for example timm:efficientnet_b3)",
    )
    train.add_argument(
        "--data-root",
        type=Path,
        default=None,
        help="Dataset download/preparation root for --recipe",
    )
    train.add_argument(
        "--resume",
        type=Path,
        help="One explicit complete training checkpoint (single model only)",
    )
    weights = commands.add_parser(
        "weights", help="Prepare and verify pinned release weights"
    )
    _selection(weights)
    ui = commands.add_parser("ui", help="Launch the optional browser interface")
    ui.add_argument("--config", type=Path)
    ui.add_argument("--download-weights", action="store_true")
    ui.add_argument(
        "--host", default="127.0.0.1", help="Bind address (default: 127.0.0.1)"
    )
    ui.add_argument(
        "--port", type=int, default=8765, help="Listen port (default: 8765)"
    )
    ui.add_argument(
        "--allowed-host",
        action="append",
        default=[],
        help="Additional exact hostname/IP accepted by the studio; repeat as needed",
    )
    args = parser.parse_args(argv)
    if args.command == "ui":
        if not 1 <= args.port <= 65535:
            parser.error("--port must be between 1 and 65535")
        if args.host in {"0.0.0.0", "::"} and not args.allowed_host:
            parser.error(
                "Wildcard binding needs --allowed-host with the server's actual hostname/IP"
            )
        from .studio import launch

        launch(
            args.config,
            download_missing=args.download_weights,
            host=args.host,
            port=args.port,
            allowed_hosts=args.allowed_host,
        )
    elif args.command == "predict-video":
        from dataclasses import asdict

        from .detectors import build_scorer, load_spec
        from .runtime import resolve_device
        from .video import predict_video

        try:
            spec, base = load_spec(args.detector)
        except ValueError as error:
            parser.error(str(error))
        from .clips import prepared

        with prepared(args.video, spec.normalize_clips) as video:
            verdict = predict_video(
                video,
                build_scorer(spec, base, str(resolve_device(args.device))),
                count=args.frames or spec.frames,
                rule=args.aggregation or spec.aggregation,
                threshold=spec.threshold if args.threshold is None else args.threshold,
            )
        print(
            json.dumps(
                {**asdict(verdict), "detector": spec.name, "license": spec.license}
            )
        )
    elif args.command == "train-detector":
        from .detectors import train_frozen_head
        from .runtime import resolve_device

        frames = _frames_dir(args)
        spec = train_frozen_head(
            frames,
            args.output,
            backbone=args.backbone,
            name=args.name,
            device=str(resolve_device(args.device)),
            limits=tuple(args.limit),
            hold_out=tuple(args.hold_out),
            license=args.license,
        )
        print(
            json.dumps(
                {
                    "detector": spec.name,
                    "output": str(args.output),
                    "cutoff": spec.threshold,
                    **spec.trained_on,
                }
            )
        )
    elif args.command == "prepare-clips":
        from .video_sources import prepare_clips

        try:
            summary = prepare_clips(
                args.clips,
                args.output,
                source=args.source,
                label=args.label,
                generator=args.generator,
                split=args.split,
                limit=args.limit,
                max_side=args.max_side,
            )
        except ValueError as error:
            parser.error(str(error))
        print(json.dumps(summary))
    elif args.command == "benchmark-video":
        from .benchmark import benchmark_detector, format_cross_source, format_table
        from .runtime import resolve_device

        frames = _frames_dir(args)
        device = str(resolve_device(args.device))
        reports = []
        for reference in args.detector:
            try:
                reports.append(
                    benchmark_detector(
                        reference, frames, device, tuple(args.extra_frames)
                    )
                )
            except ValueError as error:
                parser.error(str(error))
        print(format_table(reports))
        if across := format_cross_source(reports):
            print(across)
        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(reports, indent=2))
    elif args.command == "predict":
        from . import InferenceService
        from .visualization import save_result

        service = InferenceService.from_config(
            args.config,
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
        from .weights import download_config_weights

        for path, downloaded in download_config_weights(
            args.config, models=args.models
        ):
            print(f"{'Downloaded' if downloaded else 'Verified existing'}: {path}")
    else:
        from .runtime import RunContext, resolve_device
        from .settings import DatasetSettings, TrainingConfig, load_config

        recipe = args.command == "train" and args.recipe is not None
        if args.command == "train" and args.data_root is not None and not recipe:
            parser.error("--data-root is only used with --recipe")
        if recipe and args.config is not None:
            parser.error("Use --recipe or --config, not both")
        path = args.config or Path(
            "config/train.yaml" if args.command == "train" else "config/inference.yaml"
        )
        if not recipe and not path.is_file() and args.config is None:
            parser.error(
                f"{args.command} needs --config PATH outside the checkout (a dataset configuration)"
            )
        if recipe:
            from .video_dataset import prepare_genvidbench

            profile = {
                "genvidbench-large": "large",
                "genvidbench-multigen": "multigen",
                "genvidbench-diverse": "diverse-normalized",
            }.get(args.recipe, "fast")
            if args.normalized_clips:
                if profile != "fast":
                    parser.error(
                        "--normalized-clips supports genvidbench-fast and genvidbench-finetune"
                    )
                profile = "fast-normalized"
            cfg = prepare_genvidbench(args.data_root or Path("data"), profile=profile)
            if args.recipe in {"genvidbench-finetune", "genvidbench-diverse"}:
                from .video_dataset import finetune_variant

                cfg = finetune_variant(cfg)
                if profile == "diverse-normalized":
                    next(iter(cfg.models.values())).output_dir = Path(
                        "runs/genvidbench-finetune-diverse"
                    )
            elif profile in {"large", "multigen"}:
                from .video_dataset import large_variant

                cfg = large_variant(cfg)
            if args.architecture or args.normalized_clips:
                model = next(iter(cfg.models.values()))
                if args.architecture:
                    model.architecture = args.architecture
                suffix = ("-norm" if args.normalized_clips else "") + (
                    "-" + args.architecture.split(":")[-1] if args.architecture else ""
                )
                model.output_dir = Path(str(model.output_dir) + suffix)
        else:
            cfg = load_config(path)
        if not isinstance(cfg, DatasetSettings) or not cfg.data.root.strip():
            raise ValueError("Training/evaluation requires an explicit dataset root")
        selected = cfg.selected(args.models)
        resume = args.resume if args.command == "train" else None
        if resume is not None and len(selected) != 1:
            raise ValueError("--resume requires exactly one training model")
        device = resolve_device(args.device or cfg.device)
        if args.command == "evaluate" and args.download_weights:
            from .weights import prepare_weights

            prepare_weights(selected, download_missing=True)
        if args.command == "train":
            from .training import train_model as run
        else:
            from .evaluation import evaluate_model as run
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
            if recipe:
                from .video_reporting import report_genvidbench

                report_genvidbench(context, cfg.data, settings)
