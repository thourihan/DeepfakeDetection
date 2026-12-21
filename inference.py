"""Image inference through the public service, plus legacy labeled evaluation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run deepfake image inference or labeled dataset evaluation"
    )
    parser.add_argument("--config", type=Path, default=Path("config/inference.yaml"))
    parser.add_argument(
        "--image", type=Path, nargs="+", help="One or more images; no dataset required"
    )
    parser.add_argument(
        "--models", nargs="+", help="Override the configured model selection"
    )
    parser.add_argument("--device", help="Device override, e.g. cpu or cuda")
    parser.add_argument(
        "--no-cam", action="store_true", help="Return scores without Grad-CAM"
    )
    parser.add_argument(
        "--download-weights",
        action="store_true",
        help="Download missing compatible release weights",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/inference"))
    args = parser.parse_args()
    if args.image:
        from deepfake_detection import InferenceService
        from deepfake_detection.visualization import save_result

        service = InferenceService.from_config(
            args.config,
            models=args.models,
            device=args.device,
            download_missing=args.download_weights,
        )
        for result in service.predict_many(args.image, gradcam=not args.no_cam):
            paths = save_result(result, args.output_dir)
            print(json.dumps({**result.to_dict(), "exports": paths}))
    else:
        if args.models or args.device or args.no_cam:
            parser.error("--models, --device, and --no-cam require --image")
        if args.download_weights:
            from orchestration.weights import download_config_weights

            download_config_weights(args.config, missing_only=True)
        from orchestration.orchestrator import orchestrate

        orchestrate(args.config.resolve(), mode="inference")


if __name__ == "__main__":
    main()
