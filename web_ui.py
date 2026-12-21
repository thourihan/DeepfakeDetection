"""Gradio presentation adapter for the shared inference service."""

from __future__ import annotations

import argparse
from pathlib import Path

import gradio as gr
import numpy as np
from PIL import Image

from deepfake_detection import InferenceResult, InferenceService
from deepfake_detection.visualization import render_comparison, save_result

DEFAULT_CONFIG_PATH = Path("config/inference.yaml")
EXPORT_DIR = Path("outputs/cam_exports")
_SERVICE: InferenceService | None = None


def initialize_from_config(
    config_path: Path, *, download_missing: bool = False
) -> InferenceService:
    """Initialize the default adapter used by predict_and_visualize()."""
    global _SERVICE
    _SERVICE = InferenceService.from_config(
        config_path, download_missing=download_missing
    )
    return _SERVICE


def _present(result: InferenceResult) -> tuple[np.ndarray, str]:
    lines = [
        f"{p.display_name}: {p.label} ({p.confidence:.2%} model score)"
        for p in result.predictions
    ]
    paths = save_result(result, EXPORT_DIR)
    lines.append(f"Saved: {paths['comparison']}")
    return render_comparison(result), "\n".join(lines)


def predict_and_visualize(image: Image.Image) -> tuple[np.ndarray, str]:
    """Compatibility adapter; all predictions and CAMs come from the service."""
    if _SERVICE is None:
        raise RuntimeError("Initialize the inference service before making predictions")
    if image is None:
        raise ValueError("Upload an image first")
    return _present(_SERVICE.predict(image))


def build_interface(
    config_path: Path = DEFAULT_CONFIG_PATH, *, download_missing: bool = False
) -> gr.Interface:
    """Bind each interface to its own cached service instance."""
    service = InferenceService.from_config(
        config_path, download_missing=download_missing
    )

    def predict(image):
        if image is None:
            raise gr.Error("Upload an image first")
        return _present(service.predict(image))

    return gr.Interface(
        fn=predict,
        inputs=gr.Image(type="pil"),
        outputs=[gr.Image(type="numpy"), "text"],
        title="Real vs Fake Face Detection",
        description="Upload an image to compare model scores and Grad-CAM visualizations.",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Deepfake detection UI")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument(
        "--download-weights",
        action="store_true",
        help="Download missing compatible release weights",
    )
    args = parser.parse_args()
    build_interface(args.config, download_missing=args.download_weights).launch()
