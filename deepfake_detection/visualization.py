"""Presentation and optional file exports for service results."""

from __future__ import annotations

import json
from pathlib import Path
from uuid import uuid4

import numpy as np
from PIL import Image, ImageDraw

from .service import InferenceResult


def render_comparison(result: InferenceResult, *, scale: int = 2) -> np.ndarray:
    """Label and combine model overlays, preserving their aspect ratios."""
    if not result.predictions or any(p.overlay is None for p in result.predictions):
        raise ValueError(
            "Comparison rendering requires Grad-CAM overlays for every prediction"
        )
    if scale < 1:
        raise ValueError("scale must be at least 1")
    height = max(p.overlay.shape[0] for p in result.predictions)
    panels = []
    for prediction in result.predictions:
        image = Image.fromarray(prediction.overlay)
        if image.height != height:
            image = image.resize(
                (round(image.width * height / image.height), height),
                Image.Resampling.BICUBIC,
            )
        ImageDraw.Draw(image).text(
            (6, 6),
            f"{prediction.display_name}: {prediction.label} ({prediction.confidence:.1%})",
            fill="white",
            stroke_width=2,
            stroke_fill="black",
        )
        panels.append(np.asarray(image))
    combined = Image.fromarray(np.concatenate(panels, axis=1))
    return np.asarray(
        combined.resize(
            (combined.width * scale, combined.height * scale), Image.Resampling.BICUBIC
        )
    )


def save_result(result: InferenceResult, directory: str | Path) -> dict[str, str]:
    """Explicitly export JSON scores and, when available, a CAM comparison PNG."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    stem = f"prediction_{uuid4().hex}"
    paths = {}
    if result.predictions and all(p.overlay is not None for p in result.predictions):
        path = directory / f"{stem}.png"
        Image.fromarray(render_comparison(result)).save(path)
        paths["comparison"] = str(path.resolve())
    path = directory / f"{stem}.json"
    path.write_text(json.dumps(result.to_dict(), indent=2), encoding="utf-8")
    paths["metadata"] = str(path.resolve())
    return paths
