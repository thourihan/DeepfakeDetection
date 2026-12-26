"""Video analysis for the studio: bounded input, one verdict, a per-frame timeline."""

from __future__ import annotations

import base64
import math
from io import BytesIO
from pathlib import Path
from uuid import uuid4

from PIL import Image

from ..detectors import DetectorSpec
from ..video import aggregate, sample_frames

MAX_VIDEO_BYTES = 100 * 1024 * 1024
MAX_VIDEO_SECONDS = 60
MAX_VIDEO_PIXELS = 8192 * 4608  # per frame
THUMBNAIL_WIDTH = 160
SUSPICIOUS = 3
CLOSE_CALL = 0.08


def probe(path: Path) -> dict:
    """Basic properties of the uploaded file; raises ValueError if it cannot be decoded."""
    import cv2

    capture = cv2.VideoCapture(str(path))
    try:
        frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if (
            not capture.isOpened()
            or frames < 1
            or width < 1
            or height < 1
            or not math.isfinite(fps)
            or fps <= 0
        ):
            raise ValueError("The file could not be read as a video.")
    finally:
        capture.release()
    duration = frames / fps
    if duration > MAX_VIDEO_SECONDS:
        raise ValueError(f"Use a video up to {MAX_VIDEO_SECONDS} seconds long.")
    if width * height > MAX_VIDEO_PIXELS:
        raise ValueError("The video resolution is too large.")
    size = path.stat().st_size
    return {
        "width": width,
        "height": height,
        "fps": round(fps, 2),
        "duration": round(duration, 2),
        "bitrate_kbps": round(size * 8 / duration / 1000) if duration else None,
    }


def detector_info(spec: DetectorSpec) -> dict:
    return {
        "name": spec.name,
        "kind": spec.kind,
        "threshold": spec.threshold,
        "frames": spec.frames,
        "aggregation": spec.aggregation,
        "license": spec.license,
        "notes": spec.notes,
        "limits": list(spec.limits),
        "trained_on_generators": spec.trained_on.get("fake_generators", []),
    }


def thumbnail_url(image: Image.Image) -> str:
    height = round(image.height * THUMBNAIL_WIDTH / image.width)
    small = image.convert("RGB").resize(
        (THUMBNAIL_WIDTH, height), Image.Resampling.BILINEAR
    )
    output = BytesIO()
    small.save(output, format="JPEG", quality=80)
    return "data:image/jpeg;base64," + base64.b64encode(output.getvalue()).decode(
        "ascii"
    )


def warnings_for(info: dict, p_fake: float, threshold: float) -> list[str]:
    notes = []
    if min(info["width"], info["height"]) < 240:
        notes.append(
            "Small video: results are less reliable below 240 pixels, and fakes are caught less often."
        )
    if info["bitrate_kbps"] is not None and info["bitrate_kbps"] < 150:
        notes.append(
            "Heavily compressed video: fakes are caught less often than in clean clips."
        )
    if info["duration"] < 1.0:
        notes.append("Very short clip: only a few distinct frames were available.")
    if abs(p_fake - threshold) < CLOSE_CALL:
        notes.append(
            "Close call: the score is near the cutoff, so treat the label as uncertain."
        )
    return notes


def analyze_clip(
    path: Path, spec: DetectorSpec, scorer, info: dict, device: str
) -> dict:
    """Score the (already normalized, if required) clip and build the response."""
    frames = sample_frames(path, count=spec.frames, size=256)
    scores = [float(s) for s in scorer([f.image for f in frames])]
    p_fake = aggregate(scores, spec.aggregation)
    label = "fake" if p_fake >= spec.threshold else "real"
    order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    return {
        "id": uuid4().hex,
        "detector": detector_info(spec),
        "label": label,
        "p_fake": p_fake,
        "confidence": p_fake if label == "fake" else 1 - p_fake,
        "threshold": spec.threshold,
        "aggregation": spec.aggregation,
        "effective_device": device,
        "source": info,
        "frames": [
            {
                "index": i,
                "timestamp": round(f.timestamp, 3),
                "score": scores[i],
                "flagged": scores[i] >= spec.threshold,
                "thumbnail": thumbnail_url(f.image),
            }
            for i, f in enumerate(frames)
        ],
        "most_suspicious": order[:SUSPICIOUS],
        "warnings": warnings_for(info, p_fake, spec.threshold),
    }
