"""Video in, verdict out: sample frames, score them, aggregate to one decision.

A video detector here is any callable that maps a list of RGB frames to P(fake) per frame.
Still-image models fit that shape, and a single image is a one-frame video.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

FrameScorer = Callable[[Sequence[Image.Image]], Sequence[float]]


@dataclass(frozen=True)
class SampledFrame:
    index: int
    timestamp: float
    image: Image.Image


@dataclass(frozen=True)
class VideoVerdict:
    label: str  # "fake" or "real"
    p_fake: float  # aggregated probability that the video is fake
    confidence: float  # probability of the reported label
    threshold: float
    aggregation: str
    frame_scores: tuple[float, ...]
    timestamps: tuple[float, ...]


def sample_frames(
    path: str | Path,
    count: int = 8,
    span: tuple[float, float] = (0.1, 0.9),
    size: int | None = 256,
) -> list[SampledFrame]:
    """Evenly spaced frames inside `span` of the clip, read with one sequential pass.

    Sequential `grab()` is far cheaper than OpenCV's frame-accurate seeking.
    `size` center-crops and resizes to a square (as the training data was prepared);
    pass None to keep native resolution.
    """
    import cv2

    if count < 1:
        raise ValueError("count must be at least 1")
    if not 0 <= span[0] <= span[1] <= 1:
        raise ValueError("span must satisfy 0 <= start <= end <= 1")
    capture = cv2.VideoCapture(str(path))
    try:
        length = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not capture.isOpened() or length < 1 or not math.isfinite(fps) or fps <= 0:
            raise ValueError(f"Cannot read video: {path}")
        targets = np.linspace(span[0] * (length - 1), span[1] * (length - 1), count)
        wanted: dict[int, int] = {}
        for index in targets.astype(int):
            wanted[int(index)] = wanted.get(int(index), 0) + 1
        frames: list[SampledFrame] = []
        for position in range(max(wanted) + 1):
            if not capture.grab():
                raise ValueError(f"Unreadable frame {position} in {path}")
            if position not in wanted:
                continue
            ok, bgr = capture.retrieve()
            if not ok:
                raise ValueError(f"Unreadable frame {position} in {path}")
            image = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            if size is not None:
                image = ImageOps.fit(
                    image, (size, size), method=Image.Resampling.BICUBIC
                )
            frames.extend(
                SampledFrame(position, position / fps, image)
                for _ in range(wanted[position])
            )
        return frames
    finally:
        capture.release()


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def _trimmed_mean(p: np.ndarray, fraction: float = 0.2) -> float:
    ordered = np.sort(p)
    cut = int(len(ordered) * fraction)
    return float(ordered[cut : len(ordered) - cut].mean())


def _top_quarter_mean(p: np.ndarray) -> float:
    k = max(1, math.ceil(len(p) / 4))
    return float(np.sort(p)[-k:].mean())


AGGREGATORS: dict[str, Callable[[np.ndarray], float]] = {
    "mean": lambda p: float(p.mean()),
    "median": lambda p: float(np.median(p)),
    "trimmed_mean": _trimmed_mean,
    "top_quarter": _top_quarter_mean,
    "logit_mean": lambda p: float(1 / (1 + np.exp(-_logit(p).mean()))),
}


def balanced_accuracy(labels, scores, cutoff: float) -> float:
    labels, scores = np.asarray(labels), np.asarray(scores)
    return float(
        0.5
        * (
            (scores[labels == 0] < cutoff).mean()
            + (scores[labels == 1] >= cutoff).mean()
        )
    )


def best_cutoff(labels, scores, low: float, high: float, points: int) -> float:
    """Cutoff on an even grid with the best balanced accuracy (the first one on ties)."""
    cutoffs = np.linspace(low, high, points)
    values = [balanced_accuracy(labels, scores, t) for t in cutoffs]
    return float(cutoffs[int(np.argmax(values))])


def aggregate(scores: Sequence[float], rule: str = "mean") -> float:
    """Combine per-frame P(fake) into one video-level P(fake)."""
    if rule not in AGGREGATORS:
        raise ValueError(
            f"Unknown aggregation {rule!r}; choose from {sorted(AGGREGATORS)}"
        )
    values = np.asarray(scores, dtype=float)
    if values.ndim != 1 or len(values) == 0 or not np.isfinite(values).all():
        raise ValueError(
            "Frame scores must be a nonempty vector of finite probabilities"
        )
    if values.min() < 0 or values.max() > 1:
        raise ValueError("Frame scores must be probabilities in [0, 1]")
    return AGGREGATORS[rule](values)


def predict_video(
    path: str | Path,
    score_frames: FrameScorer,
    *,
    count: int = 8,
    rule: str = "mean",
    threshold: float = 0.5,
    size: int | None = 256,
) -> VideoVerdict:
    """Sample frames, score them, and return a verdict with its confidence."""
    frames = sample_frames(path, count=count, size=size)
    scores = [float(s) for s in score_frames([f.image for f in frames])]
    if len(scores) != len(frames):
        raise ValueError("The scorer must return one score per frame")
    p_fake = aggregate(scores, rule)
    label = "fake" if p_fake >= threshold else "real"
    return VideoVerdict(
        label=label,
        p_fake=p_fake,
        confidence=p_fake if label == "fake" else 1 - p_fake,
        threshold=threshold,
        aggregation=rule,
        frame_scores=tuple(scores),
        timestamps=tuple(f.timestamp for f in frames),
    )
