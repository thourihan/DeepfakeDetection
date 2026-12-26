"""One protocol to score any video detector (issue #102).

Every detector is scored on the same prepared frames (already re-encoded through the fixed
chain), averaged to one score per video with the detector's own aggregation rule. Fake
videos are grouped by generator and each group is compared with the real videos of the same
split. The cutoff for accuracy is chosen on the validation split only, never on test.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from PIL import Image

from .detectors import build_scorer, load_spec
from .video import aggregate


def auc_with_interval(labels, scores, resamples=400, seed=0):
    """ROC AUC and a 95% bootstrap interval over videos (real and fake resampled apart)."""
    from sklearn.metrics import roc_auc_score

    labels, scores = np.asarray(labels), np.asarray(scores)
    point = float(roc_auc_score(labels, scores))
    rng = np.random.default_rng(seed)
    real, fake = np.flatnonzero(labels == 0), np.flatnonzero(labels == 1)
    boots = []
    for _ in range(resamples):
        pick = np.concatenate(
            [rng.choice(real, len(real)), rng.choice(fake, len(fake))]
        )
        boots.append(roc_auc_score(labels[pick], scores[pick]))
    return point, [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]


def balanced_accuracy(labels, scores, cutoff):
    labels, scores = np.asarray(labels), np.asarray(scores)
    return float(
        0.5
        * (
            (scores[labels == 0] < cutoff).mean()
            + (scores[labels == 1] >= cutoff).mean()
        )
    )


def choose_cutoff(labels, scores):
    """Cutoff with the best balanced accuracy on the given (validation) videos."""
    cutoffs = np.linspace(0.02, 0.98, 97)
    values = [balanced_accuracy(labels, scores, t) for t in cutoffs]
    return float(cutoffs[int(np.argmax(values))])


def benchmark_detector(
    reference: str | Path,
    frames: Path,
    device: str = "cpu",
    weights: Path | None = None,
) -> dict:
    spec, base = load_spec(reference)
    frames = Path(frames)
    manifest = json.loads((frames / "manifest.json").read_text())
    rows = [r for r in manifest["videos"] if r["split"] in {"val", "test"}]
    if not rows:
        raise ValueError(f"{frames}: no val or test videos to benchmark")
    scorer = build_scorer(spec, base, device, weights)
    scores, spent, count = [], 0.0, 0
    for row in rows:
        images = []
        for frame in row["frames"]:
            with Image.open(frames / frame["path"]) as image:
                images.append(image.convert("RGB"))
        started = time.perf_counter()
        frame_scores = scorer(images)
        spent += time.perf_counter() - started
        count += len(images)
        scores.append(aggregate(frame_scores, spec.aggregation))
    scores = np.array(scores)
    labels = np.array([int(r["label"] == "fake") for r in rows])
    split = np.array([r["split"] for r in rows])
    generator = np.array([r["generator"] for r in rows])
    val = split == "val"
    cutoff = choose_cutoff(labels[val], scores[val])
    trained = spec.trained_on.get("fake_generators") if spec.trained_on else None
    results = {}
    for name in sorted({g for g in generator[labels == 1]}):
        part_split = "val" if ((generator == name) & val).any() else "test"
        use = (split == part_split) & ((generator == name) | (labels == 0))
        if (labels[use] == 0).sum() == 0 or (labels[use] == 1).sum() == 0:
            raise ValueError(f"{name}: needs real and fake videos in {part_split}")
        auc, interval = auc_with_interval(labels[use], scores[use])
        results[name] = {
            "split": part_split,
            "videos": {
                "real": int((labels[use] == 0).sum()),
                "fake": int((labels[use] == 1).sum()),
            },
            "seen_in_training": None if trained is None else name in trained,
            "auc": auc,
            "auc_ci95": interval,
            "balanced_accuracy_at_val_cutoff": balanced_accuracy(
                labels[use], scores[use], cutoff
            ),
            "balanced_accuracy_at_detector_cutoff": balanced_accuracy(
                labels[use], scores[use], spec.threshold
            ),
        }
    return {
        "detector": spec.name,
        "kind": spec.kind,
        "val_cutoff": cutoff,
        "detector_cutoff": spec.threshold,
        "held_out_by_training": spec.trained_on.get("held_out", [])
        if spec.trained_on
        else [],
        "ms_per_frame": 1000 * spent / count,
        "frames_scored": count,
        "device": device,
        "generators": results,
    }


def format_table(reports: list[dict]) -> str:
    lines = [
        "| Detector | Generator | Seen in training | AUC [95% CI] | Bal. acc. at val cutoff | Bal. acc. at detector cutoff | ms/frame |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for report in reports:
        for name, g in report["generators"].items():
            seen = {True: "yes", False: "no", None: "unknown"}[g["seen_in_training"]]
            lines.append(
                f"| {report['detector']} | {name} | {seen} | {g['auc']:.3f} "
                f"[{g['auc_ci95'][0]:.3f}, {g['auc_ci95'][1]:.3f}] | "
                f"{g['balanced_accuracy_at_val_cutoff']:.3f} | "
                f"{g['balanced_accuracy_at_detector_cutoff']:.3f} | {report['ms_per_frame']:.1f} |"
            )
    return "\n".join(lines)
