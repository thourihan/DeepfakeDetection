"""One protocol to score any video detector.

Every detector is scored on the same prepared frames (already re-encoded through the fixed
chain), averaged to one score per video with the detector's own aggregation rule. Fake
videos are grouped by generator and each group is compared with the real videos of the same
split. The cutoff for accuracy is chosen on the validation split only, never on test.

Extra prepared directories add other collections. The cross-source section then asks
whether a cutoff that gives few false alarms on one collection of real videos still does on
another.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image

from .detectors import build_scorer, extract_features, fit_head, load_spec
from .video import aggregate, balanced_accuracy, best_cutoff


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


def choose_cutoff(labels, scores):
    """Cutoff with the best balanced accuracy on the given (validation) videos."""
    return best_cutoff(labels, scores, 0.02, 0.98, 97)


def cutoff_for_false_alarms(real_scores, rate):
    """Lowest cutoff that flags at most `rate` of these real videos."""
    ordered = np.sort(np.asarray(real_scores, dtype=float))[::-1]
    allowed = int(rate * len(ordered))
    return float(np.nextafter(ordered[min(allowed, len(ordered) - 1)], np.inf))


def cross_source(labels, scores, sources, generators, rate=0.05, cutoff=None):
    """Set the cutoff on each real collection in turn and measure it on the others.

    "Fakes caught" is averaged over generators, so a large generator does not dominate.
    """
    from sklearn.metrics import roc_auc_score

    labels, scores = np.asarray(labels), np.asarray(scores)
    sources, generators = np.asarray(sources), np.asarray(generators)
    real = {s: scores[(labels == 0) & (sources == s)] for s in sources[labels == 0]}
    fake = {
        g: scores[(labels == 1) & (generators == g)] for g in generators[labels == 1]
    }
    if len(real) < 2 or not fake:
        raise ValueError("cross-source needs two real collections and some fakes")
    names = sorted(real)
    calibrations = {}
    for name in names:
        local = cutoff_for_false_alarms(real[name], rate)
        calibrations[name] = {
            "cutoff": local,
            "fakes_caught": float(
                np.mean([(v >= local).mean() for v in fake.values()])
            ),
            "false_alarms": {
                other: float((real[other] >= local).mean())
                for other in names
                if other != name
            },
        }
    transferred = [v for c in calibrations.values() for v in c["false_alarms"].values()]
    caught = [c["fakes_caught"] for c in calibrations.values()]

    def auc(negative, positive):
        y = np.r_[np.zeros(len(negative)), np.ones(len(positive))]
        return float(roc_auc_score(y, np.r_[negative, positive]))

    def interval(negative, positive):
        y = np.r_[np.zeros(len(negative)), np.ones(len(positive))]
        return auc_with_interval(y, np.r_[negative, positive])[1]

    shipped = None
    if cutoff is not None:
        shipped = {
            "cutoff": cutoff,
            "false_alarms": {n: float((real[n] >= cutoff).mean()) for n in names},
            "fakes_caught": {
                g: float((v >= cutoff).mean()) for g, v in sorted(fake.items())
            },
        }
    return {
        "at_detector_cutoff": shipped,
        "target_false_alarms": rate,
        "real_videos": {n: len(real[n]) for n in names},
        "calibrated_on": calibrations,
        "false_alarms_mean": float(np.mean(transferred)),
        "false_alarms_worst": float(np.max(transferred)),
        "fakes_caught_mean": float(np.mean(caught)),
        "fakes_caught_worst": float(np.min(caught)),
        "auc": {
            n: {g: auc(real[n], v) for g, v in sorted(fake.items())} for n in names
        },
        "auc_ci95": {
            n: {g: interval(real[n], v) for g, v in sorted(fake.items())} for n in names
        },
        # 0.5 means the detector scores two real collections alike.
        "real_vs_real_auc": {
            f"{a} vs {b}": auc(real[a], real[b])
            for i, a in enumerate(names)
            for b in names[i + 1 :]
        },
    }


def _held_back(directory: Path) -> list[dict]:
    """Validation and test videos of a prepared directory, with frames made absolute."""
    manifest = json.loads((directory / "manifest.json").read_text())
    rows = []
    for row in manifest["videos"]:
        if row["split"] not in {"val", "test"}:
            continue
        source = row.get("source") or (
            row["generator"] if row["label"] == "real" else "genvidbench"
        )
        frames = [{**f, "path": str(directory / f["path"])} for f in row["frames"]]
        rows.append({**row, "source": source, "frames": frames})
    return rows


def real_source_probe(features, sources, groups, c=0.01):
    """How well a linear head on these features tells two real collections apart.

    `features` has one row per video. Half of the source videos (chosen by a hash of
    their group) train the head and the other half score it. With a 95% interval. An AUC near 1 means the
    backbone can see where real footage came from, so a detector could learn that too.
    """
    features, sources = np.asarray(features), np.asarray(sources)
    train = np.array([hashlib.sha256(g.encode()).digest()[0] % 2 == 0 for g in groups])
    names = sorted(set(sources))
    result = {}
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            fit = train & np.isin(sources, (a, b))
            score = ~train & np.isin(sources, (a, b))
            if len(set(sources[fit])) < 2 or len(set(sources[score])) < 2:
                raise ValueError(f"{a} vs {b}: too few source videos to probe")
            mean, std, weight, bias = fit_head(features[fit], sources[fit] == b, c)
            logits = (features[score] - mean) / std @ weight + bias
            auc, interval = auc_with_interval(sources[score] == b, logits)
            result[f"{a} vs {b}"] = {
                "auc": auc,
                "ci95": interval,
                "videos": int(score.sum()),
            }
    return result


def probe_real_sources(spec, directories, device="cpu"):
    """`real_source_probe` on the detector's backbone, over val and test real videos."""
    import timm

    rows = [r for d in directories for r in _held_back(Path(d)) if r["label"] == "real"]
    model = timm.create_model(spec.backbone, pretrained=True, num_classes=0)
    model.eval().to(device)
    paths = [f["path"] for r in rows for f in r["frames"]]
    owner = np.repeat(np.arange(len(rows)), [len(r["frames"]) for r in rows])
    frames = extract_features(
        model, ".", paths, (spec.mean, spec.std), spec.image_size, device
    )
    videos = np.stack([frames[owner == i].mean(0) for i in range(len(rows))])
    return real_source_probe(
        videos, [r["source"] for r in rows], [r["group"] for r in rows]
    )


def _preparation(directory: Path) -> tuple:
    """The settings that must match before clips from two directories are compared."""
    recipe = json.loads((directory / "manifest.json").read_text())["recipe"]
    return (
        bool(recipe.get("normalized_clips")),
        recipe.get("frames_per_video"),
        recipe.get("max_side"),
    )


def benchmark_detector(
    reference: str | Path,
    frames: Path,
    device: str = "cpu",
    extra: tuple[Path, ...] = (),
) -> dict:
    spec, base = load_spec(reference)
    frames = Path(frames)
    rows = _held_back(frames)
    if not rows:
        raise ValueError(f"{frames}: no val or test videos to benchmark")
    main = len(rows)  # the per-generator table uses the first directory only
    for directory in extra:
        if _preparation(Path(directory)) != _preparation(frames):
            raise ValueError(
                f"{directory} and {frames} were prepared differently "
                "(normalization, frames per video or max-side)"
            )
        rows += _held_back(Path(directory))
    ids = [(r["source"], r.get("video_id", i)) for i, r in enumerate(rows)]
    if len(set(ids)) != len(ids):
        raise ValueError("The same video appears in more than one prepared directory")
    scorer = build_scorer(spec, base, device)
    scores, spent, count = [], 0.0, 0
    for row in rows:
        images = []
        for frame in row["frames"]:
            with Image.open(frame["path"]) as image:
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
    source = np.array([r["source"] for r in rows])
    across = None
    if len(set(source[labels == 0])) > 1:
        across = cross_source(labels, scores, source, generator, cutoff=spec.threshold)
        across["backbone_real_probe_auc"] = probe_real_sources(
            spec, (frames, *extra), device
        )
    scores, labels = scores[:main], labels[:main]
    split, generator = split[:main], generator[:main]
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
        "cross_source": across,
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


def format_cross_source(reports: list[dict]) -> str:
    """Empty when only one real collection was scored."""
    lines = []
    for report in reports:
        across = report["cross_source"]
        if across is None:
            continue
        rate = across["target_false_alarms"]
        counts = ", ".join(f"{n} {c}" for n, c in across["real_videos"].items())
        lines += [
            "",
            f"{report['detector']}: cutoff set for {rate:.0%} false alarms on one real "
            f"collection, applied to the others (real videos: {counts})",
            "",
            "| Cutoff set on | Fakes caught | "
            + " | ".join(f"False alarms on {n}" for n in across["real_videos"])
            + " |",
            "| --- | --- |" + " --- |" * len(across["real_videos"]),
        ]
        for name, c in across["calibrated_on"].items():
            cells = [
                f"{c['false_alarms'][n]:.1%}" if n != name else "(set here)"
                for n in across["real_videos"]
            ]
            lines.append(
                f"| {name} | {c['fakes_caught']:.1%} | " + " | ".join(cells) + " |"
            )
        lines += [
            "",
            "| AUC: fakes vs real from | "
            + " | ".join(next(iter(across["auc"].values())))
            + " |",
            "| --- |" + " --- |" * len(next(iter(across["auc"].values()))),
        ]
        for name, row in across["auc"].items():
            cells = " | ".join(f"{v:.3f}" for v in row.values())
            lines.append(f"| {name} | {cells} |")
        shipped = across["at_detector_cutoff"]
        if shipped:
            alarms = ", ".join(
                f"{n} {v:.1%}" for n, v in shipped["false_alarms"].items()
            )
            caught = ", ".join(
                f"{n} {v:.1%}" for n, v in shipped["fakes_caught"].items()
            )
            lines += [
                "",
                f"At the detector's cutoff {shipped['cutoff']}: false alarms {alarms}.",
                f"Fakes caught: {caught}.",
            ]
        probe = across.get("backbone_real_probe_auc")
        if probe:
            pairs = ", ".join(
                f"{n} {v['auc']:.3f} [{v['ci95'][0]:.3f}, {v['ci95'][1]:.3f}]"
                for n, v in probe.items()
            )
            lines += [
                "",
                f"Backbone features separate real collections with AUC: {pairs}.",
            ]
    return "\n".join(lines)
