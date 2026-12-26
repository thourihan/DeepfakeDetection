"""Which inference-time choices actually move video-level accuracy? (issue #100)

Pre-registered design (fixed before any result was seen)
---------------------------------------------------------
Eval set: the 600 held-out clips used for #106 (100 fake per generator for ms, t2vz, vc2,
pika, plus 200 real). None share a source with any training video. No variant is tuned on
these clips; the detector (`clip-probe-mixed`) and its cutoff are fixed.

Baseline: re-encode the clip through the training chain, sample 8 frames between 10% and
90%, center-crop 224, score with the CLIP probe, average the frame probabilities.

Variants, each changing one thing from the baseline:
  aggregation  median, trimmed mean, top-quarter mean, logit mean
  frames       4, 16 (baseline 8)
  TTA          horizontal flip; 5 crops (center + 4 corners); flip + 5 crops
  ensemble     rank-average of the probe and Imager-1-Pro video scores
  native       crop 224 from the ORIGINAL clip, no downscale or re-encode (the probe was
               trained on re-encoded 256px frames, so this tests how much that matters)

Metric: AUC per generator (fakes of that generator vs the real clips of the same split) and
their mean. For each variant: delta of the mean AUC over the baseline with a 95% interval
from 1000 paired bootstrap resamples of videos. Also reported: share of real clips flagged
and of fakes caught at the detector's fixed cutoff (AUC does not need a cutoff, these do).
Nothing is declared better unless its delta interval excludes 0; 9 variants are compared,
so a lone interval barely clearing 0 is weak evidence.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torchvision import transforms

sys.path.insert(0, str(Path(__file__).parent))
import eval_pretrained_detectors as ev  # noqa: E402
import generator_diversity_experiment as gd  # noqa: E402
import reencoding_robustness as rr  # noqa: E402

from deepfake_detection import detectors  # noqa: E402
from deepfake_detection.clips import normalize  # noqa: E402
from deepfake_detection.video import AGGREGATORS, aggregate, sample_frames  # noqa: E402

BOOT = 1000
GENERATORS = ("ms", "t2vz", "vc2", "pika")


def normalize_job(source, target):
    normalize(Path(source), Path(target))
    return str(target)


def views_for(frame, kind):
    """Crops/flips of one 256px frame, each a PIL image the scorer will center-crop."""
    from PIL import ImageOps

    w, h = frame.size
    centre = frame.crop(
        ((w - 224) // 2, (h - 224) // 2, (w + 224) // 2, (h + 224) // 2)
    )
    if kind == "plain":
        return [centre]
    if kind == "flip":
        return [centre, ImageOps.mirror(centre)]
    corners = [
        frame.crop(box)
        for box in (
            (0, 0, 224, 224),
            (w - 224, 0, w, 224),
            (0, h - 224, 224, h),
            (w - 224, h - 224, w, h),
        )
    ]
    crops = [centre, *corners]
    if kind == "crops5":
        return crops
    return crops + [ImageOps.mirror(c) for c in crops]  # flip + crops5


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data/genvidbench"))
    ap.add_argument("--output", type=Path, default=Path("runs/inference-variants"))
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    rows = rr.pick(gd.load(args.data / "frames-v4-diverse-norm"))
    originals = args.data / "robustness" / "originals"
    work = args.data / "robustness" / "normalized"
    work.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    todo = [r for r in rows if not (work / r["filename"]).is_file()]
    with ProcessPoolExecutor(max_workers=12, mp_context=get_context("spawn")) as pool:
        list(
            pool.map(
                normalize_job,
                [originals / r["filename"] for r in todo],
                [work / r["filename"] for r in todo],
            )
        )
    print(
        "normalized", len(todo), round(time.perf_counter() - started), "s", flush=True
    )

    spec, base = detectors.load_spec("clip-probe-mixed")
    arrays = np.load(base / spec.head, allow_pickle=False)
    device = args.device
    import timm

    backbone = (
        timm.create_model(spec.backbone, pretrained=True, num_classes=0)
        .eval()
        .to(device)
    )
    mean, std, weight, bias = (
        torch.as_tensor(arrays[k], device=device)
        for k in ("mean", "std", "weight", "bias")
    )
    to_tensor = transforms.Compose(
        [transforms.ToTensor(), transforms.Normalize(spec.mean, spec.std)]
    )

    def probe(images):
        batch = torch.stack([to_tensor(i) for i in images]).to(device)
        out = []
        with torch.inference_mode():
            for part in batch.split(128):
                z = (backbone(part).float() - mean) / std
                out.append(torch.sigmoid(z @ weight + bias).cpu())
        return torch.cat(out).numpy()

    def frame_scores(path, count, kind="plain", size=256):
        frames = sample_frames(path, count=count, size=size)
        images, owner = [], []
        for i, f in enumerate(frames):
            for v in views_for(f.image, kind):
                images.append(v)
                owner.append(i)
        scores = probe(images)
        return np.bincount(owner, scores) / np.bincount(
            owner
        )  # average the views of a frame

    scores = {}  # variant -> per-video score array
    frames8 = []
    for index, r in enumerate(rows):
        frames8.append(frame_scores(work / r["filename"], 8))
        if index % 100 == 99:
            print("baseline frames", index + 1, flush=True)
    for rule in AGGREGATORS:
        scores["baseline (mean)" if rule == "mean" else f"aggregation: {rule}"] = (
            np.array([aggregate(s, rule) for s in frames8])
        )
    for count in (4, 16):
        scores[f"frames: {count}"] = np.array(
            [aggregate(frame_scores(work / r["filename"], count), "mean") for r in rows]
        )
    for kind in ("flip", "crops5", "flip+crops5"):
        key = {"flip": "flip", "crops5": "crops5", "flip+crops5": "both"}[kind]
        scores[f"TTA: {kind}"] = np.array(
            [
                aggregate(frame_scores(work / r["filename"], 8, key), "mean")
                for r in rows
            ]
        )
        print("done", kind, flush=True)

    # native: sample at native resolution, center-crop 224 (no downscale), same probe
    def native_scores(path):
        frames = sample_frames(path, count=8, size=None)
        crops = []
        for f in frames:
            w, h = f.image.size
            crops.append(
                f.image.crop(
                    ((w - 224) // 2, (h - 224) // 2, (w + 224) // 2, (h + 224) // 2)
                )
            )
        return aggregate(probe(crops), "mean")

    scores["native-resolution crop"] = np.array(
        [native_scores(originals / r["filename"]) for r in rows]
    )
    print("done native", flush=True)

    # ensemble with Imager-1-Pro (rank average of video scores)
    imager, stats = ev.imager_pro(device)
    imager_scores = []
    prep = transforms.Compose(
        [
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(*stats),
        ]
    )
    for r in rows:
        frames = sample_frames(work / r["filename"], count=8, size=256)
        batch = torch.stack([prep(f.image) for f in frames]).to(device)
        with torch.inference_mode():
            imager_scores.append(float(imager(batch).float().cpu().mean()))
    imager_scores = np.array(imager_scores)

    def rank(x):
        return np.argsort(np.argsort(x)) / (len(x) - 1)

    base_scores = scores["baseline (mean)"]
    scores["ensemble: rank-average with Imager-1-Pro"] = (
        rank(base_scores) + rank(imager_scores)
    ) / 2
    scores["(reference) Imager-1-Pro alone"] = imager_scores

    # ---- evaluation -------------------------------------------------------------------------
    label = np.array([int(r["label"] == "fake") for r in rows])
    gen = np.array([r["generator"] for r in rows])
    split = np.array([r["split"] for r in rows])
    groups = {
        g: np.flatnonzero(
            (gen == g)
            | ((gen == "vript") & (split == ("test" if g == "pika" else "val")))
        )
        for g in GENERATORS
    }

    def mean_auc(s, picks=None):
        aucs = []
        for g in GENERATORS:
            idx = groups[g] if picks is None else picks[g]
            aucs.append(roc_auc_score(label[idx], s[idx]))
        return float(np.mean(aucs)), [float(a) for a in aucs]

    rng = np.random.default_rng(0)
    draws = []
    for _ in range(BOOT):
        picks = {}
        for g in GENERATORS:
            idx = groups[g]
            real, fake = idx[label[idx] == 0], idx[label[idx] == 1]
            picks[g] = np.concatenate(
                [rng.choice(real, len(real)), rng.choice(fake, len(fake))]
            )
        draws.append(picks)
    baseline_draws = np.array([mean_auc(base_scores, p)[0] for p in draws])
    cutoff = spec.threshold
    results = {"design": __doc__, "n_videos": len(rows), "variants": {}}
    for name, s in scores.items():
        overall, per = mean_auc(s)
        boots = np.array([mean_auc(s, p)[0] for p in draws])
        entry = {
            "mean_auc": overall,
            "mean_auc_ci95": [
                float(np.percentile(boots, 2.5)),
                float(np.percentile(boots, 97.5)),
            ],
            "per_generator_auc": dict(zip(GENERATORS, per, strict=True)),
            "delta_vs_baseline": float(overall - mean_auc(base_scores)[0]),
            "delta_ci95": [
                float(np.percentile(boots - baseline_draws, 2.5)),
                float(np.percentile(boots - baseline_draws, 97.5)),
            ],
        }
        if not name.startswith(("ensemble", "(reference)")):
            entry["real_flagged_at_cutoff"] = float((s[label == 0] >= cutoff).mean())
            entry["fakes_caught_at_cutoff"] = float((s[label == 1] >= cutoff).mean())
        results["variants"][name] = entry
        print(
            name,
            round(overall, 4),
            "delta",
            round(entry["delta_vs_baseline"], 4),
            entry["delta_ci95"],
            flush=True,
        )
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "results.json").write_text(json.dumps(results, indent=2))
    np.savez(
        args.output / "scores.npz",
        **{k: v for k, v in scores.items()},
        label=label,
        gen=gen,
    )
    print(
        "wrote", args.output / "results.json", round(time.perf_counter() - started), "s"
    )


if __name__ == "__main__":
    main()
