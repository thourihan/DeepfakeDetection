"""Train the frozen-CLIP probe on the mixed-generator frames and save it as a detector.

Uses the cached CLIP features from generator_diversity_experiment.py. The regularization
strength and the cutoff are chosen on the validation split of the three training generators
(ms, t2vz, vc2) only; the held-out pika test split is never consulted.

    python scripts/export_frozen_head_detector.py --output src/deepfake_detection/detector_data/clip-probe-mixed
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from deepfake_detection.detectors import DetectorSpec, fit_head, save_frozen_head

sys.path.insert(0, str(Path(__file__).parent))
import generator_diversity_experiment as gd  # noqa: E402

CLIP_MEAN = (0.4815, 0.4578, 0.4082)
CLIP_STD = (0.2686, 0.2613, 0.2758)
C_GRID = (0.003, 0.01, 0.03, 0.1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data/genvidbench"))
    ap.add_argument("--features", type=Path, default=Path("runs/generator-diversity"))
    ap.add_argument(
        "--output",
        type=Path,
        default=Path("src/deepfake_detection/detector_data/clip-probe-mixed"),
    )
    args = ap.parse_args()
    rows = gd.load(args.data / "frames-v4-diverse-norm")
    features = np.load(args.features / "features-clip.npz")["b"]
    owner = gd.frame_table(rows)[1]
    split = np.array([r["split"] for r in rows])[owner]
    label = np.array([int(r["label"] == "fake") for r in rows])[owner]
    train = split == "train"
    val_videos = [i for i, r in enumerate(rows) if r["split"] == "val"]
    val_labels = np.array([int(rows[i]["label"] == "fake") for i in val_videos])

    def video_scores(head):
        mean, std, weight, bias = head
        p = 1 / (1 + np.exp(-(((features - mean) / std) @ weight + bias)))
        return gd.video_mean(p, owner, len(rows))[val_videos]

    best = None
    for c in C_GRID:
        head = fit_head(features[train], label[train], c)
        scores = video_scores(head)
        auc = float(roc_auc_score(val_labels, scores))
        print(f"C={c}: val AUC {auc:.4f}")
        if best is None or auc > best[0]:
            best = (auc, c, head, scores)
    auc, c, head, scores = best
    cutoffs = np.linspace(0.05, 0.95, 91)
    balanced = [
        0.5
        * ((scores[val_labels == 0] < t).mean() + (scores[val_labels == 1] >= t).mean())
        for t in cutoffs
    ]
    threshold = float(cutoffs[int(np.argmax(balanced))])
    spec = DetectorSpec(
        name="clip-probe-mixed",
        kind="frozen-head",
        backbone="vit_base_patch16_clip_224.openai",
        mean=CLIP_MEAN,
        std=CLIP_STD,
        image_size=224,
        threshold=round(threshold, 2),
        frames=8,
        aggregation="mean",
        normalize_clips=True,  # trained on re-encoded frames; inputs must match
        license="head: this repository's license; backbone: OpenAI CLIP weights via timm",
        notes=(
            "Logistic-regression head on frozen CLIP ViT-B/16 features, trained on "
            "re-encoded GenVidBench frames: 1000 real + 1000 fake (ms/t2vz/vc2). "
            f"C={c} and the cutoff were chosen on validation data only."
        ),
        trained_on={
            "dataset": "GenVidBench Pair1, frames-v4-diverse-norm",
            "fake_generators": ["ms", "t2vz", "vc2"],
            "videos": {"real": 1000, "fake": 1000},
            "val_auc": round(auc, 4),
            "regularization_C": c,
        },
    )
    save_frozen_head(args.output, spec, head)
    print(f"wrote {args.output} (C={c}, cutoff={spec.threshold}, val AUC {auc:.4f})")


if __name__ == "__main__":
    main()
