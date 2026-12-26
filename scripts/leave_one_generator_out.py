"""Leave-one-generator-out study for #105 (does fake-generator diversity help?).

Pre-registered design (fixed before running)
--------------------------------------------
For each held-out generator H in {ms, t2vz, vc2, pika}, train on fakes from the other three
and test on H only. Real/fake training videos never share a source with any eval video.

  full    1000 real + ~1000 fake, fakes spread evenly over the three other generators.
  k=1,2,3 333 real + 333 fake, fakes spread evenly over every subset of k of the three
          other generators (AUC averaged over subsets). Fixed budget, only diversity varies.

Eval: H's eval videos (val split for ms/t2vz/vc2, test split for pika) vs 200 real videos.
Backbones: frozen CLIP ViT-B/16, frozen MobileNetV4-small. Logistic regression, C fixed
a priori to 0.1; C=0.01 and 1 are reported but not used for conclusions. Score = mean frame
P(fake) per video; metric = video ROC-AUC with a 95% bootstrap interval over eval videos.

Hypothesis: AUC on the held-out generator rises with k, for most held-out generators.
Uncertainty here covers eval-video sampling only, not the choice of training videos.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).parent))
import eval_pretrained_detectors as ev  # noqa: E402
import generator_diversity_experiment as gd  # noqa: E402

GENERATORS = ("ms", "t2vz", "vc2", "pika")
C_GRID, C_MAIN, BOOT = (0.01, 0.1, 1.0), 0.1, 1000
SMALL = 333


def order(rows):
    return sorted(
        rows, key=lambda r: hashlib.sha256(r["video_id"].encode()).hexdigest()
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data/genvidbench"))
    ap.add_argument("--output", type=Path, default=Path("runs/generator-diversity"))
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    root_b = args.data / "frames-v4-diverse-norm"
    root_p = args.data / "frames-v5-pika-train-norm"
    rows_b = gd.load(root_b)
    pika_train = [r for r in gd.load(root_p) if r["generator"] == "pika"]
    assert all(r["split"] == "train" for r in pika_train) and len(pika_train) == SMALL
    train = {
        g: order([r for r in rows_b if r["split"] == "train" and r["generator"] == g])
        for g in ("ms", "t2vz", "vc2")
    }
    train["pika"] = order(pika_train)
    reals = order([r for r in rows_b if r["split"] == "train" and r["label"] == "real"])
    evals = gd.eval_sets(rows_b)
    eval_ids = {r["video_id"] for r in rows_b if r["split"] != "train"}
    used = {r["video_id"] for g in train.values() for r in g} | {
        r["video_id"] for r in reals
    }
    assert not used & eval_ids, "train/eval overlap"
    results = {
        "design": __doc__,
        "commit": subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True
        ).stdout.strip(),
        "models": {},
    }
    index_b = {r["video_id"]: i for i, r in enumerate(rows_b)}
    frame_owner_b = gd.frame_table(rows_b)[1]
    pp, owner_p = gd.frame_table(train["pika"])
    rng = np.random.default_rng(0)
    for name in ("clip", "mnv4"):
        fn, stats = gd.backbone(name, args.device)
        fb = np.load(args.output / f"features-{name}.npz")["b"]
        cache = args.output / f"features-{name}-pika.npz"
        if cache.is_file():
            fp = np.load(cache)["p"]
        else:
            fp = ev.run(fn, root_p, pp, stats, args.device)
            np.savez(cache, p=fp)
        del fn
        torch.cuda.empty_cache()

        def feats(rows, fb=fb, fp=fp):
            """Frame features and per-frame labels for a list of training videos."""
            out, lab = [], []
            for r in rows:
                if r["video_id"] in index_b:
                    i = index_b[r["video_id"]]
                    out.append(fb[frame_owner_b == i])
                else:
                    j = [k for k, v in enumerate(train["pika"]) if v is r][0]
                    out.append(fp[owner_p == j])
                lab += [int(r["label"] == "fake")] * len(out[-1])
            return np.concatenate(out), np.array(lab)

        res = {}
        for held in GENERATORS:
            idx, lab = evals[f"{'test' if held == 'pika' else 'val'}-{held}"]
            others = [g for g in GENERATORS if g != held]
            settings = {}
            full_fakes = [r for g in others for r in train[g][: SMALL + 1]]
            settings["full"] = [(others, reals, full_fakes)]
            for k in (1, 2, 3):
                settings[f"k={k}"] = []
                for subset in itertools.combinations(others, k):
                    share = SMALL // k
                    fakes = [r for g in subset for r in train[g][:share]]
                    settings[f"k={k}"].append(
                        (list(subset), reals[: len(fakes)], fakes)
                    )
            res[held] = {}
            for setting, runs in settings.items():
                res[held][setting] = {}
                for c in C_GRID:
                    aucs, fits = [], []
                    for _, rr, ff in runs:
                        x, y = feats(rr + ff)
                        predict = gd.fit(x, y, c, args.device)
                        s = gd.video_mean(predict(fb), frame_owner_b, len(rows_b))
                        aucs.append(float(roc_auc_score(lab, s[idx])))
                        fits.append(s[idx])
                    entry = {"auc": float(np.mean(aucs)), "per_subset": aucs}
                    if c == C_MAIN:
                        boots = []
                        for _ in range(BOOT):
                            pick = np.concatenate(
                                [
                                    rng.choice(
                                        np.flatnonzero(lab == 0), (lab == 0).sum()
                                    ),
                                    rng.choice(
                                        np.flatnonzero(lab == 1), (lab == 1).sum()
                                    ),
                                ]
                            )
                            boots.append(
                                np.mean(
                                    [roc_auc_score(lab[pick], f[pick]) for f in fits]
                                )
                            )
                        entry["ci95"] = [
                            float(np.percentile(boots, 2.5)),
                            float(np.percentile(boots, 97.5)),
                        ]
                    res[held][setting][f"C={c}"] = entry
                print(
                    name,
                    held,
                    setting,
                    round(res[held][setting]["C=0.1"]["auc"], 3),
                    flush=True,
                )
        results["models"][name] = res
    (args.output / "leave_one_out.json").write_text(json.dumps(results, indent=2))
    print("wrote", args.output / "leave_one_out.json")


if __name__ == "__main__":
    main()
