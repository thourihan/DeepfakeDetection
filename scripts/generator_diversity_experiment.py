"""Does training on several fake generators beat one, at a fixed training budget?

Pre-registered design (written before any result was seen)
-----------------------------------------------------------
Arm A  1000 real + 1000 fake, fakes all from `ms`          (frames-v1-norm train split)
Arm B  1000 real + 1000 fake, fakes 334 ms / 333 t2vz / 333 vc2 (frames-v4-diverse-norm train)
Same real videos, same fake count, same clip normalization, same frame sampling.

Eval pool (identical for both arms, source-disjoint from every training video), all from
frames-v4-diverse-norm: val-ms / val-t2vz / val-vc2 (200 real vs 200 fake each; the real
videos are shared) and test-pika (200 real vs 200 pika fakes; pika is never trained on).

Models: frozen CLIP ViT-B/16 and frozen MobileNetV4-conv-small features, standardized,
logistic regression with C fixed a priori to 0.1 (sensitivity grid reported, no tuning on
any eval set). Video score = mean frame P(fake). Primary metric: video ROC-AUC.

Hypotheses
  H1  B > A on pika AUC (paired bootstrap 95% CI of B-A excludes 0), for both backbones.
  H2  A and B are within noise on val-ms (diversity does not hurt the seen generator).
  H3  A is clearly worse than B on t2vz and vc2 (generators A never saw).
Controls
  - label-permutation control (train labels shuffled): pika AUC must be ~0.5.
  - Imager-1-Pro zero-shot on the same eval pool, as an external reference.
Uncertainty: 300 bootstrap replicates; each resamples train videos (refit), and eval videos
(shared by A and B so differences are paired).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).parent))
import eval_pretrained_detectors as ev  # noqa: E402

C_MAIN, C_GRID, BOOT, SEED = 0.1, (0.01, 0.1, 1.0), 300, 0


def backbone(name, device):
    import timm

    if name == "clip":
        return ev.clip_features(device)
    model = timm.create_model("mobilenetv4_conv_small", pretrained=True, num_classes=0)
    model.eval().to(device)
    return (lambda x: model(x)), ev.IMAGENET


def load(root):
    return json.loads((Path(root) / "manifest.json").read_text())["videos"]


def frame_table(rows):
    paths = [f["path"] for r in rows for f in r["frames"]]
    owner = np.repeat(np.arange(len(rows)), [len(r["frames"]) for r in rows])
    return paths, owner


def video_mean(frame_scores, owner, count):
    return np.bincount(owner, frame_scores, count) / np.bincount(owner, minlength=count)


def fit(x, y, c, device="cuda"):
    """L2 logistic regression with sklearn's objective (C * sum(loss) + |w|^2 / 2), via LBFGS."""
    mean, std = x.mean(0), x.std(0) + 1e-6
    z = torch.as_tensor((x - mean) / std, dtype=torch.float32, device=device)
    t = torch.as_tensor(y, dtype=torch.float32, device=device)
    w = torch.zeros(z.shape[1], device=device, requires_grad=True)
    b = torch.zeros(1, device=device, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], max_iter=200, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = (
            c
            * torch.nn.functional.binary_cross_entropy_with_logits(
                z @ w + b, t, reduction="sum"
            )
            + 0.5 * (w * w).sum()
        )
        loss.backward()
        return loss

    opt.step(closure)

    def predict(q):
        q = torch.as_tensor((q - mean) / std, dtype=torch.float32, device=device)
        return torch.sigmoid(q @ w + b).detach().cpu().numpy()

    return predict


def eval_sets(rows):
    """name -> (video indices, labels) over the v4 manifest."""
    out = {}
    real = {
        s: [i for i, r in enumerate(rows) if r["split"] == s and r["label"] == "real"]
        for s in ("val", "test")
    }
    for generator, split in (
        ("ms", "val"),
        ("t2vz", "val"),
        ("vc2", "val"),
        ("pika", "test"),
    ):
        fake = [
            i
            for i, r in enumerate(rows)
            if r["split"] == split and r["generator"] == generator
        ]
        idx = np.array(real[split] + fake)
        out[f"{split}-{generator}"] = (
            idx,
            np.array([0] * len(real[split]) + [1] * len(fake)),
        )
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data/genvidbench"))
    ap.add_argument("--output", type=Path, default=Path("runs/generator-diversity"))
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    root_a, root_b = args.data / "frames-v1-norm", args.data / "frames-v4-diverse-norm"
    rows_a = [r for r in load(root_a) if r["split"] == "train"]
    rows_b = load(root_b)
    train_b = [r for r in rows_b if r["split"] == "train"]
    assert {r["video_id"] for r in rows_a} & {
        r["video_id"] for r in rows_b if r["split"] != "train"
    } == set(), "train/eval overlap"
    assert sum(r["label"] == "real" for r in rows_a) == sum(
        r["label"] == "real" for r in train_b
    ) and {r["video_id"] for r in rows_a if r["label"] == "real"} == {
        r["video_id"] for r in train_b if r["label"] == "real"
    }, "arms must share the same real videos"
    evals = eval_sets(rows_b)
    results = {
        "design": __doc__,
        "commit": subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True
        ).stdout.strip(),
        "train_composition": {
            "A": {g: sum(r["generator"] == g for r in rows_a) for g in ("vript", "ms")},
            "B": {
                g: sum(r["generator"] == g for r in train_b)
                for g in ("vript", "ms", "t2vz", "vc2")
            },
        },
        "eval_sizes": {k: [int(len(v[0])), int(v[1].sum())] for k, v in evals.items()},
        "models": {},
    }
    pa, oa = frame_table(rows_a)
    pb, ob = frame_table(rows_b)
    rng = np.random.default_rng(SEED)
    for name in ("clip", "mnv4"):
        started = time.perf_counter()
        fn, stats = backbone(name, args.device)
        cache = args.output / f"features-{name}.npz"
        if cache.is_file():
            fa, fb = (np.load(cache)[k] for k in ("a", "b"))
        else:
            fa = ev.run(fn, root_a, pa, stats, args.device)
            fb = ev.run(fn, root_b, pb, stats, args.device)
            args.output.mkdir(parents=True, exist_ok=True)
            np.savez(cache, a=fa, b=fb)
        del fn
        torch.cuda.empty_cache()
        ya = np.array([int(r["label"] == "fake") for r in rows_a])
        yb_all = np.array([int(r["label"] == "fake") for r in rows_b])
        train_mask_b = np.array([r["split"] == "train" for r in rows_b])
        frame_train_b = train_mask_b[ob]
        xa, xb = fa, fb[frame_train_b]
        ya_f, yb_f = ya[oa], yb_all[ob][frame_train_b]
        own_a, own_b = (
            oa,
            np.searchsorted(np.flatnonzero(train_mask_b), ob[frame_train_b]),
        )

        def score_pool(predict, fb=fb):
            scores = video_mean(predict(fb), ob, len(rows_b))
            return {
                k: float(roc_auc_score(lab, scores[idx]))
                for k, (idx, lab) in evals.items()
            }, scores

        def make(c, x, y):
            return fit(x, y, c)

        res = {}
        for arm, x, y in (("A", xa, ya_f), ("B", xb, yb_f)):
            res[arm] = {}
            for c in C_GRID:
                res[arm][f"C={c}"], _ = score_pool(make(c, x, y))
            res[arm]["permuted"], _ = score_pool(make(C_MAIN, x, rng.permutation(y)))
        # paired bootstrap at C_MAIN
        draws = {k: [] for k in evals}
        diffs = {k: [] for k in evals}
        for _ in range(BOOT):
            tv = {}
            for arm, x, y, own in (("A", xa, ya_f, own_a), ("B", xb, yb_f, own_b)):
                videos = np.unique(own)
                pick = rng.choice(videos, len(videos))
                sel = np.concatenate([np.flatnonzero(own == v) for v in pick])
                tv[arm] = fit(x[sel], y[sel], C_MAIN)
            sc = {arm: video_mean(tv[arm](fb), ob, len(rows_b)) for arm in tv}
            for k, (idx, lab) in evals.items():
                boot = np.concatenate(
                    [
                        rng.choice(np.flatnonzero(lab == 0), (lab == 0).sum()),
                        rng.choice(np.flatnonzero(lab == 1), (lab == 1).sum()),
                    ]
                )
                a = roc_auc_score(lab[boot], sc["A"][idx][boot])
                b = roc_auc_score(lab[boot], sc["B"][idx][boot])
                draws[k].append((a, b))
                diffs[k].append(b - a)
        ci = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]  # noqa: E731
        res["bootstrap"] = {
            k: {
                "A_ci": ci([d[0] for d in draws[k]]),
                "B_ci": ci([d[1] for d in draws[k]]),
                "B_minus_A_mean": float(np.mean(diffs[k])),
                "B_minus_A_ci": ci(diffs[k]),
            }
            for k in evals
        }
        res["seconds"] = round(time.perf_counter() - started, 1)
        results["models"][name] = res
        print(
            name,
            json.dumps(res["A"]["C=0.1"]),
            json.dumps(res["B"]["C=0.1"]),
            flush=True,
        )
    # external reference on the same eval pool (no training involved)
    fn, stats = ev.imager_pro(args.device)
    pool = [i for i in range(len(rows_b)) if rows_b[i]["split"] != "train"]
    sub = [rows_b[i] for i in pool]
    paths, owner = frame_table(sub)
    s = video_mean(ev.run(fn, root_b, paths, stats, args.device), owner, len(sub))
    full = np.zeros(len(rows_b))
    full[pool] = s
    results["models"]["imager-1-pro-zero-shot"] = {
        k: float(roc_auc_score(lab, full[idx])) for k, (idx, lab) in evals.items()
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "results.json").write_text(json.dumps(results, indent=2))
    print("wrote", args.output / "results.json")


if __name__ == "__main__":
    main()
