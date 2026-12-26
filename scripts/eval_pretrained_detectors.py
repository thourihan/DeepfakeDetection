"""Score public pretrained detectors (and a CLIP linear probe) on the GenVidBench frames.

Every model sees the same center-cropped 224px frames from `frames-v1`. Frame scores
are averaged per video; we report video-level ROC-AUC on the ms validation split
(same generator as training) and on the held-out pika test split.

    python scripts/eval_pretrained_detectors.py --models imager-tiny clip-probe
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

IMAGENET = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
CLIP = ((0.4815, 0.4578, 0.4082), (0.2686, 0.2613, 0.2758))
SIGLIP = ((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))


def transform(stats):
    return transforms.Compose(
        [
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(*stats),
        ]
    )


class Frames(Dataset):
    def __init__(self, root, items, tf):
        self.root, self.items, self.tf = root, items, tf

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        path = self.items[index]
        return self.tf(Image.open(self.root / path).convert("RGB"))


def run(fn, root, items, stats, device, batch=64):
    loader = DataLoader(
        Frames(root, items, transform(stats)), batch_size=batch, num_workers=4
    )
    out = []
    with torch.no_grad():
        for images in loader:
            out.append(fn(images.to(device)).float().cpu())
    return torch.cat(out).numpy()


# ---- detectors: each returns (callable images -> P(fake) or features, stats) -------


def imager_tiny(device):
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file

    model = models.resnet50(weights=None)
    model.fc = nn.Sequential(nn.Dropout(0.0), nn.Linear(model.fc.in_features, 2))
    path = hf_hub_download("Imagers/Imager-1-tiny", "model_imager-1-tiny.safetensors")
    model.load_state_dict(load_file(path))
    model.eval().to(device)
    return (lambda x: model(x).softmax(-1)[:, 1]), IMAGENET  # 1 = AI-generated


def imager_pro(device):
    from huggingface_hub import hf_hub_download

    model = models.convnext_base(weights=None)
    model.classifier[2] = nn.Linear(model.classifier[2].in_features, 2)
    path = hf_hub_download("Imagers/imager-1-pro", "pytorch_model.bin")
    state = torch.load(path, map_location="cpu", weights_only=True)["state_dict"]
    model.load_state_dict(state)
    model.eval().to(device)
    return (lambda x: model(x).softmax(-1)[:, 1]), IMAGENET  # 1 = ai_generated


def hf_classifier(repo, fake_label, stats):
    def build(device):
        from transformers import AutoModelForImageClassification

        model = AutoModelForImageClassification.from_pretrained(repo).eval().to(device)
        index = next(
            int(i) for i, name in model.config.id2label.items() if name == fake_label
        )
        return (lambda x: model(pixel_values=x).logits.softmax(-1)[:, index]), stats

    return build


def clip_features(device):
    import timm

    model = timm.create_model(
        "vit_base_patch16_clip_224.openai", pretrained=True, num_classes=0
    )
    model.eval().to(device)
    return (lambda x: model(x)), CLIP


ZERO_SHOT = {
    "imager-tiny": imager_tiny,
    "imager-pro": imager_pro,
    "siglip2-deepguard": hf_classifier("king1oo1/deepfake-model", "Fake", SIGLIP),
    "vit-deepfake-v2": hf_classifier(
        "prithivMLmods/Deep-Fake-Detector-v2-Model", "Deepfake", SIGLIP
    ),
}


def video_auc(rows, split, score_of):
    rows = [r for r in rows if r["split"] == split]
    scores = [np.mean([score_of[f["path"]] for f in r["frames"]]) for r in rows]
    labels = [int(r["label"] == "fake") for r in rows]
    return float(roc_auc_score(labels, scores))


def sample_rows(rows, per_class, train_per_class):
    """Hash-ordered, label-balanced subsample so reruns score identical videos."""
    kept, counts = [], {}
    for row in sorted(
        rows, key=lambda r: hashlib.sha256(r["video_id"].encode()).hexdigest()
    ):
        limit = train_per_class if row["split"] == "train" else per_class
        key = (row["split"], row["label"])
        if limit is not None and counts.get(key, 0) >= limit:
            continue
        counts[key] = counts.get(key, 0) + 1
        kept.append(row)
    return kept


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--models",
        nargs="+",
        default=[*ZERO_SHOT, "clip-probe"],
        choices=[*ZERO_SHOT, "clip-probe"],
    )
    parser.add_argument(
        "--frames", type=Path, default=Path("data/genvidbench/frames-v1")
    )
    parser.add_argument("--output", type=Path, default=Path("runs/pretrained-eval"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--videos-per-class",
        type=int,
        default=100,
        help="Deterministic sample per (split, label) for val/test (0 = all); ~2.5 min",
    )
    parser.add_argument(
        "--train-videos-per-class",
        type=int,
        default=250,
        help="Sample for the CLIP probe's training split (0 = all)",
    )
    args = parser.parse_args()
    rows = json.loads((args.frames / "manifest.json").read_text())["videos"]
    rows = sample_rows(
        rows, args.videos_per_class or None, args.train_videos_per_class or None
    )
    paths = {
        split: [f["path"] for r in rows if r["split"] == split for f in r["frames"]]
        for split in ("train", "val", "test")
    }
    print({s: len(p) for s, p in paths.items()}, "frames", flush=True)
    results = {}
    for name in args.models:
        print(f"== {name}", flush=True)
        started = time.perf_counter()
        try:
            if name == "clip-probe":
                fn, stats = clip_features(args.device)
                features = {
                    s: run(fn, args.frames, paths[s], stats, args.device) for s in paths
                }
                label = {
                    f["path"]: int(r["label"] == "fake")
                    for r in rows
                    for f in r["frames"]
                }
                y = [label[p] for p in paths["train"]]
                scaler = (features["train"].mean(0), features["train"].std(0) + 1e-6)
                z = {s: (x - scaler[0]) / scaler[1] for s, x in features.items()}
                clf = LogisticRegression(C=0.1, max_iter=2000).fit(z["train"], y)
                scores = {
                    s: dict(zip(paths[s], clf.predict_proba(z[s])[:, 1], strict=True))
                    for s in ("val", "test")
                }
            else:
                fn, stats = ZERO_SHOT[name](args.device)
                scores = {
                    s: dict(
                        zip(
                            paths[s],
                            run(fn, args.frames, paths[s], stats, args.device),
                            strict=True,
                        )
                    )
                    for s in ("val", "test")
                }
            results[name] = {
                "val_ms_video_auc": video_auc(rows, "val", scores["val"]),
                "test_pika_video_auc": video_auc(rows, "test", scores["test"]),
            }
        except (
            Exception
        ) as error:  # keep going: one broken checkpoint must not hide the rest
            results[name] = {"error": f"{type(error).__name__}: {str(error)[:300]}"}
        results[name]["seconds"] = round(time.perf_counter() - started, 1)
        print(json.dumps(results[name]), flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "results.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
