"""Pinned GenVidBench subset: source-disjoint splits and sampled image frames."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import tempfile
from collections import Counter
from pathlib import Path

REPOSITORY = "jian-0/GenVidBench"
REVISION = "701cafb6f999d7ea0cbf3c354df6177311a4d824"
LABEL_FILE = "GenVidBench/Pair1_labels.txt"
LABEL_SHA256 = "311cc87114d1cdd0f38db0dbb1ab7d795a2d9813fc1ad3b86ec96dc772b85ff3"
ARCHIVES = {
    "vript": ("GenVidBench/Pair1/vript.rar", 49190751379),
    "ms": ("GenVidBench/Pair1/ms.rar", 2750170191),
    "pika": ("GenVidBench/Pair1/pika.rar", 8376651610),
}
SEED = 42
VIDEOS_PER_CLASS = {"train": 1000, "val": 200, "test": 200}
FRAMES_PER_VIDEO = 4


def _rank(value):
    return hashlib.sha256(f"{SEED}:{value}".encode()).hexdigest()


def _partition(group):
    bucket = int(_rank(group)[:8], 16) % 100
    return "train" if bucket < 70 else "val" if bucket < 85 else "test"


def select_videos(label_text, available, counts=None):
    """Keep original-source scenes and shared generator prompt UUIDs disjoint."""
    counts = counts or VIDEOS_PER_CLASS
    candidates = []
    for line in label_text.splitlines():
        path, label = line.rsplit(maxsplit=1)
        parts = Path(path).parts
        if len(parts) != 3 or parts[0] != "Pair1" or parts[1] not in ARCHIVES:
            continue
        generator, filename = parts[1:]
        if not re.fullmatch(r"[\w.-]+\.mp4", filename, flags=re.ASCII):
            raise ValueError(f"Unexpected video filename: {filename}")
        if label != ("0" if generator == "vript" else "1"):
            raise ValueError(f"Unexpected label for {path}")
        if filename not in available[generator]:
            continue
        stem = Path(filename).stem
        group = (
            "real:" + stem.rsplit("-Scene-", 1)[0]
            if generator == "vript"
            else "prompt:" + stem.split("-", 1)[1]
        )
        split = _partition(group)
        if generator != ("pika" if split == "test" else "ms") and generator != "vript":
            continue
        candidates.append(
            {
                "video_id": f"{generator}/{filename}",
                "filename": filename,
                "group": group,
                "generator": generator,
                "label": "real" if label == "0" else "fake",
                "split": split,
            }
        )
    selected, seen, totals = [], set(), Counter()
    for row in sorted(candidates, key=lambda row: _rank(row["video_id"])):
        key = (row["split"], row["label"])
        if row["group"] in seen or totals[key] >= counts[row["split"]]:
            continue
        selected.append(row)
        seen.add(row["group"])
        totals[key] += 1
    for split, count in counts.items():
        for label in ("fake", "real"):
            if totals[split, label] != count:
                raise ValueError(
                    f"Need {count} available {split}/{label} videos; found {totals[split, label]}"
                )
    return selected


def _inventory(archive):
    listing = subprocess.run(
        ["7z", "l", "-slt", "-ba", str(archive)],
        check=True,
        capture_output=True,
        text=True,
        stdin=subprocess.DEVNULL,
    ).stdout
    files = {}
    for line in listing.splitlines():
        if line.startswith("Path = "):
            name = line.removeprefix("Path = ").replace("\\", "/")
            if Path(name).suffix.lower() == ".mp4":
                filename = Path(name).name
                if filename in files:
                    raise ValueError(
                        f"Duplicate video basename in {archive}: {filename}"
                    )
                files[filename] = name
    return files


def _sample_frames(video, destination, row, count):
    import cv2
    import numpy as np
    from PIL import Image, ImageOps

    capture = cv2.VideoCapture(str(video))
    try:
        length = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not capture.isOpened() or length < count or not np.isfinite(fps) or fps <= 0:
            raise ValueError(f"Cannot sample {count} frames from {row['video_id']}")
        frames = []
        for number, index in enumerate(
            np.linspace(0.1 * (length - 1), 0.9 * (length - 1), count).astype(int)
        ):
            capture.set(cv2.CAP_PROP_POS_FRAMES, int(index))
            ok, frame = capture.read()
            if not ok:
                raise ValueError(f"Unreadable frame {index} in {row['video_id']}")
            image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            image = ImageOps.fit(image, (256, 256), method=Image.Resampling.BICUBIC)
            relative = (
                Path(row["split"])
                / row["label"]
                / f"{_rank(row['video_id'])[:24]}_{number}.jpg"
            )
            path = destination / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            image.save(path, quality=95, subsampling=0)
            frames.append(
                {
                    "path": relative.as_posix(),
                    "frame_index": int(index),
                    "timestamp": float(index / fps),
                }
            )
        return frames
    finally:
        capture.release()


def prepare_genvidbench(data_root):
    """Prepare only the selected videos; never download archives during training."""
    root = Path(data_root).expanduser().resolve() / "genvidbench"
    raw, prepared = root / "raw", root / "frames-v1"
    labels_path = raw / LABEL_FILE
    if not labels_path.is_file():
        raise FileNotFoundError(
            "Missing GenVidBench labels. Run the pinned hf download command in docs/fast-training.md first."
        )
    label_digest = hashlib.sha256(labels_path.read_bytes()).hexdigest()
    if label_digest != LABEL_SHA256:
        raise ValueError(
            "GenVidBench labels differ from the pinned release; rerun the documented download command"
        )
    recipe = {
        "repository": REPOSITORY,
        "revision": REVISION,
        "protocol": "small-source-disjoint-ms-to-pika-v1",
        "seed": SEED,
        "videos_per_class": VIDEOS_PER_CLASS,
        "frames_per_video": FRAMES_PER_VIDEO,
        "labels_sha256": label_digest,
    }
    if (prepared / "manifest.json").is_file():
        manifest = json.loads((prepared / "manifest.json").read_text())
        if manifest["recipe"] != recipe:
            raise ValueError("Prepared dataset recipe differs; use a fresh data root")
        if not all(
            (prepared / frame["path"]).is_file()
            for row in manifest["videos"]
            for frame in row["frames"]
        ):
            raise FileNotFoundError(
                "Prepared frames are incomplete; remove frames-v1 and rerun preparation"
            )
        return recipe_config(prepared)
    if prepared.exists():
        raise FileExistsError(f"Refusing to overwrite existing data: {prepared}")
    if shutil.which("7z") is None:
        raise RuntimeError(
            "Video preparation requires 7z with RAR support (Ubuntu: sudo apt install 7zip)"
        )
    archives = {name: raw / path for name, (path, _) in ARCHIVES.items()}
    for name, archive in archives.items():
        if not archive.is_file() or archive.stat().st_size != ARCHIVES[name][1]:
            raise FileNotFoundError(
                f"Missing or incomplete archive: {archive}. Rerun the pinned download command."
            )
    from rich.console import Console

    console = Console(stderr=True)
    console.print("Reading archive inventories; full extraction is not needed…")
    inventories = {name: _inventory(path) for name, path in archives.items()}
    rows = select_videos(labels_path.read_text(), inventories)
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="preparing-", dir=root) as stage:
        stage = Path(stage)
        output = stage / "frames"
        output.mkdir()
        for generator, archive in archives.items():
            selected = [row for row in rows if row["generator"] == generator]
            with tempfile.TemporaryDirectory(prefix="videos-", dir=stage) as extracted:
                names = stage / "selection.txt"
                names.write_text(
                    "\n".join(
                        inventories[generator][row["filename"]] for row in selected
                    )
                    + "\n"
                )
                console.print(
                    f"Extracting {len(selected)} selected {generator} videos…"
                )
                result = subprocess.run(
                    [
                        "7z",
                        "e",
                        "-y",
                        "-spd",
                        str(archive),
                        f"@{names}",
                        f"-o{extracted}",
                    ],
                    capture_output=True,
                    text=True,
                    stdin=subprocess.DEVNULL,
                )
                if result.returncode:
                    raise RuntimeError(
                        f"7z extraction failed for {archive}: {result.stderr[-1000:]}"
                    )
                for index, row in enumerate(selected):
                    video = Path(extracted) / row["filename"]
                    if video.is_symlink() or not video.is_file():
                        raise ValueError(f"Missing or unsafe video: {row['video_id']}")
                    row["frames"] = _sample_frames(video, output, row, FRAMES_PER_VIDEO)
                    if (index + 1) % 100 == 0:
                        console.print(
                            f"Prepared {index + 1}/{len(selected)} {generator} videos"
                        )
        (output / "manifest.json").write_text(
            json.dumps({"recipe": recipe, "videos": rows}, indent=2)
        )
        output.rename(prepared)
    console.print(
        f"Prepared {len(rows):,} videos / {len(rows) * FRAMES_PER_VIDEO:,} frames at {prepared}"
    )
    return recipe_config(prepared)


def recipe_config(prepared):
    from .settings import DatasetSettings

    return DatasetSettings.model_validate(
        {
            "mode": "dataset",
            "seed": SEED,
            "device": "cuda",
            "data": {"root": str(prepared)},
            "models": {
                "mobilenetv4_genvidbench": {
                    "architecture": "mobilenetv4_conv_small",
                    "display_name": "MobileNetV4 Small (GenVidBench)",
                    "pretrained": True,
                    "image_size": 224,
                    "train_preprocessing": {
                        "center_crop": True,
                        "random_resized_crop": False,
                        "random_flip": False,
                    },
                    "output_dir": "runs/genvidbench-fast",
                    "batch_size": 32,
                    "num_workers": 2,
                    "training": {
                        "strategy": "linear_probe",
                        "epochs": 30,
                        "batch_size": 32,
                        "num_workers": 2,
                        "lr": 0.003,
                        "weight_decay": 0.0001,
                        "early_stop_patience": 5,
                    },
                }
            },
        }
    )
