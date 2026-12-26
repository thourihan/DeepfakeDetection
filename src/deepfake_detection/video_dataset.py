"""Pinned GenVidBench subset: source-disjoint splits and sampled image frames."""

from __future__ import annotations

import hashlib
import json
import multiprocessing
import os
import re
import shutil
import subprocess
import tempfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

REPOSITORY = "jian-0/GenVidBench"
REVISION = "701cafb6f999d7ea0cbf3c354df6177311a4d824"
LABEL_FILE = "GenVidBench/Pair1_labels.txt"
LABEL_SHA256 = "311cc87114d1cdd0f38db0dbb1ab7d795a2d9813fc1ad3b86ec96dc772b85ff3"
ARCHIVES = {
    "vript": ("GenVidBench/Pair1/vript.rar", 49190751379),
    "ms": ("GenVidBench/Pair1/ms.rar", 2750170191),
    "pika": ("GenVidBench/Pair1/pika.rar", 8376651610),
    "t2vz": ("GenVidBench/Pair1/t2vz.rar", 5269180979),
    "vc2": ("GenVidBench/Pair1/vc2.rar", 8441750517),
}
SEED = 42
VIDEOS_PER_CLASS = {"train": 1000, "val": 200, "test": 200}
FRAMES_PER_VIDEO = 4
# Larger recipe: several scenes per original source video, train split only.
# Val/test selection is identical to the default recipe so results stay comparable.
LARGE_VIDEOS_PER_CLASS = {"train": 4500, "val": 200, "test": 200}
LARGE_TRAIN_SCENES_PER_GROUP = 6
HELD_OUT_GENERATOR = "pika"
# name -> (frames directory, per-class counts, train scenes per source, train/val fakes)
PROFILES = {
    "fast": ("frames-v1", None, 1, ("ms",)),
    # Same videos as "fast", but every clip is re-encoded through one fixed chain first.
    "fast-normalized": ("frames-v1-norm", None, 1, ("ms",)),
    "large": ("frames-v2-large", "large", LARGE_TRAIN_SCENES_PER_GROUP, ("ms",)),
    "multigen": (
        "frames-v3-multigen",
        "large",
        LARGE_TRAIN_SCENES_PER_GROUP,
        ("ms", "t2vz", "vc2"),
    ),
    # Same real videos and budget as "fast-normalized", but the fakes are spread over
    # three generators; val has 200 fakes per generator so each can be scored alone.
    "diverse-normalized": (
        "frames-v4-diverse-norm",
        None,
        1,
        ("ms", "t2vz", "vc2"),
    ),
}
# Extra pika clips from the train partition, so pika can be a training generator when
# another generator is held out (leave-one-generator-out). No val/test videos.
LOGO_COUNTS = {"train": 333, "val": 0, "test": 0}
PROFILES["pika-train-normalized"] = ("frames-v5-pika-train-norm", "logo", 1, ("pika",))
# profile -> split -> generator -> fake videos (replaces the per-class fake count)
QUOTAS = {
    "diverse-normalized": {
        "train": {"ms": 334, "t2vz": 333, "vc2": 333},
        "val": {"ms": 200, "t2vz": 200, "vc2": 200},
    }
}


def _rank(value):
    return hashlib.sha256(f"{SEED}:{value}".encode()).hexdigest()


def _partition(group):
    bucket = int(_rank(group)[:8], 16) % 100
    return "train" if bucket < 70 else "val" if bucket < 85 else "test"


def select_videos(
    label_text,
    available,
    counts=None,
    train_per_group=1,
    train_fakes=("ms",),
    quotas=None,
):
    """Keep original-source scenes and shared generator prompt UUIDs disjoint."""
    counts = counts or VIDEOS_PER_CLASS
    candidates = []
    for line in label_text.splitlines():
        path, label = line.rsplit(maxsplit=1)
        parts = Path(path).parts
        if len(parts) != 3 or parts[0] != "Pair1" or parts[1] not in available:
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
        allowed = (HELD_OUT_GENERATOR,) if split == "test" else train_fakes
        if generator != "vript" and generator not in allowed:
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
    quotas = quotas or {}
    wanted = {(s, label): n for s, n in counts.items() for label in ("fake", "real")}
    for split, per_generator in quotas.items():
        wanted[split, "fake"] = sum(per_generator.values())
    selected, used, totals, taken = [], Counter(), Counter(), Counter()
    for row in sorted(candidates, key=lambda row: _rank(row["video_id"])):
        key = (row["split"], row["label"])
        limit = train_per_group if row["split"] == "train" else 1
        if used[row["group"]] >= limit or totals[key] >= wanted[key]:
            continue
        if row["label"] == "fake" and row["split"] in quotas:
            slot = (row["split"], row["generator"])
            if taken[slot] >= quotas[row["split"]].get(row["generator"], 0):
                continue
            taken[slot] += 1
        selected.append(row)
        used[row["group"]] += 1
        totals[key] += 1
    for (split, label), count in wanted.items():
        if totals[split, label] != count:
            raise ValueError(
                f"Need {count} available {split}/{label} videos; found {totals[split, label]}"
            )
    return selected


def _listed_paths(archive):
    """Paths inside an archive. unrar reads RAR; 7z reads the rest (and RAR if it can)."""
    if archive.suffix == ".rar" and shutil.which("unrar"):
        command, prefix = ["unrar", "lb", str(archive)], ""
    else:
        command, prefix = ["7z", "l", "-slt", "-ba", str(archive)], "Path = "
    listing = subprocess.run(
        command,
        check=True,
        capture_output=True,
        text=True,
        stdin=subprocess.DEVNULL,
    ).stdout
    return [
        line.removeprefix(prefix)
        for line in listing.splitlines()
        if line.startswith(prefix)
    ]


def _inventory(archive):
    files = {}
    for path in _listed_paths(archive):
        name = path.replace("\\", "/")
        if Path(name).suffix.lower() == ".mp4":
            filename = Path(name).name
            if filename in files:
                raise ValueError(f"Duplicate video basename in {archive}: {filename}")
            files[filename] = name
    return files


def _sidecar(cache, row):
    return cache / f"{_rank(row['video_id'])[:24]}.json"


def _cached_frames(cache, row):
    """Frames sampled earlier for this video, if every file is still present."""
    sidecar = _sidecar(cache, row)
    if not sidecar.is_file():
        return None
    frames = json.loads(sidecar.read_text())
    if len(frames) != FRAMES_PER_VIDEO or not all(
        (cache / "frames" / frame["path"]).is_file() for frame in frames
    ):
        return None
    return frames


def _store_frames(cache, row, frames):
    _sidecar(cache, row).write_text(json.dumps(frames))


def _link_frames(source_root, target_root, frames):
    """Hard-link frames between directories: no extra disk space."""
    for frame in frames:
        source, target = source_root / frame["path"], target_root / frame["path"]
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(source, target)
        except OSError:
            shutil.copy2(source, target)


def _adopt_prepared(root, cache, normalized):
    """Seed the cache from earlier prepared datasets so their work is not repeated."""
    for manifest_path in sorted(root.glob("frames-v*/manifest.json")):
        manifest = json.loads(manifest_path.read_text())
        if bool(manifest["recipe"].get("normalized_clips")) != normalized:
            continue
        for row in manifest["videos"]:
            frames = row.get("frames", [])
            if len(frames) != FRAMES_PER_VIDEO or _cached_frames(cache, row):
                continue
            if not all((manifest_path.parent / f["path"]).is_file() for f in frames):
                continue
            _link_frames(manifest_path.parent, cache / "frames", frames)
            _store_frames(cache, row, frames)


def _sample_normalized(video, destination, row, count):
    """Re-encode through the fixed chain, then sample frames from the result."""
    from .clips import normalize

    with tempfile.TemporaryDirectory(prefix="norm-") as work:
        clip = Path(work) / "clip.mp4"
        normalize(video, clip)
        return _sample_frames(clip, destination, row, count)


def _context():
    # fork can deadlock once torch/CUDA threads exist in the parent; spawn is always safe
    return multiprocessing.get_context("spawn")


def _workers():
    return max(1, min(14, (os.cpu_count() or 2) - 2))


def _extract(archive, entries, destination, stage):
    names = stage / "selection.txt"
    names.write_text("\n".join(entries) + "\n")
    if archive.suffix == ".rar" and shutil.which("unrar"):
        command = ["unrar", "e", "-y", "-idq", str(archive), f"@{names}"]
        command.append(f"{destination}/")
    else:
        command = ["7z", "e", "-y", "-spd", str(archive), f"@{names}"]
        command.append(f"-o{destination}")
    result = subprocess.run(
        command, capture_output=True, text=True, stdin=subprocess.DEVNULL
    )
    if result.returncode:
        output_text = result.stdout + result.stderr
        hint = (
            " Ubuntu's 7zip package cannot decompress RAR; install unrar "
            "(sudo apt install unrar, needs multiverse) and rerun."
            if "Unsupported Method" in output_text
            else ""
        )
        raise RuntimeError(
            f"Extraction failed for {archive}: {output_text[-1000:]}{hint}"
        )


def _sample_frames(video, destination, row, count):
    import cv2
    import numpy as np
    from PIL import Image, ImageOps

    # One decoder thread per worker: parallelism comes from the process pool.
    os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "threads;1")
    cv2.setNumThreads(1)
    capture = cv2.VideoCapture(str(video))
    frames = []
    try:
        length = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = capture.get(cv2.CAP_PROP_FPS)
        # Very short clips repeat frames rather than failing the whole preparation.
        if not capture.isOpened() or length < 1 or not np.isfinite(fps) or fps <= 0:
            raise ValueError(f"Cannot sample {count} frames from {row['video_id']}")
        targets = np.linspace(0.1 * (length - 1), 0.9 * (length - 1), count).astype(int)
        wanted = {}
        for number, index in enumerate(targets):
            wanted.setdefault(int(index), []).append(number)
        # Sequential grab() is far cheaper than OpenCV's frame-accurate seeking.
        for position in range(int(targets.max()) + 1):
            if not capture.grab():
                raise ValueError(f"Unreadable frame {position} in {row['video_id']}")
            if position not in wanted:
                continue
            ok, frame = capture.retrieve()
            if not ok:
                raise ValueError(f"Unreadable frame {position} in {row['video_id']}")
            image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            image = ImageOps.fit(image, (256, 256), method=Image.Resampling.BICUBIC)
            for number in wanted[position]:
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
                        "frame_index": position,
                        "timestamp": float(position / fps),
                    }
                )
        frames.sort(key=lambda frame: frame["path"])
        return frames
    except ValueError:
        for frame in frames:
            (destination / frame["path"]).unlink(missing_ok=True)
        raise
    finally:
        capture.release()


def prepare_genvidbench(data_root, profile="fast"):
    """Prepare only the selected videos; never download archives during training."""
    root = Path(data_root).expanduser().resolve() / "genvidbench"
    directory, size, per_group, train_fakes = PROFILES[profile]
    counts = {"large": LARGE_VIDEOS_PER_CLASS, "logo": LOGO_COUNTS}.get(
        size, VIDEOS_PER_CLASS
    )
    raw = root / "raw"
    prepared = root / directory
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
        "videos_per_class": counts,
        "frames_per_video": FRAMES_PER_VIDEO,
        "labels_sha256": label_digest,
    }
    if per_group > 1:
        recipe["train_scenes_per_source"] = per_group
    normalized = profile.endswith("normalized")
    if normalized:
        from . import clips

        recipe["normalized_clips"] = {
            "size": clips.SIZE,
            "fps": clips.FPS,
            "codec": "mpeg4",
            "qscale": 6,  # no longer a real setting; kept so existing manifests still match
        }
    if train_fakes != ("ms",):
        recipe["train_fake_generators"] = list(train_fakes)
    quotas = QUOTAS.get(profile)
    if quotas:
        recipe["fake_quota"] = quotas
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
                f"Prepared frames are incomplete; remove {prepared.name} and rerun preparation"
            )
        return recipe_config(prepared)
    if prepared.exists():
        raise FileExistsError(f"Refusing to overwrite existing data: {prepared}")
    if shutil.which("7z") is None and shutil.which("unrar") is None:
        raise RuntimeError(
            "Video preparation requires unrar (Ubuntu: sudo apt install unrar) "
            "or an official 7-Zip build with RAR support"
        )
    needed = ("vript", *train_fakes, HELD_OUT_GENERATOR)
    archives = {name: raw / ARCHIVES[name][0] for name in needed}
    for name, archive in archives.items():
        if not archive.is_file() or archive.stat().st_size != ARCHIVES[name][1]:
            raise FileNotFoundError(
                f"Missing or incomplete archive: {archive}. Rerun the pinned download command."
            )
    from rich.console import Console

    console = Console(stderr=True)
    console.print("Reading archive inventories; full extraction is not needed…")
    inventories = {name: _inventory(path) for name, path in archives.items()}
    labels = labels_path.read_text()
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="preparing-", dir=root) as stage:
        stage = Path(stage)
        output = stage / "frames"
        output.mkdir()
        cache = root / f"frame-cache-f{FRAMES_PER_VIDEO}{'-norm' if normalized else ''}"
        (cache / "frames").mkdir(parents=True, exist_ok=True)
        _adopt_prepared(root, cache, normalized)
        done, rejected = {}, set()
        while True:
            # Corrupt clips are dropped and replaced by the next candidate in rank order.
            usable = {
                name: {f for f in files if (name, f) not in rejected}
                for name, files in inventories.items()
            }
            rows = select_videos(labels, usable, counts, per_group, train_fakes, quotas)
            for row in rows:
                if row["video_id"] not in done:
                    frames = _cached_frames(cache, row)
                    if frames:
                        done[row["video_id"]] = frames
            todo = [row for row in rows if row["video_id"] not in done]
            if not todo:
                break
            for generator, archive in archives.items():
                selected = [row for row in todo if row["generator"] == generator]
                if not selected:
                    continue
                with tempfile.TemporaryDirectory(
                    prefix="videos-", dir=stage
                ) as extracted:
                    console.print(
                        f"Extracting {len(selected)} selected {generator} videos…"
                    )
                    _extract(
                        archive,
                        [inventories[generator][row["filename"]] for row in selected],
                        Path(extracted),
                        stage,
                    )
                    for row in selected:
                        video = Path(extracted) / row["filename"]
                        if video.is_symlink() or not video.is_file():
                            raise ValueError(
                                f"Missing or unsafe video: {row['video_id']}"
                            )
                    with ProcessPoolExecutor(
                        max_workers=_workers(), mp_context=_context()
                    ) as pool:
                        futures = {
                            pool.submit(
                                _sample_normalized if normalized else _sample_frames,
                                Path(extracted) / row["filename"],
                                cache / "frames",
                                row,
                                FRAMES_PER_VIDEO,
                            ): row
                            for row in selected
                        }
                        for count, future in enumerate(as_completed(futures), 1):
                            row = futures[future]
                            try:
                                frames = future.result()
                                _store_frames(cache, row, frames)
                                done[row["video_id"]] = frames
                            except ValueError as error:
                                rejected.add((generator, row["filename"]))
                                console.print(f"Skipping unusable video: {error}")
                            if count % 100 == 0:
                                console.print(
                                    f"Prepared {count}/{len(selected)} {generator} videos"
                                )
        for row in rows:
            row["frames"] = done[row["video_id"]]
            _link_frames(cache / "frames", output, row["frames"])
        (output / "manifest.json").write_text(
            json.dumps({"recipe": recipe, "videos": rows}, indent=2)
        )
        output.rename(prepared)
    console.print(
        f"Prepared {len(rows):,} videos / {len(rows) * FRAMES_PER_VIDEO:,} frames at {prepared}"
    )
    return recipe_config(prepared)


def finetune_variant(cfg):
    """Same prepared frames, but train the whole backbone with flip augmentation."""
    model = next(iter(cfg.models.values()))
    model.display_name = "MobileNetV4 Small (GenVidBench, fine-tuned)"
    model.output_dir = Path("runs/genvidbench-finetune")
    model.train_preprocessing.random_flip = True
    training = model.training
    training.strategy = "finetune"
    training.epochs = 15
    training.lr = 0.0003
    training.weight_decay = 0.01
    training.early_stop_patience = 4
    training.monitor = "loss"
    # JPEG decoding, not the GPU, limits small models on this laptop.
    training.num_workers = model.num_workers = 6
    return cfg


def large_variant(cfg):
    """Fine-tune a larger pretrained backbone (weights already in the local cache)."""
    cfg = finetune_variant(cfg)
    name, model = next(iter(cfg.models.items()))
    model.architecture = "timm:efficientnet_b3"
    model.display_name = "EfficientNet-B3 (GenVidBench, fine-tuned)"
    model.output_dir = Path(f"runs/{name}")
    model.training.epochs = 12
    return cfg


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
