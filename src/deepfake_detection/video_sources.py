"""Turn any folder of clips into prepared frames that benchmark and training can read.

Clips go through the same chain as the GenVidBench data (clips.normalize, then evenly
spaced frames), so a new source differs from the old ones only in its content.
"""

from __future__ import annotations

import json
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from .clips import FPS, SIZE, normalize
from .video_dataset import _context, _partition, _rank, _sample_frames, _workers

VIDEO_SUFFIXES = {".mp4", ".mov", ".webm", ".mkv", ".avi"}
SPLITS = ("train", "val", "test")
# names the GenVidBench rows already use in the benchmark
RESERVED_SOURCES = ("vript", "genvidbench")
SAVE_EVERY = 50


def _prepare_one(job):
    video, output, row, count, max_side = job
    try:
        with tempfile.TemporaryDirectory(prefix="source-") as work:
            clip = Path(work) / "clip.mp4"
            normalize(video, clip, max_side=max_side)
            return {**row, "frames": _sample_frames(clip, output, row, count)}, None
    except Exception as error:  # reported to the caller, which counts failures
        return None, f"{video}: {error}"


def prepare_clips(
    clips: Path,
    output: Path,
    *,
    source: str,
    label: str,
    generator: str | None = None,
    split: str | None = None,
    limit: int | None = None,
    frames: int = 4,
    max_side: int | None = None,
    workers: int | None = None,
) -> dict:
    """Add the videos under `clips` to the prepared dataset in `output`.

    `source` names the collection the clips come from. Splits are assigned per source
    video (the path inside `clips`, up to "-Scene-") unless `split` fixes one. `limit` picks a
    deterministic subset.
    """
    if label not in ("real", "fake"):
        raise ValueError("label must be 'real' or 'fake'")
    if label == "fake" and not generator:
        raise ValueError("fake clips need a generator name")
    if source in RESERVED_SOURCES:
        raise ValueError(f"source {source!r} is reserved for the GenVidBench data")
    if limit is not None and limit < 1:
        raise ValueError("limit must be at least 1")
    if split not in (None, *SPLITS):
        raise ValueError(f"split must be one of {SPLITS}")
    clips, output = Path(clips), Path(output)
    generator = generator or source
    videos = [p for p in clips.rglob("*") if p.suffix.lower() in VIDEO_SUFFIXES]
    if not videos:
        raise ValueError(f"No videos under {clips}")
    videos = sorted(videos, key=lambda p: _rank(p.relative_to(clips).as_posix()))
    videos = videos[:limit]

    recipe = {
        "repository": "local",
        "normalized_clips": {"size": SIZE, "fps": FPS, "codec": "mpeg4"},
        "frames_per_video": frames,
        "max_side": max_side,
    }
    manifest_path = output / "manifest.json"
    manifest = {"recipe": recipe, "videos": [], "failed": []}
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text())
        if manifest["recipe"] != recipe:
            raise ValueError(f"{output} was prepared with different settings")
    known = {row["video_id"] for row in manifest["videos"]}

    jobs = []
    for video in videos:
        name = video.relative_to(clips).as_posix()
        video_id = f"{source}/{generator}/{name}"
        if video_id in known:
            continue
        stem = Path(name).with_suffix("").as_posix()
        group = f"{source}:{stem.rsplit('-Scene-', 1)[0]}"
        row = {
            "video_id": video_id,
            "group": group,
            "source": source,
            "generator": generator,
            "label": label,
            "split": split or _partition(group),
        }
        jobs.append((video, output, row, frames, max_side))

    output.mkdir(parents=True, exist_ok=True)
    added, failed = 0, []
    with ProcessPoolExecutor(workers or _workers(), mp_context=_context()) as pool:
        for done, (row, error) in enumerate(pool.map(_prepare_one, jobs), 1):
            if error:
                failed.append(error)
            else:
                manifest["videos"].append(row)
                added += 1
            if done % SAVE_EVERY == 0 and added:  # an interrupted run can resume
                manifest_path.write_text(json.dumps(manifest))
    if jobs and not added:
        raise ValueError(f"Every clip failed; first error: {failed[0]}")
    manifest["failed"] += failed
    manifest_path.write_text(json.dumps(manifest))
    return {"added": added, "failed": len(failed), "total": len(manifest["videos"])}
