"""How much do re-encoding and downscaling hurt the detectors? (issue #106)

Takes 600 held-out eval videos (100 real + 100 fake for each of ms, t2vz, vc2 from val,
and for pika from test; the 200 real videos are split 100 val / 100 test), degrades each
ORIGINAL clip the way a chat app or upload site would, then runs our normal pipeline
(fixed re-encode, 4 frames, 224px crop) and scores it.

Settings (applied to the original clip, H.264):
  clean    no degradation (control; matches the numbers in #105)
  hd-mid   at most 480 px tall, 800 kbit/s
  low      at most 240 px tall, 200 kbit/s, 12 fps
  tiny     at most 144 px tall, 80 kbit/s, 8 fps
  twice    hd-mid, then hd-mid again (re-upload)

Detectors: the packaged CLIP probe (`clip-probe-mixed`) and Imager-1-Pro (its own
cutoff 0.64). Per setting: video AUC per generator, and at each detector's fixed cutoff the
share of real clips flagged fake and of fake clips caught. The probe is the packaged `clip-probe-mixed` detector and uses its own cutoff.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from pathlib import Path

import av
import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).parent))
import eval_pretrained_detectors as ev  # noqa: E402
import generator_diversity_experiment as gd  # noqa: E402

from deepfake_detection import detectors  # noqa: E402
from deepfake_detection import video_dataset as vd  # noqa: E402
from deepfake_detection.clips import normalize  # noqa: E402

SETTINGS = {
    "clean": None,
    "hd-mid": (480, 800_000, None),
    "low": (240, 200_000, 12),
    "tiny": (144, 80_000, 8),
    "twice": (480, 800_000, None),
}
PER = 100


def degrade(source, target, height, bitrate, fps):
    with av.open(str(source)) as reader:
        stream = reader.streams.video[0]
        stream.thread_count = 1
        rate = float(stream.average_rate or 24)
        rate = min(rate, fps) if fps else rate
        h = min(height, stream.height)
        w = max(2, round(stream.width * h / stream.height / 2) * 2)
        h = max(2, h // 2 * 2)
        with av.open(str(target), "w") as writer:
            out = writer.add_stream("libx264", rate=round(rate))
            out.width, out.height, out.pix_fmt = w, h, "yuv420p"
            out.bit_rate = bitrate
            out.codec_context.time_base = Fraction(1, round(rate))
            out.options = {"preset": "veryfast"}
            next_time, count = 0.0, 0
            for frame in reader.decode(stream):
                if frame.pts is None:
                    continue
                now = float(frame.pts * stream.time_base)
                if now + 1e-6 < next_time:
                    continue
                next_time += 1.0 / rate
                new = frame.reformat(width=w, height=h, format="yuv420p")
                new.pts = count
                new.time_base = Fraction(1, round(rate))
                count += 1
                for packet in out.encode(new):
                    writer.mux(packet)
            for packet in out.encode():
                writer.mux(packet)


def job(original, setting, row, destination):
    spec = SETTINGS[setting]
    with tempfile.TemporaryDirectory(prefix="robust-") as work:
        source = Path(original)
        if spec:
            first = Path(work) / "a.mp4"
            degrade(source, first, *spec)
            source = first
            if setting == "twice":
                second = Path(work) / "b.mp4"
                degrade(first, second, *spec)
                source = second
        clip = Path(work) / "n.mp4"
        normalize(source, clip)
        return vd._sample_frames(clip, Path(destination), row, 4)


def pick(rows):
    def key(r):
        return hashlib.sha256(r["video_id"].encode()).hexdigest()

    chosen = []
    for split in ("val", "test"):
        real = sorted(
            (r for r in rows if r["split"] == split and r["label"] == "real"), key=key
        )
        chosen += real[:PER]
    for generator, split in (
        ("ms", "val"),
        ("t2vz", "val"),
        ("vc2", "val"),
        ("pika", "test"),
    ):
        fake = sorted(
            (r for r in rows if r["split"] == split and r["generator"] == generator),
            key=key,
        )
        chosen += fake[:PER]
    return chosen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data/genvidbench"))
    ap.add_argument("--output", type=Path, default=Path("runs/robustness"))
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    rows_b = gd.load(args.data / "frames-v4-diverse-norm")
    chosen = pick(rows_b)
    work = args.data / "robustness"
    originals = work / "originals"
    originals.mkdir(parents=True, exist_ok=True)
    raw = args.data / "raw"
    for generator in sorted({r["generator"] for r in chosen}):
        wanted = [r for r in chosen if r["generator"] == generator]
        wanted = [r for r in wanted if not (originals / r["filename"]).is_file()]
        if not wanted:
            continue
        archive = raw / vd.ARCHIVES[generator][0]
        inventory = vd._inventory(archive)
        with tempfile.TemporaryDirectory(prefix="stage-", dir=work) as stage:
            vd._extract(
                archive,
                [inventory[r["filename"]] for r in wanted],
                originals,
                Path(stage),
            )
        print("extracted", generator, len(wanted), flush=True)
    frames = {}
    for setting in SETTINGS:
        destination = work / "frames" / setting
        with ProcessPoolExecutor(max_workers=vd._workers()) as pool:
            futures = {
                r["video_id"]: pool.submit(
                    job, originals / r["filename"], setting, r, str(destination)
                )
                for r in chosen
            }
            for video, future in futures.items():
                try:
                    frames[setting, video] = future.result()
                except Exception as error:  # noqa: BLE001 - report and skip a bad clip
                    print("unusable", setting, video, error, flush=True)
        print("frames done", setting, flush=True)
    # detectors
    spec, base = detectors.load_spec("clip-probe-mixed")
    arrays = np.load(base / spec.head, allow_pickle=False)
    mean, std, weight, bias = (arrays[k] for k in ("mean", "std", "weight", "bias"))

    def probe(features):
        z = (features - mean) / std
        return 1 / (1 + np.exp(-(z @ weight + bias)))

    clip_fn, clip_stats = gd.backbone("clip", args.device)
    imager_fn, imager_stats = ev.imager_pro(args.device)
    results = {"design": __doc__, "n_videos": len(chosen), "settings": {}}
    for setting in SETTINGS:
        root = work / "frames" / setting
        rows = [r for r in chosen if (setting, r["video_id"]) in frames]
        paths = [f["path"] for r in rows for f in frames[setting, r["video_id"]]]
        own = np.repeat(
            np.arange(len(rows)), [len(frames[setting, r["video_id"]]) for r in rows]
        )
        scores = {
            "clip-probe": gd.video_mean(
                probe(ev.run(clip_fn, root, paths, clip_stats, args.device)),
                own,
                len(rows),
            ),
            "imager-1-pro": gd.video_mean(
                ev.run(imager_fn, root, paths, imager_stats, args.device),
                own,
                len(rows),
            ),
        }
        cutoff = {"clip-probe": spec.threshold, "imager-1-pro": 0.64}
        results["settings"][setting] = {}
        for detector, s in scores.items():
            label = np.array([int(r["label"] == "fake") for r in rows])
            gen = np.array([r["generator"] for r in rows])
            entry = {"auc": {}}
            for g in ("ms", "t2vz", "vc2", "pika"):
                split_real = "test" if g == "pika" else "val"
                use = (gen == g) | np.array(
                    [
                        r["generator"] == "vript" and r["split"] == split_real
                        for r in rows
                    ]
                )
                entry["auc"][g] = float(roc_auc_score(label[use], s[use]))
            real = label == 0
            entry["real_flagged_fake"] = float((s[real] >= cutoff[detector]).mean())
            entry["fake_caught"] = float((s[~real] >= cutoff[detector]).mean())
            results["settings"][setting][detector] = entry
            print(setting, detector, json.dumps(entry), flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "results.json").write_text(json.dumps(results, indent=2))
    print("wrote", args.output / "results.json")


if __name__ == "__main__":
    main()
