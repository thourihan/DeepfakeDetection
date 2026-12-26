"""CLI wrapper: re-encode every clip in a folder through the fixed chain.

python scripts/normalize_clips.py IN_DIR OUT_DIR [--limit N]
"""

from __future__ import annotations

import argparse
from pathlib import Path

from deepfake_detection.clips import normalize


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    clips = sorted(args.source.rglob("*.mp4"))[: args.limit]
    for clip in clips:
        destination = args.target / clip.relative_to(args.source)
        destination.parent.mkdir(parents=True, exist_ok=True)
        try:
            frames = normalize(clip, destination)
        except Exception as error:  # a corrupt clip must not stop the batch
            print(f"skip {clip.name}: {type(error).__name__}: {error}")
            continue
        print(f"{clip.name}: {frames} frames")


if __name__ == "__main__":
    main()
