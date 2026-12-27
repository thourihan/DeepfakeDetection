"""Re-encode clips through one fixed chain so codec, size and frame rate stop leaking labels.

Real and fake GenVidBench clips differ in codec, resolution and fps.
Every clip, real or fake, is center-cropped to a square, scaled to SIZE x SIZE,
resampled to FPS, and encoded with the same MPEG-4 settings.
"""

from __future__ import annotations

import tempfile
from contextlib import contextmanager
from pathlib import Path

import av

SIZE = 256
FPS = 8


@contextmanager
def prepared(source: Path, normalize_clips: bool):
    """Yield the clip to score: re-encoded through the training chain if the detector needs it."""
    if not normalize_clips:
        yield source
        return
    with tempfile.TemporaryDirectory(prefix="clip-") as work:
        target = Path(work) / "normalized.mp4"
        normalize(source, target)
        yield target


def normalize(source: Path, target: Path, max_side: int | None = None) -> int:
    """Return the number of frames written.

    `max_side` first shrinks the square crop to at most that size, so that clips of
    different native resolutions lose the same detail before the final resize.
    """
    written = 0
    with av.open(str(source)) as reader:
        stream = reader.streams.video[0]
        stream.thread_count = 1  # parallelism comes from the worker pool
        with av.open(str(target), "w") as writer:
            out = writer.add_stream("mpeg4", rate=FPS)
            out.width = out.height = SIZE
            out.pix_fmt = "yuv420p"
            out.codec_context.options = {"g": str(FPS)}
            step = 1.0 / FPS
            next_time = 0.0
            start = None
            previous = None

            def emit(image):
                nonlocal written
                new = av.VideoFrame.from_image(image).reformat(format="yuv420p")
                new.pts = written
                for packet in out.encode(new):
                    writer.mux(packet)
                written += 1

            for frame in reader.decode(stream):
                if frame.pts is None:
                    continue
                now = float(frame.pts * stream.time_base) if stream.time_base else 0.0
                if start is None:
                    start = now  # clips may start at a non-zero timestamp
                now -= start
                # Slots the source skipped (it runs below FPS) repeat the last frame.
                while previous is not None and next_time + 1e-6 < now:
                    emit(previous)
                    next_time += step
                if now + 1e-6 < next_time:
                    continue  # drop frames to reach the target rate
                side = min(frame.width, frame.height)
                left, top = (frame.width - side) // 2, (frame.height - side) // 2
                image = frame.to_image().crop((left, top, left + side, top + side))
                if max_side and side > max_side:
                    image = image.resize((max_side, max_side), resample=3)
                previous = image.resize((SIZE, SIZE), resample=3)  # bicubic
                emit(previous)
                next_time += step
            for packet in out.encode():
                writer.mux(packet)
    return written
