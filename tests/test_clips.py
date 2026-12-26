from fractions import Fraction

import av
import numpy as np

from deepfake_detection import clips, video_dataset


def _write(path, seconds=2, rate=24, start=0):
    with av.open(str(path), "w") as out:
        stream = out.add_stream("mpeg4", rate=rate)
        stream.width = stream.height = 64
        stream.pix_fmt = "yuv420p"
        stream.codec_context.time_base = Fraction(1, rate)
        for i in range(seconds * rate):
            frame = av.VideoFrame.from_ndarray(
                np.full((64, 64, 3), i % 255, np.uint8), format="rgb24"
            )
            frame.pts = start * rate + i
            frame.time_base = Fraction(1, rate)
            for packet in stream.encode(frame):
                out.mux(packet)
        for packet in stream.encode():
            out.mux(packet)


def test_normalize_keeps_clip_length_when_timestamps_start_late(tmp_path):
    _write(tmp_path / "zero.mp4")
    _write(tmp_path / "late.mp4", start=10)
    zero = clips.normalize(tmp_path / "zero.mp4", tmp_path / "a.mp4")
    late = clips.normalize(tmp_path / "late.mp4", tmp_path / "b.mp4")
    assert abs(zero - 2 * clips.FPS) <= 1
    assert abs(late - zero) <= 1


def test_inventory_lists_rar_with_unrar_only(tmp_path, monkeypatch):
    seen = []

    class Done:
        stdout = "clips/a.mp4\nclips/readme.txt\n"

    def fake_run(command, **_):
        seen.append(command[0])
        return Done()

    monkeypatch.setattr(video_dataset.subprocess, "run", fake_run)
    monkeypatch.setattr(
        video_dataset.shutil, "which", lambda n: "/x/unrar" if n == "unrar" else None
    )
    assert video_dataset._inventory(tmp_path / "x.rar") == {"a.mp4": "clips/a.mp4"}
    assert seen == ["unrar"]


def test_normalize_repeats_frames_for_clips_below_the_target_rate(tmp_path):
    _write(tmp_path / "slow.mp4", seconds=2, rate=4)
    count = clips.normalize(tmp_path / "slow.mp4", tmp_path / "out.mp4")
    assert abs(count - 2 * clips.FPS) <= 2
