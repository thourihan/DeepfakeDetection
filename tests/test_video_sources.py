"""Preparing arbitrary clip folders, and the cross-source false-alarm numbers."""

import json

import numpy as np
import pytest

from deepfake_detection import benchmark, clips, video_sources


def test_prepare_clips_appends_sources_and_keeps_scenes_together(tmp_path, write_clip):
    for name in ("a-Scene-001", "a-Scene-002", "b-Scene-001"):
        write_clip(tmp_path / "real" / f"{name}.mp4", seconds=1)
    (tmp_path / "real" / "broken.mp4").write_bytes(b"not a video")
    out = tmp_path / "frames"
    first = video_sources.prepare_clips(
        tmp_path / "real", out, source="cams", label="real", workers=1
    )
    assert first == {"added": 3, "failed": 1, "total": 3}
    write_clip(tmp_path / "gen" / "x.mp4", seconds=1)
    second = video_sources.prepare_clips(
        tmp_path / "gen", out, source="cams", label="fake",
        generator="g", split="test", workers=1,
    )  # fmt: skip
    assert second["total"] == 4
    rows = json.loads((out / "manifest.json").read_text())["videos"]
    scenes = {r["split"] for r in rows if r["group"] == "cams:a"}
    assert len(scenes) == 1
    assert all(len(r["frames"]) == 4 for r in rows)
    assert all((out / f["path"]).is_file() for r in rows for f in r["frames"])
    with pytest.raises(ValueError, match="different settings"):
        video_sources.prepare_clips(
            tmp_path / "gen", out, source="c", label="real", max_side=32
        )
    with pytest.raises(ValueError, match="generator"):
        video_sources.prepare_clips(tmp_path / "gen", out, source="c", label="fake")


def test_max_side_removes_detail_before_the_final_resize(tmp_path):
    import av

    with av.open(str(tmp_path / "noise.mp4"), "w") as out:
        stream = out.add_stream("mpeg4", rate=8)
        stream.width = stream.height = 256
        stream.pix_fmt = "yuv420p"
        stream.bit_rate = 8_000_000
        rng = np.random.default_rng(0)
        for _ in range(8):
            noise = rng.integers(0, 255, (256, 256, 3), np.uint8)
            for packet in stream.encode(av.VideoFrame.from_ndarray(noise, "rgb24")):
                out.mux(packet)
        for packet in stream.encode():
            out.mux(packet)

    def detail(max_side):
        target = tmp_path / f"{max_side}.mp4"
        clips.normalize(tmp_path / "noise.mp4", target, max_side=max_side)
        with av.open(str(target)) as reader:
            image = next(reader.decode(video=0)).to_ndarray(format="gray")
        return float(np.abs(np.diff(image.astype(int), axis=1)).mean())

    assert detail(32) < detail(None) / 2


def test_cutoff_flags_at_most_the_target_share_even_with_ties():
    scores = np.r_[np.linspace(0, 0.5, 90), np.full(10, 0.9)]
    cutoff = benchmark.cutoff_for_false_alarms(scores, 0.05)
    assert (scores >= cutoff).mean() <= 0.05


def test_cross_source_shows_a_cutoff_that_does_not_transfer():
    low, high = np.linspace(0.0, 0.2, 100), np.linspace(0.5, 0.7, 100)
    fakes = np.full(50, 0.6)
    scores = np.r_[low, high, fakes]
    labels = np.r_[np.zeros(200), np.ones(50)]
    sources = ["a"] * 100 + ["b"] * 100 + ["x"] * 50
    generators = ["a"] * 100 + ["b"] * 100 + ["g"] * 50
    result = benchmark.cross_source(labels, scores, sources, generators, cutoff=0.3)
    shipped = result["at_detector_cutoff"]
    assert shipped["false_alarms"] == {"a": 0.0, "b": 1.0}
    assert shipped["fakes_caught"] == {"g": 1.0}
    assert result["calibrated_on"]["a"]["false_alarms"]["b"] == 1.0
    assert result["calibrated_on"]["b"]["fakes_caught"] == 0.0
    assert result["false_alarms_worst"] == 1.0
    assert result["real_vs_real_auc"]["a vs b"] == 1.0
    assert result["auc"]["a"]["g"] == 1.0
    report = {"detector": "d", "cross_source": result}
    assert "| a | 100.0% | (set here) | 100.0% |" in benchmark.format_cross_source(
        [report]
    )
    with pytest.raises(ValueError, match="two real"):
        benchmark.cross_source(
            labels[100:], scores[100:], sources[100:], generators[100:]
        )


def test_real_source_probe_tells_apart_only_what_differs():
    rng = np.random.default_rng(0)
    features = rng.normal(size=(300, 4))
    features[200:, 0] += 6  # collection c looks different, a and b do not
    sources = ["a"] * 100 + ["b"] * 100 + ["c"] * 100
    groups = [str(i) for i in range(300)]
    result = benchmark.real_source_probe(features, sources, groups)
    assert result["a vs c"] > 0.99
    assert 0.3 < result["a vs b"] < 0.7
