"""Frame sampling, aggregation rules, and the video verdict."""

import numpy as np
import pytest

from deepfake_detection import video


@pytest.fixture
def clip(tmp_path):
    import cv2

    path = tmp_path / "clip.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (64, 48))
    for i in range(30):
        writer.write(np.full((48, 64, 3), i * 8, dtype=np.uint8))
    writer.release()
    return path


def test_sample_frames_spans_the_clip_in_order(clip):
    frames = video.sample_frames(clip, count=4, size=32)
    assert len(frames) == 4
    assert [f.index for f in frames] == sorted(f.index for f in frames)
    assert frames[0].index >= 2 and frames[-1].index <= 27  # 10%..90% span
    assert frames[0].image.size == (32, 32)
    assert frames[0].timestamp == pytest.approx(frames[0].index / 10)


def test_sample_frames_rejects_bad_input(tmp_path, clip):
    with pytest.raises(ValueError, match="Cannot read"):
        video.sample_frames(tmp_path / "missing.mp4")
    with pytest.raises(ValueError):
        video.sample_frames(clip, count=0)


def test_aggregation_rules():
    scores = [0.1, 0.2, 0.9, 0.95]
    assert video.aggregate(scores, "mean") == pytest.approx(0.5375)
    assert video.aggregate(scores, "median") == pytest.approx(0.55)
    assert video.aggregate(scores, "top_quarter") == pytest.approx(0.95)
    assert video.aggregate(scores, "trimmed_mean") == pytest.approx(
        0.5375
    )  # nothing to trim
    ten = [0.0, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 1.0]
    assert video.aggregate(ten, "trimmed_mean") == pytest.approx(0.5)
    assert 0.1 < video.aggregate(scores, "logit_mean") < 0.95
    with pytest.raises(ValueError):
        video.aggregate(scores, "nope")
    with pytest.raises(ValueError):
        video.aggregate([1.2])
    with pytest.raises(ValueError):
        video.aggregate([])


def test_verdict_uses_threshold_and_reports_label_confidence(clip):
    fake = video.predict_video(clip, lambda frames: [0.8] * len(frames), count=4)
    assert (fake.label, fake.confidence) == ("fake", pytest.approx(0.8))
    real = video.predict_video(clip, lambda frames: [0.2] * len(frames), count=4)
    assert (real.label, real.confidence) == ("real", pytest.approx(0.8))
    strict = video.predict_video(
        clip, lambda frames: [0.6] * len(frames), count=4, threshold=0.64
    )
    assert strict.label == "real" and strict.p_fake == pytest.approx(0.6)
    assert len(strict.frame_scores) == len(strict.timestamps) == 4


def test_scorer_must_return_one_score_per_frame(clip):
    with pytest.raises(ValueError, match="one score per frame"):
        video.predict_video(clip, lambda frames: [0.5], count=4)
