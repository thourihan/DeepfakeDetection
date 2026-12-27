"""Shared factories and explicit opt-in test tiers."""

import os
from pathlib import Path

import pytest


def pytest_addoption(parser):
    for tier in ("artifact", "gpu", "accuracy", "network"):
        parser.addoption(
            f"--run-{tier}", action="store_true", help=f"Enable {tier} tests explicitly"
        )


def pytest_collection_modifyitems(config, items):
    for item in items:
        if not any(item.get_closest_marker(t) for t in ("unit", "integration")):
            item.add_marker(pytest.mark.unit)
        for tier in ("artifact", "gpu", "accuracy", "network"):
            if item.get_closest_marker(tier) and not config.getoption(f"--run-{tier}"):
                item.add_marker(
                    pytest.mark.skip(reason=f"Enable explicitly with --run-{tier}")
                )


@pytest.fixture
def make_dataset():
    from .support import make_dataset

    return make_dataset


@pytest.fixture
def write_config():
    from .support import write_config

    return write_config


@pytest.fixture
def release_config(tmp_path):
    import yaml

    from .support import ROOT

    data = yaml.safe_load((ROOT / "config/inference.yaml").read_text())
    data["device"] = "cpu"
    weights = Path(os.environ.get("DEEPFAKE_WEIGHTS_DIR", str(ROOT / "weights")))
    for model in data["models"].values():
        model["inference"]["weights"] = str(
            weights / Path(model["inference"]["weights"]).name
        )
    path = tmp_path / "release.yaml"
    path.write_text(yaml.safe_dump(data))
    return path


@pytest.fixture
def write_clip():
    """Write a tiny synthetic clip."""
    from fractions import Fraction

    import av
    import numpy as np

    def write_clip(path, seconds=2, rate=24, start=0):
        path.parent.mkdir(parents=True, exist_ok=True)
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

    return write_clip
