"""External detector specs: pinned, verified, and tensor-only."""

import hashlib
import pickle
from dataclasses import replace

import pytest
import torch

from deepfake_detection import external


def spec_for(path, data):
    return replace(
        external.IMAGER_1_PRO,
        size=len(data),
        sha256=hashlib.sha256(data).hexdigest(),
    )


def test_verify_accepts_matching_file_and_rejects_changes(tmp_path):
    path = tmp_path / "w.bin"
    path.write_bytes(b"weights")
    spec = spec_for(path, b"weights")
    assert external.verify_file(spec, path) == path
    path.write_bytes(b"weighTs")  # same size, different content
    with pytest.raises(ValueError, match="SHA-256"):
        external.verify_file(spec, path)
    path.write_bytes(b"short")
    with pytest.raises(ValueError, match="size"):
        external.verify_file(spec, path)


def test_load_state_dict_reads_tensors_and_refuses_pickled_objects(tmp_path):
    good = tmp_path / "good.bin"
    torch.save({"state_dict": {"a": torch.zeros(2)}, "threshold": 0.64}, good)
    assert set(external.load_state_dict(good)) == {"a"}
    bad = tmp_path / "bad.bin"
    torch.save({"state_dict": {"a": object()}}, bad)
    with pytest.raises(pickle.UnpicklingError):
        external.load_state_dict(bad)


def test_pinned_spec_is_complete():
    spec = external.IMAGER_1_PRO
    assert len(spec.revision) == 40 and len(spec.sha256) == 64
    assert spec.labels == {0: "real", 1: "fake"}
    assert external.EXTERNAL_DETECTORS[spec.name] is spec


def test_mismatched_head_fails_loudly():
    with pytest.raises(RuntimeError):
        external.build_imager_pro({"classifier.2.weight": torch.zeros(1, 1024)})
