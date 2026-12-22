import copy

import pytest
import torch
from pydantic import ValidationError

from deepfake_detection.checkpoints import DetectorMetadata, envelope, read_payload
from deepfake_detection.runtime import load_inference_weights
from deepfake_detection.transforms import TransformConfig


@pytest.fixture
def metadata():
    return DetectorMetadata(
        architecture="timm:resnet18",
        num_classes=2,
        image_size=32,
        preprocessing=TransformConfig(center_crop=True),
        class_to_idx={"fake": 0, "real": 1},
    )


def test_versioned_round_trip_preserves_logits(tmp_path, metadata):
    source = torch.nn.Linear(3, 2).eval()
    target = torch.nn.Linear(3, 2).eval()
    path = tmp_path / "model.ckpt"
    torch.save(envelope(source, metadata), path)
    labels = load_inference_weights(target, path, expected={"image_size": 32})
    assert labels == metadata.class_to_idx
    sample = torch.randn(2, 3)
    torch.testing.assert_close(source(sample), target(sample), rtol=0, atol=0)


@pytest.mark.parametrize(
    "change", ["version", "format", "classes", "architecture", "size", "preprocessing"]
)
def test_invalid_metadata_rejected_before_loading(metadata, change):
    payload = envelope(torch.nn.Linear(3, 2), metadata)
    if change == "version":
        payload["format_version"] = 2
    if change == "format":
        payload["format"] = "other"
    if change == "classes":
        payload["metadata"]["class_to_idx"] = {"fake": 0, "real": 0}
    expected = (
        {"architecture": "efficientnet_b3_legacy"}
        if change == "architecture"
        else {"image_size": 224}
        if change == "size"
        else {"preprocessing": {}}
        if change == "preprocessing"
        else None
    )
    with pytest.raises((ValueError, ValidationError)):
        read_payload(copy.deepcopy(payload), expected=expected)


@pytest.mark.parametrize(
    "stored", ["efficientformerv2_s1", "timm:efficientformerv2_s1"]
)
@pytest.mark.parametrize(
    "configured", ["efficientformerv2_s1", "timm:efficientformerv2_s1"]
)
def test_architecture_aliases_are_compatible(tmp_path, metadata, stored, configured):
    source = torch.nn.Linear(3, 2)
    target = torch.nn.Linear(3, 2)
    payload = envelope(source, metadata)
    # Also accept an older versioned file whose stored identity used an alias.
    payload["metadata"]["architecture"] = stored
    path = tmp_path / "alias.ckpt"
    torch.save(payload, path)
    load_inference_weights(target, path, expected={"architecture": configured})
    _, _, resolved = read_payload(payload)
    assert resolved.architecture == "efficientformerv2_s1"
    for key, value in source.state_dict().items():
        torch.testing.assert_close(target.state_dict()[key], value, rtol=0, atol=0)


def test_all_supported_build_forms_use_canonical_identity():
    from deepfake_detection.config_schema import OrchestratorConfig

    forms = [
        {"kind": "timm", "id": "efficientformerv2_s1"},
        {"kind": "catalog", "id": "timm:efficientformerv2_s1"},
        {
            "kind": "import",
            "builder": "orchestration.model_registry:build_timm",
            "kwargs": {"model_name": "efficientformerv2_s1"},
        },
    ]
    identities = {
        OrchestratorConfig.model_validate(
            {"data": {"root": "unused"}, "models": {"one": {"model": form}}}
        )
        .models["one"]
        .architecture
        for form in forms
    }
    assert identities == {"efficientformerv2_s1"}
