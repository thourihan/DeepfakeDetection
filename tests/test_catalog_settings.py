"""Public configuration boundaries and architecture identities."""

import subprocess
import sys

import pytest
from pydantic import ValidationError

from deepfake_detection.catalog import architecture, identity_for_model
from deepfake_detection.settings import PredictSettings
from orchestration.config_schema import OrchestratorConfig
from orchestration.model_factory import ModelBuildConfig


def test_plain_settings_import_is_lightweight():
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import deepfake_detection.settings; import sys; assert 'torch' not in sys.modules; assert 'gradio' not in sys.modules",
        ],
        check=True,
    )


def test_dataset_free_settings_and_adapter():
    settings = PredictSettings(
        models={
            "one": {
                "architecture": "efficientnet_b3_legacy",
                "weights": "weights/one.pth",
                "labels": {"0": "fake", "1": "real"},
            }
        }
    )
    adapted = settings.legacy_input()
    assert adapted.models["one"].model.kind == "catalog"
    assert adapted.data.root == ""
    with pytest.raises(ValidationError):
        PredictSettings.model_validate(
            {**settings.model_dump(), "training": {"epochs": 2}}
        )
    with pytest.raises(ValidationError):
        OrchestratorConfig.model_validate(
            {"models": {"one": {"model": {"id": "resnet18"}}}}
        )


def test_catalog_topologies_are_distinct_and_capabilities_explicit():
    legacy = identity_for_model(
        ModelBuildConfig(
            kind="import",
            builder="orchestration.model_registry:build_released_efficientnet",
        )
    )
    timm = identity_for_model(ModelBuildConfig(id="efficientnet_b3"))
    assert legacy != timm
    assert architecture(legacy).release is not None
    assert architecture(timm).release is None
    assert architecture("timm:vit_tiny_patch16_224").cam_target is None
    with pytest.raises(ValueError, match="Arbitrary import"):
        identity_for_model(ModelBuildConfig(kind="import", builder="anything:run"))


@pytest.mark.parametrize(
    "field,value",
    [("epochs", 0), ("num_workers", -1), ("accum_steps", 0), ("batch_size", 0)],
)
def test_invalid_training_controls_fail_early(field, value):
    with pytest.raises(ValidationError):
        OrchestratorConfig.model_validate(
            {
                "data": {"root": "data"},
                "models": {
                    "one": {"model": {"id": "resnet18"}, "training": {field: value}}
                },
            }
        )
