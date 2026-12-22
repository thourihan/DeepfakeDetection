from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
DEVICE = torch.device("cpu")
TIMM_SMOKE_MODELS = [
    ("repvit_m1.dist_in1k", "timm"),
    ("efficientformerv2_s1", "timm"),
    ("efficientnet_b3", "timm"),
]


class TestModelConstruction:
    @pytest.mark.parametrize("model_id,kind", TIMM_SMOKE_MODELS)
    def test_timm_model_builds_and_runs(self, model_id: str, kind: str) -> None:
        from deepfake_detection.catalog import build_model
        from deepfake_detection.settings import DetectorSettings

        cfg = DetectorSettings(architecture=f"timm:{model_id}")
        model = build_model(cfg).to(DEVICE)
        model.eval()
        dummy = torch.randn(1, 3, 224, 224, device=DEVICE)
        with torch.inference_mode():
            out = model(dummy)
        assert out.shape == (1, 2), f"{model_id}: unexpected output shape {out.shape}"

    def test_fastervit_import_builder(self) -> None:
        from deepfake_detection.catalog import build_model
        from deepfake_detection.settings import DetectorSettings

        cfg = DetectorSettings(architecture="faster_vit_2_224")
        model = build_model(cfg).to(DEVICE)
        model.eval()
        dummy = torch.randn(1, 3, 224, 224, device=DEVICE)
        with torch.inference_mode():
            out = model(dummy)
        assert out.shape == (1, 2)

    def test_unknown_kind_raises(self):
        from deepfake_detection.config_schema import OrchestratorConfig

        with pytest.raises(ValueError, match="Unknown model kind"):
            OrchestratorConfig.model_validate(
                {
                    "data": {"root": "unused"},
                    "models": {
                        "one": {"model": {"kind": "bad_kind", "id": "resnet18"}}
                    },
                }
            )


pytestmark = pytest.mark.integration


@pytest.mark.parametrize(
    "identity,package",
    [
        ("efficientnet_b3_legacy", "efficientnet_pytorch"),
        ("faster_vit_2_224", "fastervit"),
    ],
)
def test_optional_model_backend_reports_install_extra(monkeypatch, identity, package):
    import builtins

    from deepfake_detection.catalog import build_model
    from deepfake_detection.settings import DetectorSettings

    original = builtins.__import__

    def without_backend(name, *args, **kwargs):
        if name == package:
            raise ModuleNotFoundError(name)
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", without_backend)
    with pytest.raises(ImportError, match=r"deepfake-detection\[models\]"):
        build_model(DetectorSettings(architecture=identity))
