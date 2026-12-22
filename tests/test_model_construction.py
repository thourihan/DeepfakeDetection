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
        from orchestration.model_factory import ModelBuildConfig, build_model

        cfg = ModelBuildConfig(kind=kind, id=model_id, pretrained=False)
        model = build_model(cfg, num_classes=2).to(DEVICE)
        model.eval()
        dummy = torch.randn(1, 3, 224, 224, device=DEVICE)
        with torch.inference_mode():
            out = model(dummy)
        assert out.shape == (1, 2), f"{model_id}: unexpected output shape {out.shape}"

    def test_fastervit_import_builder(self) -> None:
        from orchestration.model_factory import ModelBuildConfig, build_model

        cfg = ModelBuildConfig(
            kind="import",
            builder="orchestration.model_registry:build_fastervit",
            kwargs={"model_name": "faster_vit_2_224", "pretrained": False},
        )
        model = build_model(cfg, num_classes=2).to(DEVICE)
        model.eval()
        dummy = torch.randn(1, 3, 224, 224, device=DEVICE)
        with torch.inference_mode():
            out = model(dummy)
        assert out.shape == (1, 2)

    def test_unknown_kind_raises(self) -> None:
        from orchestration.model_factory import ModelBuildConfig, build_model

        cfg = ModelBuildConfig(kind="timm", id="resnet18", pretrained=False)  # type: ignore[arg-type]
        # Manually corrupt the kind to test the error branch
        import dataclasses

        bad_cfg = dataclasses.replace(cfg, kind="bad_kind")  # type: ignore[call-arg]
        with pytest.raises(ValueError, match="Unknown model kind"):
            build_model(bad_cfg, num_classes=2)


pytestmark = pytest.mark.integration
