"""Explicit CUDA parity check; ordinary tests never choose CUDA implicitly."""

import pytest

torch = pytest.importorskip("torch")
pytestmark = [pytest.mark.gpu, pytest.mark.integration]


def test_cuda_scores_match_cpu():
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    import copy

    from orchestration.model_factory import ModelBuildConfig, build_model

    torch.manual_seed(0)
    cpu = build_model(ModelBuildConfig(id="resnet18", pretrained=False), 2).eval()
    gpu = copy.deepcopy(cpu).cuda()
    image = torch.randn(1, 3, 64, 64)
    with torch.inference_mode():
        torch.testing.assert_close(
            cpu(image), gpu(image.cuda()).cpu(), atol=1e-4, rtol=1e-4
        )
