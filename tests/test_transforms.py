from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
import PIL.Image  # noqa: E402

DEVICE = torch.device("cpu")


class TestTransforms:
    def test_eval_pipeline_produces_tensor(self) -> None:
        from deepfake_detection.transforms import TransformConfig, build_transforms

        cfg = TransformConfig(center_crop=True)
        tf = build_transforms(224, cfg, train=False)
        img = PIL.Image.new("RGB", (256, 256))
        out = tf(img)
        assert isinstance(out, torch.Tensor)
        assert out.shape == (3, 224, 224)

    def test_train_pipeline_has_augmentation(self) -> None:
        from torchvision import transforms as T

        from deepfake_detection.transforms import TransformConfig, build_transforms

        cfg = TransformConfig(random_resized_crop=True, random_flip=True)
        tf = build_transforms(224, cfg, train=True)
        op_types = [type(op) for op in tf.transforms]
        assert T.RandomResizedCrop in op_types
        assert T.RandomHorizontalFlip in op_types

    def test_normalize_present_by_default(self) -> None:
        from torchvision import transforms as T

        from deepfake_detection.transforms import TransformConfig, build_transforms

        tf = build_transforms(224, TransformConfig(), train=False)
        assert any(isinstance(op, T.Normalize) for op in tf.transforms)

    def test_normalize_absent_when_disabled(self) -> None:
        from torchvision import transforms as T

        from deepfake_detection.transforms import TransformConfig, build_transforms

        tf = build_transforms(224, TransformConfig(normalize=False), train=False)
        assert not any(isinstance(op, T.Normalize) for op in tf.transforms)
