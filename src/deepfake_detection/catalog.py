"""Architecture capabilities and pinned release artifacts. Importing this is CPU-library free."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

RELEASE_URL = "https://github.com/thourihan/DeepfakeDetection/releases/download/v0.3.0/"


@dataclass(frozen=True)
class ReleaseArtifact:
    filename: str
    size: int
    sha256: str

    @property
    def url(self) -> str:
        return RELEASE_URL + self.filename


# Sizes and SHA-256 digests published by GitHub's v0.3.0 release asset API.
ARTIFACTS = {
    "efficientformerv2_s1": ReleaseArtifact(
        "efficientformerv2_s1_v0.3.0.pth",
        23494523,
        "cc779dad1b4e797e40c0dd4f5fb2be91dd7e9cd69da0bf15fa961413fbb1db89",
    ),
    "efficientnet_b3": ReleaseArtifact(
        "efficientnet_b3_v0.3.0.pth",
        43344895,
        "80b52c4cc473c1024ba524ecc9adb564512e9fb29ae50d1057e58f49fbdc7309",
    ),
    "faster_vit_2_224": ReleaseArtifact(
        "faster_vit_2_224_v0.3.0.pth",
        304261791,
        "331333cc2208efb9cb3ecfd8db2263ab6c0b0ac8c75555acb1a259f1135c9d71",
    ),
}


@dataclass(frozen=True)
class Architecture:
    id: str
    backend: Literal["timm", "efficientnet_pytorch", "fastervit"]
    model_name: str
    input_size: int = 224
    cam_target: str | None = None
    head: str | None = None
    release: ReleaseArtifact | None = None
    mean: tuple[float, ...] = (0.485, 0.456, 0.406)
    std: tuple[float, ...] = (0.229, 0.224, 0.225)


CATALOG = {
    "mobilenetv4_conv_small": Architecture(
        "mobilenetv4_conv_small",
        "timm",
        "mobilenetv4_conv_small.e2400_r224_in1k",
        cam_target="blocks",
        head="classifier",
    ),
    "efficientformerv2_s1": Architecture(
        "efficientformerv2_s1",
        "timm",
        "efficientformerv2_s1",
        cam_target="stages.3.blocks.5.mlp.fc2.conv",
        head="head",
        release=ARTIFACTS["efficientformerv2_s1"],
    ),
    "efficientnet_b3_legacy": Architecture(
        "efficientnet_b3_legacy",
        "efficientnet_pytorch",
        "efficientnet-b3",
        cam_target="_conv_head",
        head="_fc",
        release=ARTIFACTS["efficientnet_b3"],
    ),
    "faster_vit_2_224": Architecture(
        "faster_vit_2_224",
        "fastervit",
        "faster_vit_2_224",
        cam_target="levels.2.global_tokenizer.pos_embed",
        head="head",
        release=ARTIFACTS["faster_vit_2_224"],
    ),
}


def architecture(identity: str) -> Architecture:
    if identity in CATALOG:
        return CATALOG[identity]
    if identity.startswith("timm:") and identity[5:]:
        name = identity[5:]
        if name in {"efficientformerv2_s1", "mobilenetv4_conv_small"}:
            return CATALOG[name]
        if name == "mobilenetv4_conv_small.e2400_r224_in1k":
            return CATALOG["mobilenetv4_conv_small"]
        # Unregistered timm backbones support classification; CAM needs an explicit capability.
        cam, head = ("layer4", "fc") if name.startswith("resnet") else (None, None)
        return Architecture(identity, "timm", name, cam_target=cam, head=head)
    raise ValueError(
        f"Unknown architecture {identity!r}; use a catalog ID or timm:<model_id>"
    )


def build_model(
    settings, *, pretrained: bool | None = None, image_size: int | None = None
):
    """Construct one catalogued topology; callers can suppress ImageNet initialization."""
    spec = architecture(settings.architecture)
    kwargs = dict(settings.kwargs)
    pretrained = settings.pretrained if pretrained is None else pretrained
    if spec.backend == "timm":
        import timm

        if spec.model_name.startswith("efficientformerv2"):
            kwargs["img_size"] = image_size or settings.image_size
        model = timm.create_model(
            spec.model_name,
            pretrained=pretrained,
            num_classes=settings.num_classes,
            **kwargs,
        )
    elif spec.backend == "efficientnet_pytorch":
        try:
            from efficientnet_pytorch import EfficientNet
        except ImportError as exc:
            raise ImportError(
                "Install deepfake-detection[models] for released EfficientNet/FasterViT models"
            ) from exc

        model = EfficientNet.from_name(
            spec.model_name, num_classes=settings.num_classes, **kwargs
        )
    else:
        try:
            from fastervit import create_model
        except ImportError as exc:
            raise ImportError(
                "Install deepfake-detection[models] for released EfficientNet/FasterViT models"
            ) from exc
        from torch import nn

        model = create_model(spec.model_name, pretrained=pretrained, **kwargs)
        model.head = nn.Linear(model.head.in_features, settings.num_classes)
    model._deepfake_architecture = spec.id
    return model
