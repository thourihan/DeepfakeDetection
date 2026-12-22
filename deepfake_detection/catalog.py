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
        if name == "efficientformerv2_s1":
            return CATALOG[name]
        # Unregistered timm backbones support classification; CAM needs an explicit capability.
        cam, head = ("layer4", "fc") if name.startswith("resnet") else (None, None)
        return Architecture(identity, "timm", name, cam_target=cam, head=head)
    raise ValueError(
        f"Unknown architecture {identity!r}; use a catalog ID or timm:<model_id>"
    )


def identity_for_model(config) -> str:
    kind = config.kind or "timm"
    if kind == "catalog":
        return architecture(config.id or "").id
    if kind == "timm":
        if not config.id:
            raise ValueError("timm models require an 'id' field")
        return (
            "efficientformerv2_s1"
            if config.id == "efficientformerv2_s1"
            else f"timm:{config.id}"
        )
    if kind != "import":
        raise ValueError(f"Unknown model kind: {kind}")
    builders = {
        "orchestration.model_registry:build_released_efficientnet": "efficientnet_b3_legacy",
        "orchestration.model_registry:build_fastervit": "faster_vit_2_224",
    }
    if config.builder in builders:
        identity = builders[config.builder]
        if (
            identity == "faster_vit_2_224"
            and (config.kwargs or {}).get("model_name", identity) != identity
        ):
            raise ValueError("Only catalogued FasterViT architectures are supported")
        return identity
    if config.builder == "orchestration.model_registry:build_timm":
        return architecture(f"timm:{(config.kwargs or {}).get('model_name', '')}").id
    raise ValueError(
        "Arbitrary import builders are retired; register an architecture in deepfake_detection.catalog"
    )


def build(config, num_classes: int, image_size: int | None = None):
    spec = architecture(identity_for_model(config))
    kwargs = dict(config.kwargs or {})
    kwargs.pop("model_name", None)
    pretrained = bool(kwargs.pop("pretrained", config.pretrained))
    if spec.backend == "timm":
        import timm

        if spec.model_name.startswith("efficientformerv2"):
            kwargs["img_size"] = (
                image_size or config.img_size or kwargs.get("img_size", spec.input_size)
            )
        return timm.create_model(
            spec.model_name, pretrained=pretrained, num_classes=num_classes, **kwargs
        )
    if spec.backend == "efficientnet_pytorch":
        from efficientnet_pytorch import EfficientNet

        return EfficientNet.from_name(
            spec.model_name, num_classes=num_classes, **kwargs
        )
    from fastervit import create_model
    from torch import nn

    model = create_model(spec.model_name, pretrained=pretrained, **kwargs)
    model.head = nn.Linear(model.head.in_features, num_classes)
    return model
