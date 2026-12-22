"""Shared image decoding for the service and ImageFolder datasets."""

from pathlib import Path

from PIL import Image, ImageOps


def open_rgb(image: Image.Image | str | Path) -> Image.Image:
    if isinstance(image, (str, Path)):
        with Image.open(image) as opened:
            return ImageOps.exif_transpose(opened).convert("RGB")
    if isinstance(image, Image.Image):
        return ImageOps.exif_transpose(image).convert("RGB")
    raise TypeError("image must be a PIL image or a filesystem path")
