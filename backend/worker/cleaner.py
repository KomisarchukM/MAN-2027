from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from archive_guard import open_image_safely

_FORBIDDEN_INFO_MARKERS = (
    "exif",
    "xmp",
    "icc_profile",
    "iptc",
    "photoshop",
    "XML:com.adobe.xmp",
)


@dataclass(frozen=True)
class CleanResult:
    path: Path
    format: str
    dimensions: tuple[int, int]
    mode: str


def _array_ready_image(image: Image.Image) -> Image.Image:
    """Choose a mode that can be rebuilt without carrying ancillary metadata."""
    if image.mode in {"P", "PA"}:
        return image.convert("RGBA")
    if image.mode == "1":
        return image.convert("L")
    if image.mode == "LA":
        return image.convert("RGBA")
    if image.mode.startswith("I;16") and image.mode != "I;16":
        return image.convert("I;16")
    return image


def _rebuild_from_pixels(image: Image.Image) -> Image.Image:
    prepared = _array_ready_image(image)
    pixels = np.array(prepared, copy=True)
    return Image.fromarray(pixels, mode=prepared.mode)


def _save_clean(image: Image.Image, destination: Path, image_format: str) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if image_format == "JPEG":
        if image.mode not in {"RGB", "L", "CMYK"}:
            if image.mode in {"RGBA", "LA"} or "transparency" in image.info:
                rgba = image.convert("RGBA")
                background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
                image = Image.alpha_composite(background, rgba).convert("RGB")
            else:
                image = image.convert("RGB")
        image.save(
            destination,
            format="JPEG",
            quality=95,
            subsampling=0,
            optimize=False,
        )
        return

    if image.mode == "CMYK":
        image = image.convert("RGB")
    image.save(destination, format="PNG", optimize=False)


def _metadata_keys(image: Image.Image) -> list[str]:
    found: list[str] = []
    for key in image.info:
        lowered = str(key).lower()
        if any(marker.lower() in lowered for marker in _FORBIDDEN_INFO_MARKERS):
            found.append(str(key))
    if getattr(image, "text", None):
        found.extend(str(key) for key in image.text)
    return sorted(set(found))


def verify_metadata_free(path: Path) -> None:
    """Reopen a cleaned file and reject surviving metadata containers or text."""
    with open_image_safely(path) as image:
        exif = image.getexif()
        if exif:
            raise ValueError("Cleaned image still contains EXIF data.")
        leftovers = _metadata_keys(image)
        if leftovers:
            raise ValueError(
                "Cleaned image still contains metadata: " + ", ".join(leftovers)
            )


def clean_image(input_path: Path, output_path: Path) -> CleanResult:
    """Rotate according to EXIF and rebuild the image from raw pixel values."""
    input_path = Path(input_path)
    output_path = Path(output_path)
    if input_path.resolve() == output_path.resolve():
        raise ValueError("The cleaned output must not overwrite the input image.")

    with open_image_safely(input_path) as opened:
        source_format = opened.format
        if source_format not in {"PNG", "JPEG"}:
            raise ValueError(f"Unsupported cleaning format: {source_format}")
        upright = ImageOps.exif_transpose(opened)
        rebuilt = _rebuild_from_pixels(upright)
        try:
            _save_clean(rebuilt, output_path, source_format)
        finally:
            rebuilt.close()
            if upright is not opened:
                upright.close()

    verify_metadata_free(output_path)
    with open_image_safely(output_path) as cleaned:
        return CleanResult(
            path=output_path,
            format=cleaned.format or source_format,
            dimensions=(cleaned.width, cleaned.height),
            mode=cleaned.mode,
        )