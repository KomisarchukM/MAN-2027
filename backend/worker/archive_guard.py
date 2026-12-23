from __future__ import annotations

import shutil
import warnings
import zipfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import BinaryIO

from PIL import Image, PngImagePlugin

MAX_IMAGES_PER_ZIP = 10
MAX_SINGLE_IMAGE_BYTES = 15 * 1024 * 1024
MAX_ZIP_UNPACKED_BYTES = 50 * 1024 * 1024
MAX_ZIP_BYTES = 25 * 1024 * 1024
MAX_IMAGE_PIXELS = 30_000_000
MAX_PNG_TEXT_CHUNK = 1024 * 1024
MAX_PNG_TEXT_MEMORY = 8 * 1024 * 1024

ALLOWED_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg"}
ALLOWED_INPUT_EXTENSIONS = ALLOWED_IMAGE_EXTENSIONS | {".zip"}

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
JPEG_MAGIC = b"\xff\xd8\xff"
ZIP_MAGIC = b"PK\x03\x04"


class ArchiveGuardError(ValueError):
    """Base class for rejected inputs."""


class UnsupportedInputError(ArchiveGuardError):
    """The file extension or format is not allowed."""


class UnsafeArchiveError(ArchiveGuardError):
    """The archive contains an unsafe member or exceeds a limit."""


@dataclass(frozen=True)
class ExtractedImage:
    path: Path
    original_name: str
    index: int


def configure_pillow() -> None:
    Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS
    PngImagePlugin.MAX_TEXT_CHUNK = MAX_PNG_TEXT_CHUNK
    PngImagePlugin.MAX_TEXT_MEMORY = MAX_PNG_TEXT_MEMORY


def detect_magic(header: bytes) -> str | None:
    if header.startswith(PNG_MAGIC):
        return "png"
    if header.startswith(JPEG_MAGIC):
        return "jpeg"
    if header.startswith(ZIP_MAGIC):
        return "zip"
    return None


def _extension_format(path: Path) -> str | None:
    suffix = path.suffix.lower()
    if suffix == ".png":
        return "png"
    if suffix in {".jpg", ".jpeg"}:
        return "jpeg"
    if suffix == ".zip":
        return "zip"
    return None


def validate_magic_bytes(path: Path, *, expected_format: str | None = None) -> str:
    """Verify the actual signature and, when supplied, its expected extension."""
    path = Path(path)
    if not path.is_file():
        raise UnsupportedInputError(f"Input is not a regular file: {path.name}")
    if path.stat().st_size == 0:
        raise UnsupportedInputError("The input file is empty.")

    with path.open("rb") as handle:
        actual = detect_magic(handle.read(8))
    if actual is None:
        raise UnsupportedInputError("Unrecognized or disallowed file signature.")

    expected = expected_format or _extension_format(path)
    if expected is not None and actual != expected:
        raise UnsupportedInputError(
            f"File signature is {actual}, but the extension indicates {expected}."
        )
    return actual


def validate_input(path: Path) -> str:
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix not in ALLOWED_INPUT_EXTENSIONS:
        if suffix in {".heic", ".heif"}:
            raise UnsupportedInputError("HEIC/HEIF is not supported; convert to JPG or PNG.")
        if suffix == ".rar":
            raise UnsupportedInputError("RAR is not supported; repack the files as ZIP.")
        raise UnsupportedInputError(f"Unsupported input extension: {suffix or '(none)'}")

    actual = validate_magic_bytes(path)
    if actual == "zip" and path.stat().st_size > MAX_ZIP_BYTES:
        raise UnsafeArchiveError("The compressed ZIP exceeds the upload limit.")
    if actual in {"png", "jpeg"} and path.stat().st_size > MAX_SINGLE_IMAGE_BYTES:
        raise UnsafeArchiveError("The image exceeds the 15 MB limit.")
    return actual


def _validate_member_name(name: str) -> PurePosixPath:
    if not name or "\x00" in name:
        raise UnsafeArchiveError("ZIP contains an empty or NUL-containing member name.")
    if "\\" in name:
        raise UnsafeArchiveError(f"ZIP member uses unsafe path separators: {name!r}")

    windows_path = PureWindowsPath(name)
    if windows_path.drive or windows_path.is_absolute():
        raise UnsafeArchiveError(f"ZIP member uses an absolute or drive path: {name!r}")

    member = PurePosixPath(name)
    if member.is_absolute() or any(part == ".." for part in member.parts):
        raise UnsafeArchiveError(f"ZIP member attempts path traversal: {name!r}")
    if any(part.lower() == "__macosx" for part in member.parts):
        raise UnsafeArchiveError("ZIP contains macOS metadata entries.")
    return member


def _is_symlink(info: zipfile.ZipInfo) -> bool:
    mode = (info.external_attr >> 16) & 0o170000
    return mode == 0o120000


def _safe_output_name(index: int, member_name: str) -> str:
    original = PurePosixPath(member_name).name
    safe = "".join(
        char if char.isalnum() or char in {".", "_", "-"} else "_"
        for char in original
    ).lstrip(".")
    if not safe:
        safe = "image"
    if len(safe) > 120:
        suffix = Path(safe).suffix[:10]
        safe = f"{safe[:120 - len(suffix)]}{suffix}"
    return f"{index:02d}_{safe}"


def _copy_counted(
    source: BinaryIO,
    destination: BinaryIO,
    *,
    member_name: str,
    total_so_far: int,
) -> int:
    written = 0
    while True:
        chunk = source.read(1024 * 1024)
        if not chunk:
            break
        written += len(chunk)
        if written > MAX_SINGLE_IMAGE_BYTES:
            raise UnsafeArchiveError(f"ZIP member exceeds 15 MB: {member_name!r}")
        if total_so_far + written > MAX_ZIP_UNPACKED_BYTES:
            raise UnsafeArchiveError("ZIP exceeds the 50 MB unpacked limit.")
        destination.write(chunk)
    return written


def extract_zip(archive_path: Path, destination: Path) -> list[ExtractedImage]:
    """Extract allowed images while enforcing paths and real byte limits."""
    archive_path = Path(archive_path)
    destination = Path(destination)
    if validate_input(archive_path) != "zip":
        raise UnsupportedInputError("The supplied file is not a ZIP archive.")

    destination.mkdir(parents=True, exist_ok=True)
    extracted: list[ExtractedImage] = []
    created_paths: list[Path] = []
    total_unpacked = 0

    try:
        with zipfile.ZipFile(archive_path) as archive:
            if archive.comment:
                # Comments are harmless, but bounded to avoid unnecessary parsing.
                if len(archive.comment) > 64 * 1024:
                    raise UnsafeArchiveError("ZIP comment is unreasonably large.")

            for info in archive.infolist():
                member = _validate_member_name(info.filename)
                if info.is_dir():
                    continue
                if _is_symlink(info):
                    raise UnsafeArchiveError(f"ZIP symlinks are not allowed: {info.filename!r}")
                if info.flag_bits & 0x1:
                    raise UnsafeArchiveError(f"Encrypted ZIP members are not allowed: {info.filename!r}")
                if len(extracted) >= MAX_IMAGES_PER_ZIP:
                    raise UnsafeArchiveError("ZIP exceeds the 10-image limit.")

                suffix = member.suffix.lower()
                if suffix not in ALLOWED_IMAGE_EXTENSIONS:
                    if suffix in {".zip", ".rar", ".7z", ".tar", ".gz"}:
                        raise UnsafeArchiveError("Nested archives are not allowed.")
                    raise UnsafeArchiveError(
                        f"ZIP member is not an allowed image: {info.filename!r}"
                    )
                if member.name in {"", ".", ".."}:
                    raise UnsafeArchiveError(f"Invalid ZIP member name: {info.filename!r}")

                index = len(extracted)
                output_path = destination / _safe_output_name(index, info.filename)
                created_paths.append(output_path)
                with archive.open(info, "r") as source, output_path.open("xb") as target:
                    written = _copy_counted(
                        source,
                        target,
                        member_name=info.filename,
                        total_so_far=total_unpacked,
                    )
                total_unpacked += written
                expected = "png" if suffix == ".png" else "jpeg"
                try:
                    validate_magic_bytes(output_path, expected_format=expected)
                except ArchiveGuardError:
                    output_path.unlink(missing_ok=True)
                    raise
                extracted.append(
                    ExtractedImage(
                        path=output_path,
                        original_name=PurePosixPath(info.filename).name,
                        index=index,
                    )
                )
    except Exception:
        for output_path in created_paths:
            output_path.unlink(missing_ok=True)
        raise

    if not extracted:
        raise UnsafeArchiveError("ZIP contains no supported images.")
    return extracted


def collect_inputs(input_path: Path, work_dir: Path) -> list[ExtractedImage]:
    input_path = Path(input_path)
    actual = validate_input(input_path)
    if actual == "zip":
        return extract_zip(input_path, Path(work_dir))
    return [ExtractedImage(path=input_path, original_name=input_path.name, index=0)]


def open_image_safely(path: Path) -> Image.Image:
    """Open and fully decode an allowed image under Pillow bomb guards."""
    configure_pillow()
    path = Path(path)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            image = Image.open(path)
            try:
                if image.format not in {"PNG", "JPEG"}:
                    raise UnsupportedInputError(
                        f"Decoded format is not allowed: {image.format or 'unknown'}"
                    )
                if image.width <= 0 or image.height <= 0:
                    raise UnsupportedInputError("Image has invalid dimensions.")
                if image.width * image.height > MAX_IMAGE_PIXELS:
                    raise UnsafeArchiveError("Image exceeds the 30 megapixel limit.")
                image.load()
                return image
            except Exception:
                image.close()
                raise
    except ArchiveGuardError:
        raise
    except Image.DecompressionBombWarning as exc:
        raise UnsafeArchiveError("Pillow rejected the image as a decompression bomb.") from exc
    except Image.DecompressionBombError as exc:
        raise UnsafeArchiveError("Pillow rejected the image as a decompression bomb.") from exc
    except (OSError, SyntaxError, ValueError) as exc:
        raise UnsupportedInputError(f"Image decoding failed: {exc}") from exc


def remove_tree(path: Path) -> None:
    shutil.rmtree(path, ignore_errors=True)