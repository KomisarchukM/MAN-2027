from __future__ import annotations

import binascii
import io
import stat
import struct
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

from PIL import Image

WORKER_DIR = Path(__file__).resolve().parents[1] / "backend" / "worker"
sys.path.insert(0, str(WORKER_DIR))

import archive_guard  # noqa: E402
from archive_guard import (  # noqa: E402
    ArchiveGuardError,
    UnsafeArchiveError,
    UnsupportedInputError,
    extract_zip,
    open_image_safely,
    validate_input,
)


def png_bytes(size: tuple[int, int] = (2, 2), color=(20, 40, 60)) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", size, color).save(buffer, format="PNG")
    return buffer.getvalue()


class ArchiveGuardTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tempdir = tempfile.TemporaryDirectory()
        self.root = Path(self.tempdir.name)

    def tearDown(self) -> None:
        self.tempdir.cleanup()

    def make_file(self, name: str, data: bytes) -> Path:
        path = self.root / name
        path.write_bytes(data)
        return path

    def test_valid_png_and_jpeg_signatures(self) -> None:
        png = self.make_file("sample.png", png_bytes())
        self.assertEqual(validate_input(png), "png")

        jpeg_buffer = io.BytesIO()
        Image.new("RGB", (3, 2), "navy").save(jpeg_buffer, format="JPEG")
        jpeg = self.make_file("sample.jpg", jpeg_buffer.getvalue())
        self.assertEqual(validate_input(jpeg), "jpeg")

    def test_extension_magic_mismatch_is_rejected(self) -> None:
        disguised = self.make_file("sample.jpg", png_bytes())
        with self.assertRaises(UnsupportedInputError):
            validate_input(disguised)

    def test_heic_and_rar_get_clear_errors(self) -> None:
        for name in ("photo.heic", "archive.rar"):
            path = self.make_file(name, b"not really an image")
            with self.assertRaises(UnsupportedInputError):
                validate_input(path)

    def test_zip_extracts_only_real_images(self) -> None:
        archive_path = self.root / "images.zip"
        with zipfile.ZipFile(archive_path, "w") as archive:
            archive.writestr("one.png", png_bytes())
            archive.writestr("nested/two.png", png_bytes(color=(1, 2, 3)))

        extracted = extract_zip(archive_path, self.root / "out")
        self.assertEqual(len(extracted), 2)
        self.assertEqual([item.index for item in extracted], [0, 1])
        self.assertTrue(all(item.path.is_file() for item in extracted))
        self.assertTrue(all(item.path.parent == self.root / "out" for item in extracted))

    def test_path_traversal_is_rejected_and_cleaned(self) -> None:
        archive_path = self.root / "traversal.zip"
        with zipfile.ZipFile(archive_path, "w") as archive:
            archive.writestr("safe.png", png_bytes())
            archive.writestr("../escape.png", png_bytes())

        output = self.root / "out"
        with self.assertRaises(UnsafeArchiveError):
            extract_zip(archive_path, output)
        self.assertEqual(list(output.glob("*.png")), [])

    def test_absolute_and_backslash_paths_are_rejected(self) -> None:
        for member in ("/tmp/absolute.png", "..\\escape.png", "C:/temp/drive.png"):
            archive_path = self.root / "unsafe.zip"
            with zipfile.ZipFile(archive_path, "w") as archive:
                archive.writestr(member, png_bytes())
            with self.assertRaises(UnsafeArchiveError, msg=member):
                extract_zip(archive_path, self.root / "out")

    def test_symlink_is_rejected(self) -> None:
        archive_path = self.root / "symlink.zip"
        info = zipfile.ZipInfo("link.png")
        info.external_attr = (stat.S_IFLNK | 0o777) << 16
        with zipfile.ZipFile(archive_path, "w") as archive:
            archive.writestr(info, png_bytes())
        with self.assertRaises(UnsafeArchiveError):
            extract_zip(archive_path, self.root / "out")

    def test_encrypted_entry_is_rejected(self) -> None:
        archive_path = self.root / "encrypted.zip"
        with zipfile.ZipFile(archive_path, "w") as archive:
            archive.writestr("secret.png", png_bytes())

        data = bytearray(archive_path.read_bytes())
        local_header = data.index(b"PK\x03\x04")
        data[local_header + 6] |= 0x1
        central_header = data.index(b"PK\x01\x02")
        data[central_header + 8] |= 0x1
        archive_path.write_bytes(data)

        with self.assertRaises(UnsafeArchiveError):
            extract_zip(archive_path, self.root / "out")

    def test_nested_archive_and_macos_entries_are_rejected(self) -> None:
        for member, data in (
            ("nested.zip", b"PK\x03\x04" + b"\x00" * 30),
            ("__MACOSX/photo.png", png_bytes()),
        ):
            archive_path = self.root / "bad.zip"
            with zipfile.ZipFile(archive_path, "w") as archive:
                archive.writestr(member, data)
            with self.assertRaises(UnsafeArchiveError, msg=member):
                extract_zip(archive_path, self.root / "out")

    def test_image_count_limit_uses_actual_entries(self) -> None:
        archive_path = self.root / "many.zip"
        with zipfile.ZipFile(archive_path, "w") as archive:
            for index in range(11):
                archive.writestr(f"{index}.png", png_bytes())
        with self.assertRaisesRegex(UnsafeArchiveError, "10-image"):
            extract_zip(archive_path, self.root / "out")

    def test_unpacked_limit_uses_actual_bytes(self) -> None:
        archive_path = self.root / "large.zip"
        with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("noise.png", png_bytes(size=(200, 200)))

        original_single = archive_guard.MAX_SINGLE_IMAGE_BYTES
        original_total = archive_guard.MAX_ZIP_UNPACKED_BYTES
        try:
            archive_guard.MAX_SINGLE_IMAGE_BYTES = 100
            archive_guard.MAX_ZIP_UNPACKED_BYTES = 10_000
            with self.assertRaisesRegex(UnsafeArchiveError, "15 MB"):
                extract_zip(archive_path, self.root / "out")
        finally:
            archive_guard.MAX_SINGLE_IMAGE_BYTES = original_single
            archive_guard.MAX_ZIP_UNPACKED_BYTES = original_total

    def test_pillow_decompression_bomb_header_is_rejected(self) -> None:
        def chunk(kind: bytes, data: bytes) -> bytes:
            crc = binascii.crc32(kind + data) & 0xFFFFFFFF
            return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", crc)

        raw = (
            b"\x89PNG\r\n\x1a\n"
            + chunk(b"IHDR", struct.pack(">IIBBBBB", 10000, 10000, 8, 2, 0, 0, 0))
            + chunk(b"IEND", b"")
        )
        path = self.make_file("bomb.png", raw)
        with self.assertRaises(UnsafeArchiveError):
            open_image_safely(path)

    def test_zip_with_no_images_is_rejected(self) -> None:
        archive_path = self.root / "empty.zip"
        with zipfile.ZipFile(archive_path, "w"):
            pass
        with self.assertRaises(ArchiveGuardError):
            extract_zip(archive_path, self.root / "out")


if __name__ == "__main__":
    unittest.main()