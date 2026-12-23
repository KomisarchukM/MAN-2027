from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image, PngImagePlugin

WORKER_DIR = Path(__file__).resolve().parents[1] / "backend" / "worker"
sys.path.insert(0, str(WORKER_DIR))

from cleaner import clean_image, verify_metadata_free  # noqa: E402

STARTER_DATASET = Path(__file__).resolve().parents[2] / "Create_dataset" / "dataset"


class CleanerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tempdir = tempfile.TemporaryDirectory()
        self.root = Path(self.tempdir.name)

    def tearDown(self) -> None:
        self.tempdir.cleanup()

    def test_exif_orientation_is_applied_and_metadata_removed(self) -> None:
        source = self.root / "oriented.jpg"
        output = self.root / "oriented.cleaned.jpg"
        exif = Image.Exif()
        exif[274] = 6
        exif[270] = "private description"
        Image.new("RGB", (4, 2), "red").save(source, format="JPEG", exif=exif)

        result = clean_image(source, output)
        self.assertEqual(result.dimensions, (2, 4))
        with Image.open(output) as cleaned:
            self.assertEqual(cleaned.size, (2, 4))
            self.assertEqual(len(cleaned.getexif()), 0)
            self.assertNotIn("exif", cleaned.info)
        verify_metadata_free(output)

    def test_png_text_is_removed_but_rgba_pixels_survive(self) -> None:
        source = self.root / "alpha.png"
        output = self.root / "alpha.cleaned.png"
        array = np.array(
            [
                [[255, 0, 0, 255], [0, 255, 0, 128]],
                [[0, 0, 255, 0], [255, 255, 255, 64]],
            ],
            dtype=np.uint8,
        )
        metadata = PngImagePlugin.PngInfo()
        metadata.add_text("Comment", "sensitive text")
        metadata.add_text("XML:com.adobe.xmp", "<xmp>private</xmp>")
        Image.fromarray(array, "RGBA").save(source, format="PNG", pnginfo=metadata)

        clean_image(source, output)
        with Image.open(output) as cleaned:
            self.assertEqual(cleaned.mode, "RGBA")
            np.testing.assert_array_equal(np.asarray(cleaned), array)
            self.assertFalse(getattr(cleaned, "text", {}))
        verify_metadata_free(output)

    def test_output_cannot_overwrite_input(self) -> None:
        source = self.root / "same.png"
        Image.new("RGB", (2, 2), "blue").save(source, format="PNG")
        with self.assertRaises(ValueError):
            clean_image(source, source)

    @unittest.skipUnless(
        (STARTER_DATASET / "clean" / "img_001.png").is_file(),
        "starter dataset is not available",
    )
    def test_starter_image_can_be_cleaned(self) -> None:
        source = STARTER_DATASET / "clean" / "img_001.png"
        output = self.root / "starter.cleaned.png"
        result = clean_image(source, output)
        self.assertEqual(result.format, "PNG")
        verify_metadata_free(output)


if __name__ == "__main__":
    unittest.main()