from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from urllib.parse import unquote, urlparse

from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from scan_local import (  # noqa: E402
    IMAGE_FIELDS,
    TOP_LEVEL_FIELDS,
    build_report,
    validate_report,
)

STARTER_DATASET = PROJECT_ROOT.parent / "Create_dataset" / "dataset"


class LocalReportTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tempdir = tempfile.TemporaryDirectory()
        self.root = Path(self.tempdir.name)
        self.output = self.root / "cleaned"

    def tearDown(self) -> None:
        self.tempdir.cleanup()

    def test_build_report_matches_contract_and_cleans_metadata(self) -> None:
        source = self.root / "sample.png"
        Image.new("RGB", (120, 80), "white").save(source, format="PNG")

        report = build_report(source, self.output)
        validate_report(report)
        self.assertEqual(set(report), TOP_LEVEL_FIELDS)
        self.assertEqual(report["summary"]["total_images"], 1)
        image = report["images"][0]
        self.assertEqual(set(image), IMAGE_FIELDS)
        self.assertEqual(image["format"], "PNG")
        self.assertEqual(image["dimensions"], [120, 80])
        self.assertEqual(image["ai_score"], 0)
        self.assertFalse(image["ai_analysis"]["used_vision"])

        cleaned = Path(unquote(urlparse(image["cleaned_download_url"]).path))
        self.assertTrue(cleaned.is_file())
        with Image.open(cleaned) as reopened:
            self.assertEqual(len(reopened.getexif()), 0)
            self.assertNotIn("icc_profile", reopened.info)

    def test_cli_prints_only_parseable_json(self) -> None:
        source = self.root / "sample.png"
        Image.new("RGB", (120, 80), "white").save(source, format="PNG")
        process = subprocess.run(
            [
                sys.executable,
                str(PROJECT_ROOT / "scan_local.py"),
                str(source),
                "--output-dir",
                str(self.output),
            ],
            cwd=PROJECT_ROOT,
            text=True,
            capture_output=True,
            timeout=120,
        )
        self.assertEqual(process.returncode, 0, process.stderr)
        report = json.loads(process.stdout)
        self.assertEqual(report["status"], "completed")
        self.assertEqual(report["input_filename"], "sample.png")
        self.assertEqual(process.stderr, "")

    def test_zip_produces_one_report_and_one_cleaned_file_per_image(self) -> None:
        archive_path = self.root / "samples.zip"
        with zipfile.ZipFile(archive_path, "w") as archive:
            for index, color in enumerate(("white", "navy")):
                image_path = self.root / f"{index}.png"
                Image.new("RGB", (90, 60), color).save(image_path, format="PNG")
                archive.write(image_path, arcname=f"folder/{index}.png")

        report = build_report(archive_path, self.output)
        self.assertEqual(report["summary"]["total_images"], 2)
        self.assertEqual(len(report["images"]), 2)
        self.assertEqual(
            [image["filename"] for image in report["images"]],
            ["0.png", "1.png"],
        )
        self.assertEqual(len(list(self.output.glob("*.png"))), 2)

    def test_unsafe_zip_returns_failed_json(self) -> None:
        archive_path = self.root / "unsafe.zip"
        with zipfile.ZipFile(archive_path, "w") as archive:
            archive.writestr("../escape.png", b"not reached")
        process = subprocess.run(
            [
                sys.executable,
                str(PROJECT_ROOT / "scan_local.py"),
                str(archive_path),
                "--output-dir",
                str(self.output),
            ],
            cwd=PROJECT_ROOT,
            text=True,
            capture_output=True,
            timeout=120,
        )
        self.assertEqual(process.returncode, 1)
        self.assertEqual(json.loads(process.stdout)["status"], "failed")


if __name__ == "__main__":
    unittest.main()