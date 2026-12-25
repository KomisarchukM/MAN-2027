from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
import uuid
from pathlib import Path
from unittest.mock import patch

from PIL import Image

WORKER_DIR = Path(__file__).resolve().parents[1] / "backend" / "worker"
sys.path.insert(0, str(WORKER_DIR))

import handler as worker_handler  # noqa: E402


class FakeS3:
    def __init__(self) -> None:
        self.objects: dict[tuple[str, str], bytes] = {}

    def put_object(self, *, Bucket, Key, Body, ContentType=None, **kwargs) -> None:
        self.objects[(Bucket, Key)] = bytes(Body)

    def head_object(self, *, Bucket, Key) -> dict[str, int]:
        return {"ContentLength": len(self.objects[(Bucket, Key)])}

    def download_file(self, Bucket, Key, Filename) -> None:
        Path(Filename).write_bytes(self.objects[(Bucket, Key)])

    def upload_file(self, Filename, Bucket, Key, ExtraArgs=None) -> None:
        self.objects[(Bucket, Key)] = Path(Filename).read_bytes()


class HandlerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tempdir = tempfile.TemporaryDirectory()
        self.root = Path(self.tempdir.name)
        self.job_id = str(uuid.uuid4())
        self.date = "2026-12-25"
        self.sample = self.root / "sample.png"
        Image.new("RGB", (120, 80), "white").save(self.sample, format="PNG")

    def tearDown(self) -> None:
        self.tempdir.cleanup()

    def test_s3_event_can_be_read_from_sqs_body(self) -> None:
        event = {
            "Records": [
                {
                    "body": json.dumps(
                        {
                            "Records": [
                                {
                                    "s3": {
                                        "bucket": {"name": "bucket"},
                                        "object": {
                                            "key": (
                                                f"uploads/{self.date}/{self.job_id}/"
                                                "input.png"
                                            )
                                        },
                                    }
                                }
                            ]
                        }
                    )
                }
            ]
        }
        objects = list(worker_handler._iter_s3_objects(event))
        self.assertEqual(len(objects), 1)
        bucket, key, date, job_id, extension = worker_handler._parse_s3_object(
            objects[0]
        )
        self.assertEqual(bucket, "bucket")
        self.assertEqual(date, self.date)
        self.assertEqual(job_id, self.job_id)
        self.assertEqual(extension, "png")

    def test_sqs_s3_event_writes_result_and_cleaned_outputs(self) -> None:
        fake = FakeS3()
        key = f"uploads/{self.date}/{self.job_id}/input.png"
        fake.objects[("bucket", key)] = self.sample.read_bytes()
        event = {
            "Records": [
                {
                    "body": json.dumps(
                        {
                            "Records": [
                                {
                                    "s3": {
                                        "bucket": {"name": "bucket"},
                                        "object": {"key": key},
                                    }
                                }
                            ]
                        }
                    )
                }
            ]
        }
        with patch.dict(
            os.environ,
            {"BUCKET_NAME": "bucket", "ENABLE_BEDROCK": "0"},
            clear=False,
        ), patch.object(worker_handler, "_s3_client", fake):
            response = worker_handler.handler(event, None)

        self.assertEqual(response["statusCode"], 200)
        body = json.loads(response["body"])
        self.assertEqual(body["status"], "completed")
        self.assertEqual(body["summary"]["total_images"], 1)
        result_key = f"results/{self.date}/{self.job_id}/result.json"
        self.assertIn(("bucket", result_key), fake.objects)
        result = json.loads(fake.objects[("bucket", result_key)])
        self.assertEqual(result["images"][0]["filename"], "input.png")
        cleaned_key = result["images"][0]["cleaned_s3_key"]
        self.assertIn(("bucket", cleaned_key), fake.objects)
        self.assertFalse((Path("/tmp") / self.job_id).exists())

    def test_local_mode_writes_result_and_cleaned_file(self) -> None:
        output = self.root / "out"
        event = {
            "local_path": str(self.sample),
            "job_id": self.job_id,
            "date": self.date,
            "use_ai": False,
        }
        with patch.dict(
            os.environ,
            {
                "ALLOW_LOCAL_TEST": "1",
                "LOCAL_OUTPUT_DIR": str(output),
            },
            clear=False,
        ):
            response = worker_handler.handler(event, None)

        self.assertEqual(response["statusCode"], 200)
        body = json.loads(response["body"])
        self.assertEqual(body["status"], "completed")
        self.assertTrue((output / "result.json").is_file())
        cleaned = Path(body["images"][0]["cleaned_s3_key"])
        self.assertTrue(cleaned.is_file())
        self.assertFalse((Path("/tmp") / self.job_id).exists())

    def test_invalid_local_event_writes_error_file(self) -> None:
        output = self.root / "out"
        with patch.dict(
            os.environ,
            {
                "ALLOW_LOCAL_TEST": "1",
                "LOCAL_OUTPUT_DIR": str(output),
            },
            clear=False,
        ):
            response = worker_handler.handler({"local_path": "/missing.png"}, None)
        self.assertEqual(response["statusCode"], 200)
        body = json.loads(response["body"])
        self.assertEqual(body["status"], "failed")
        self.assertTrue((output / "error.json").is_file())


if __name__ == "__main__":
    unittest.main()