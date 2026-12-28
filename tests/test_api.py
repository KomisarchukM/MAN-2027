from __future__ import annotations

import json
import os
import sys
import unittest
import uuid
from pathlib import Path
from unittest.mock import patch

from botocore.exceptions import ClientError

API_DIR = Path(__file__).resolve().parents[1] / "backend" / "api"
sys.path.insert(0, str(API_DIR))

import job_status  # noqa: E402
import upload_init  # noqa: E402


def client_error(code: str, status: int) -> ClientError:
    return ClientError(
        {
            "Error": {"Code": code, "Message": code},
            "ResponseMetadata": {"HTTPStatusCode": status},
        },
        "FakeOperation",
    )


class FakeBody:
    def __init__(self, data: bytes) -> None:
        self.data = data

    def read(self, size: int = -1) -> bytes:
        return self.data if size is None or size < 0 else self.data[:size]


class FakeS3:
    def __init__(self) -> None:
        self.objects: dict[str, tuple[bytes, str]] = {}
        self.put_calls: list[dict[str, object]] = []
        self.post_calls: list[dict[str, object]] = []
        self.url_calls: list[dict[str, object]] = []
        self.conflicts = 0
        self.etag_counter = 0

    def get_object(self, *, Bucket, Key):
        if Key not in self.objects:
            raise client_error("NoSuchKey", 404)
        data, etag = self.objects[Key]
        return {"Body": FakeBody(data), "ETag": etag}

    def put_object(self, *, Bucket, Key, Body, ContentType=None, **kwargs):
        self.put_calls.append({"Bucket": Bucket, "Key": Key, **kwargs})
        if self.conflicts:
            self.conflicts -= 1
            raise client_error("PreconditionFailed", 412)
        if kwargs.get("IfNoneMatch") == "*" and Key in self.objects:
            raise client_error("PreconditionFailed", 412)
        if "IfMatch" in kwargs:
            current = self.objects.get(Key)
            if current is None or current[1] != kwargs["IfMatch"]:
                raise client_error("PreconditionFailed", 412)
        self.etag_counter += 1
        etag = f'"etag-{self.etag_counter}"'
        self.objects[Key] = (bytes(Body), etag)
        return {"ETag": etag}

    def generate_presigned_post(self, *, Bucket, Key, Conditions, ExpiresIn):
        self.post_calls.append(
            {
                "Bucket": Bucket,
                "Key": Key,
                "Conditions": Conditions,
                "ExpiresIn": ExpiresIn,
            }
        )
        return {
            "url": f"https://{Bucket}.s3.example.test/",
            "fields": {"key": Key},
        }

    def generate_presigned_url(self, operation, *, Params, ExpiresIn):
        self.url_calls.append(
            {"operation": operation, "Params": Params, "ExpiresIn": ExpiresIn}
        )
        return "https://signed.example.test/download"


class APITests(unittest.TestCase):
    def setUp(self) -> None:
        self.fake = FakeS3()
        self.env = patch.dict(
            os.environ,
            {
                "DEMO_PASSCODE": "test-passcode",
                "BUCKET_NAME": "bucket",
                "ALLOWED_ORIGIN": "http://localhost:5173",
                "ENABLE_DAILY_QUOTA": "1",
                "GLOBAL_DAILY_LIMIT": "2",
                "MAX_IMAGE_UPLOAD_BYTES": str(15 * 1024 * 1024),
                "MAX_ZIP_UPLOAD_BYTES": str(25 * 1024 * 1024),
            },
            clear=False,
        )
        self.env.start()
        self.upload_patch = patch.object(upload_init, "_s3_client", self.fake)
        self.status_patch = patch.object(job_status, "_s3_client", self.fake)
        self.upload_patch.start()
        self.status_patch.start()

    def tearDown(self) -> None:
        self.status_patch.stop()
        self.upload_patch.stop()
        self.env.stop()

    def upload_event(self, payload, passcode="test-passcode"):
        headers = {}
        if passcode is not None:
            headers["X-Demo-Passcode"] = passcode
        return {
            "headers": headers,
            "body": json.dumps(payload),
            "requestContext": {"http": {"method": "POST"}},
        }

    def status_event(self, date, job_id, passcode="test-passcode"):
        headers = {}
        if passcode is not None:
            headers["X-Demo-Passcode"] = passcode
        return {
            "headers": headers,
            "pathParameters": {"date": date, "job_id": job_id},
            "requestContext": {"http": {"method": "GET"}},
        }

    def body(self, result):
        return json.loads(result["body"])

    def test_passcode_is_required_by_both_handlers(self) -> None:
        payload = {"filename": "a.png", "size_bytes": 10}
        upload = upload_init.handler(self.upload_event(payload, "wrong"), None)
        status = job_status.handler(
            self.status_event("2026-12-28", str(uuid.uuid4()), None), None
        )
        self.assertEqual(upload["statusCode"], 401)
        self.assertEqual(status["statusCode"], 401)

    def test_heic_rar_and_declared_oversize_are_rejected(self) -> None:
        for filename in ("photo.heic", "photo.rar"):
            result = upload_init.handler(
                self.upload_event({"filename": filename, "size_bytes": 10}),
                None,
            )
            self.assertEqual(result["statusCode"], 400)
        result = upload_init.handler(
            self.upload_event(
                {"filename": "large.png", "size_bytes": 16 * 1024 * 1024}
            ),
            None,
        )
        self.assertEqual(result["statusCode"], 400)
        self.assertEqual(self.body(result)["code"], "invalid_size")

    def test_upload_init_reserves_quota_and_returns_presigned_post(self) -> None:
        result = upload_init.handler(
            self.upload_event(
                {
                    "filename": "sample.png",
                    "content_type": "image/png",
                    "size_bytes": 1234,
                }
            ),
            None,
        )
        self.assertEqual(result["statusCode"], 200)
        body = self.body(result)
        self.assertEqual(body["poll_interval_ms"], 2500)
        self.assertEqual(body["upload"]["fields"]["key"], self.fake.post_calls[0]["Key"])
        self.assertIn(
            ["content-length-range", 1, 15 * 1024 * 1024],
            self.fake.post_calls[0]["Conditions"],
        )
        quota_key = f"limits/{body['date']}.json"
        stored = json.loads(self.fake.objects[quota_key][0])
        self.assertEqual(stored, {"count": 1})

    def test_daily_quota_cap_returns_429(self) -> None:
        payload = {"filename": "a.png", "size_bytes": 10}
        with patch.dict(os.environ, {"GLOBAL_DAILY_LIMIT": "1"}):
            first = upload_init.handler(self.upload_event(payload), None)
            second = upload_init.handler(self.upload_event(payload), None)
        self.assertEqual(first["statusCode"], 200)
        self.assertEqual(second["statusCode"], 429)
        self.assertEqual(self.body(second)["code"], "daily_quota_exceeded")
        self.assertIn("Retry-After", second["headers"])

    def test_quota_conditional_conflicts_are_retried(self) -> None:
        self.fake.conflicts = 2
        with patch.object(upload_init.time, "sleep", return_value=None):
            result = upload_init.handler(
                self.upload_event({"filename": "a.png", "size_bytes": 10}),
                None,
            )
        self.assertEqual(result["statusCode"], 200)
        quota_writes = [
            call for call in self.fake.put_calls if str(call["Key"]).startswith("limits/")
        ]
        self.assertEqual(len(quota_writes), 3)

    def test_quota_conflict_exhaustion_returns_429(self) -> None:
        self.fake.conflicts = 99
        with patch.object(upload_init.time, "sleep", return_value=None):
            result = upload_init.handler(
                self.upload_event({"filename": "a.png", "size_bytes": 10}),
                None,
            )
        self.assertEqual(result["statusCode"], 429)

    def test_quota_can_be_disabled_without_counter_writes(self) -> None:
        with patch.dict(
            os.environ,
            {"ENABLE_DAILY_QUOTA": "0", "GLOBAL_DAILY_LIMIT": "not-a-number"},
        ):
            first = upload_init.handler(
                self.upload_event({"filename": "a.png", "size_bytes": 10}),
                None,
            )
            second = upload_init.handler(
                self.upload_event({"filename": "b.zip", "size_bytes": 10}),
                None,
            )
        self.assertEqual(first["statusCode"], 200)
        self.assertEqual(second["statusCode"], 200)
        self.assertFalse(
            any(key.startswith("limits/") for key in self.fake.objects)
        )

    def test_invalid_quota_switch_fails_closed(self) -> None:
        with patch.dict(os.environ, {"ENABLE_DAILY_QUOTA": "maybe"}):
            result = upload_init.handler(
                self.upload_event({"filename": "a.png", "size_bytes": 10}),
                None,
            )
        self.assertEqual(result["statusCode"], 500)
        self.assertEqual(self.body(result)["code"], "configuration_error")

    def test_job_status_processing_failed_and_completed(self) -> None:
        date = "2026-12-28"
        job_id = str(uuid.uuid4())
        processing = job_status.handler(self.status_event(date, job_id), None)
        self.assertEqual(self.body(processing), {"status": "processing"})

        self.fake.objects[f"results/{date}/{job_id}/error.json"] = (
            json.dumps({"status": "failed", "error": "bad archive"}).encode(),
            '"error"',
        )
        failed = job_status.handler(self.status_event(date, job_id), None)
        self.assertEqual(self.body(failed)["status"], "failed")
        self.assertEqual(self.body(failed)["error"], "bad archive")

        cleaned_key = f"results/{date}/{job_id}/cleaned/00_sample.png"
        result = {
            "status": "completed",
            "job_id": job_id,
            "date": date,
            "images": [
                {
                    "filename": "sample.png",
                    "cleaned_s3_key": cleaned_key,
                    "cleaned_notice": "Metadata removed only.",
                }
            ],
        }
        self.fake.objects[f"results/{date}/{job_id}/result.json"] = (
            json.dumps(result).encode(),
            '"result"',
        )
        completed = job_status.handler(self.status_event(date, job_id), None)
        self.assertEqual(completed["statusCode"], 200)
        image = self.body(completed)["images"][0]
        self.assertNotIn("cleaned_s3_key", image)
        self.assertEqual(
            image["cleaned_download_url"],
            "https://signed.example.test/download",
        )
        disposition = self.fake.url_calls[-1]["Params"]["ResponseContentDisposition"]
        self.assertTrue(disposition.startswith("attachment;"))

    def test_job_status_rejects_invalid_paths_and_foreign_keys(self) -> None:
        invalid = job_status.handler(self.status_event("bad", "bad"), None)
        self.assertEqual(invalid["statusCode"], 400)

        date = "2026-12-28"
        job_id = str(uuid.uuid4())
        result = {
            "status": "completed",
            "images": [
                {
                    "filename": "x.png",
                    "cleaned_s3_key": "results/2026-12-28/other/cleaned/x.png",
                }
            ],
        }
        self.fake.objects[f"results/{date}/{job_id}/result.json"] = (
            json.dumps(result).encode(),
            '"result"',
        )
        with patch.object(job_status.logger, "exception"):
            response = job_status.handler(self.status_event(date, job_id), None)
        self.assertEqual(response["statusCode"], 500)
        self.assertEqual(self.body(response)["code"], "result_error")

    def test_missing_result_without_list_bucket_is_processing(self) -> None:
        missing = ClientError(
            {
                "Error": {
                    "Code": "AccessDenied",
                    "Message": "not authorized to perform: s3:ListBucket",
                },
                "ResponseMetadata": {"HTTPStatusCode": 403},
            },
            "GetObject",
        )
        with patch.object(self.fake, "get_object", side_effect=missing):
            result = job_status.handler(
                self.status_event("2026-12-28", str(uuid.uuid4())),
                None,
            )
        self.assertEqual(result["statusCode"], 200)
        self.assertEqual(self.body(result), {"status": "processing"})


if __name__ == "__main__":
    unittest.main()