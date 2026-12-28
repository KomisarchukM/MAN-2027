from __future__ import annotations

import json
import logging
import os
import random
import time
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import boto3
from botocore.config import Config
from botocore.exceptions import ClientError

from common import (
    env_flag,
    error,
    json_body,
    positive_int_env,
    request_method,
    require_passcode,
    response,
)

IMAGE_EXTENSIONS = {".png": "png", ".jpg": "jpg", ".jpeg": "jpeg"}
UPLOAD_EXTENSIONS = {**IMAGE_EXTENSIONS, ".zip": "zip"}
MAX_QUOTA_ATTEMPTS = 5
_s3_client: Any | None = None
logger = logging.getLogger()
logger.setLevel(logging.INFO)


class QuotaError(RuntimeError):
    pass


def _s3() -> Any:
    global _s3_client
    if _s3_client is None:
        _s3_client = boto3.client(
            "s3",
            region_name=os.environ.get("AWS_REGION")
            or os.environ.get("AWS_DEFAULT_REGION"),
            config=Config(
                signature_version="s3v4",
                s3={"addressing_style": "virtual"},
            ),
        )
    return _s3_client


def _error_code(exc: ClientError) -> str:
    return str(exc.response.get("Error", {}).get("Code", ""))


def _http_status(exc: ClientError) -> int:
    return int(exc.response.get("ResponseMetadata", {}).get("HTTPStatusCode", 0))


def _is_missing(exc: ClientError) -> bool:
    return _http_status(exc) == 404 or _error_code(exc) in {
        "404",
        "NoSuchKey",
        "NotFound",
    }


def _is_conditional_conflict(exc: ClientError) -> bool:
    return _http_status(exc) in {409, 412} or _error_code(exc) in {
        "409",
        "412",
        "ConditionalRequestConflict",
        "PreconditionFailed",
    }


def _read_counter(s3: Any, bucket: str, key: str) -> tuple[int | None, str | None]:
    try:
        result = s3.get_object(Bucket=bucket, Key=key)
    except ClientError as exc:
        if _is_missing(exc):
            return None, None
        raise
    raw = result["Body"].read(4096)
    try:
        payload = json.loads(raw)
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise QuotaError("Daily quota object is not valid JSON.") from exc
    if not isinstance(payload, dict):
        raise QuotaError("Daily quota object must be a JSON object.")
    count = payload.get("count")
    if isinstance(count, bool) or not isinstance(count, int) or count < 0:
        raise QuotaError("Daily quota count must be a non-negative integer.")
    return count, str(result.get("ETag", ""))


def reserve_quota(s3: Any, bucket: str, date: str, limit: int) -> bool:
    """Atomically reserve one slot; False means the caller should return 429."""
    if not env_flag("ENABLE_DAILY_QUOTA", default=True):
        return True

    key = f"limits/{date}.json"
    for attempt in range(MAX_QUOTA_ATTEMPTS):
        # S3 hides missing keys behind 403 when the caller lacks ListBucket.
        # Creating first avoids granting that extra permission.
        try:
            s3.put_object(
                Bucket=bucket,
                Key=key,
                Body=b'{"count":1}',
                ContentType="application/json",
                IfNoneMatch="*",
            )
            return True
        except ClientError as exc:
            if not _is_conditional_conflict(exc):
                raise

        # The key exists (or a concurrent request created it). Reading an
        # existing key needs only s3:GetObject, not s3:ListBucket.
        try:
            count, etag = _read_counter(s3, bucket, key)
        except ClientError as exc:
            if _http_status(exc) != 403:
                raise
            count, etag = None, None
        if count is not None:
            if count >= limit:
                return False
            try:
                s3.put_object(
                    Bucket=bucket,
                    Key=key,
                    Body=json.dumps({"count": count + 1}).encode("utf-8"),
                    ContentType="application/json",
                    IfMatch=etag,
                )
                return True
            except ClientError as exc:
                if not _is_conditional_conflict(exc):
                    raise
        if attempt + 1 < MAX_QUOTA_ATTEMPTS:
            time.sleep(random.uniform(0.02, 0.08) * (attempt + 1))
    return False


def _retry_after_seconds() -> int:
    now = datetime.now(timezone.utc)
    tomorrow = (now + timedelta(days=1)).replace(
        hour=0,
        minute=0,
        second=0,
        microsecond=0,
    )
    return max(1, int((tomorrow - now).total_seconds()))


def _size_limit(extension: str) -> int:
    if extension == ".zip":
        return positive_int_env("MAX_ZIP_UPLOAD_BYTES", 25 * 1024 * 1024)
    return positive_int_env("MAX_IMAGE_UPLOAD_BYTES", 15 * 1024 * 1024)


def _bad_extension(extension: str) -> Any | None:
    if extension in {".heic", ".heif"}:
        return error(
            400,
            "HEIC/HEIF is not supported; convert to JPG or PNG.",
            code="unsupported_type",
        )
    if extension == ".rar":
        return error(
            400,
            "RAR is not supported; repack the files as ZIP.",
            code="unsupported_type",
        )
    return None


def handler(event: dict[str, Any], context: Any) -> dict[str, Any]:
    method = request_method(event)
    if method and method != "POST":
        return error(405, "Method not allowed.", code="method_not_allowed")
    denied = require_passcode(event)
    if denied is not None:
        return denied

    try:
        payload = json_body(event)
    except ValueError as exc:
        return error(400, str(exc), code="invalid_request")

    filename = payload.get("filename")
    if not isinstance(filename, str) or not filename.strip():
        return error(400, "filename is required.", code="invalid_filename")
    if len(filename) > 255 or any(ord(char) < 32 for char in filename):
        return error(400, "filename is invalid.", code="invalid_filename")

    extension = Path(filename).suffix.lower()
    extension_error = _bad_extension(extension)
    if extension_error is not None:
        return extension_error
    if extension not in UPLOAD_EXTENSIONS:
        return error(
            400,
            "Unsupported file type; use PNG, JPG, JPEG, or ZIP.",
            code="unsupported_type",
        )

    size = payload.get("size_bytes")
    if isinstance(size, bool) or not isinstance(size, int):
        return error(400, "size_bytes must be an integer.", code="invalid_size")
    try:
        limit = _size_limit(extension)
    except ValueError:
        return error(
            500,
            "Upload size limits are not configured.",
            code="configuration_error",
        )
    if size < 1 or size > limit:
        return error(
            400,
            f"File size must be between 1 and {limit} bytes for this type.",
            code="invalid_size",
        )

    content_type = payload.get("content_type", "")
    if content_type is not None and not isinstance(content_type, str):
        return error(400, "content_type must be a string.", code="invalid_request")
    if isinstance(content_type, str) and len(content_type) > 100:
        return error(400, "content_type is too long.", code="invalid_request")

    bucket = os.environ.get("BUCKET_NAME", "").strip()
    if not bucket:
        return error(500, "Upload service is not configured.", code="configuration_error")
    date = datetime.now(timezone.utc).date().isoformat()
    s3 = _s3()
    try:
        quota_enabled = env_flag("ENABLE_DAILY_QUOTA", default=True)
    except ValueError:
        return error(
            500,
            "Upload quota switch is not configured correctly.",
            code="configuration_error",
        )
    if quota_enabled:
        try:
            quota_limit = positive_int_env("GLOBAL_DAILY_LIMIT", 50)
        except ValueError:
            return error(
                500,
                "Upload quota is not configured.",
                code="configuration_error",
            )
    else:
        quota_limit = 0
    try:
        allowed = reserve_quota(s3, bucket, date, quota_limit)
    except (ClientError, QuotaError, ValueError) as exc:
        logger.exception("Could not reserve upload quota: %s", exc)
        return error(500, "Could not reserve an upload slot.", code="quota_error")
    if not allowed:
        return error(
            429,
            "The global daily upload limit has been reached. Try again tomorrow.",
            code="daily_quota_exceeded",
            extra_headers={"Retry-After": str(_retry_after_seconds())},
        )

    job_id = str(uuid.uuid4())
    key = f"uploads/{date}/{job_id}/input.{UPLOAD_EXTENSIONS[extension]}"
    try:
        upload = s3.generate_presigned_post(
            Bucket=bucket,
            Key=key,
            Conditions=[
                ["eq", "$key", key],
                ["content-length-range", 1, limit],
            ],
            ExpiresIn=300,
        )
    except Exception as exc:
        logger.exception("Could not create upload POST: %s", exc)
        return error(500, "Could not create the upload URL.", code="upload_url_error")

    return response(
        200,
        {
            "job_id": job_id,
            "date": date,
            "upload": upload,
            "poll_interval_ms": 2500,
        },
    )