from __future__ import annotations

import json
import logging
import os
import re
import uuid
from datetime import datetime
from pathlib import PurePosixPath
from typing import Any

import boto3
from botocore.config import Config
from botocore.exceptions import ClientError

from common import (
    error,
    request_method,
    require_passcode,
    response,
)

MAX_RESULT_BYTES = 2 * 1024 * 1024
_s3_client: Any | None = None
logger = logging.getLogger()
logger.setLevel(logging.INFO)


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


def _is_missing(exc: ClientError) -> bool:
    code = str(exc.response.get("Error", {}).get("Code", ""))
    status = int(exc.response.get("ResponseMetadata", {}).get("HTTPStatusCode", 0))
    message = str(exc.response.get("Error", {}).get("Message", ""))
    if status == 403 and "s3:ListBucket" in message:
        # Without ListBucket, S3 hides a missing key behind AccessDenied.
        return True
    return status == 404 or code in {"404", "NoSuchKey", "NotFound"}


def _read_json(s3: Any, bucket: str, key: str) -> dict[str, Any] | None:
    try:
        result = s3.get_object(Bucket=bucket, Key=key)
    except ClientError as exc:
        if _is_missing(exc):
            return None
        raise
    raw = result["Body"].read(MAX_RESULT_BYTES + 1)
    if len(raw) > MAX_RESULT_BYTES:
        raise ValueError("Stored job JSON is unexpectedly large.")
    payload = json.loads(raw)
    if not isinstance(payload, dict):
        raise ValueError("Stored job JSON must be an object.")
    return payload


def _valid_date(value: str) -> bool:
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
        return False
    try:
        datetime.strptime(value, "%Y-%m-%d")
    except ValueError:
        return False
    return True


def _valid_job_id(value: str) -> str | None:
    if not re.fullmatch(r"[0-9a-fA-F-]{36}", value):
        return None
    try:
        return str(uuid.UUID(value))
    except ValueError:
        return None


def _safe_download_name(key: str) -> str:
    name = PurePosixPath(key).name
    safe = "".join(
        char if char.isascii() and (char.isalnum() or char in {".", "_", "-"}) else "_"
        for char in name
    ).strip(".")
    return (safe or "download")[:120]


def _validate_cleaned_key(key: str, date: str, job_id: str) -> None:
    path = PurePosixPath(key)
    expected = ("results", date, job_id, "cleaned")
    if len(path.parts) != 5 or path.parts[:4] != expected:
        raise ValueError("Result contains an invalid cleaned-object key.")
    if path.name in {"", ".", ".."} or "\\" in key:
        raise ValueError("Result contains an invalid cleaned-object key.")


def _sign_result(
    s3: Any,
    bucket: str,
    payload: dict[str, Any],
    *,
    date: str,
    job_id: str,
) -> dict[str, Any]:
    images = payload.get("images")
    if not isinstance(images, list):
        raise ValueError("Result images must be an array.")
    for image in images:
        if not isinstance(image, dict):
            raise ValueError("Result image entry must be an object.")
        key = image.pop("cleaned_s3_key", None)
        if not isinstance(key, str) or not key:
            raise ValueError("Result image is missing cleaned_s3_key.")
        _validate_cleaned_key(key, date, job_id)
        disposition = f'attachment; filename="{_safe_download_name(key)}"'
        image["cleaned_download_url"] = s3.generate_presigned_url(
            "get_object",
            Params={
                "Bucket": bucket,
                "Key": key,
                "ResponseContentDisposition": disposition,
            },
            ExpiresIn=300,
        )
    return payload


def handler(event: dict[str, Any], context: Any) -> dict[str, Any]:
    method = request_method(event)
    if method and method != "GET":
        return error(405, "Method not allowed.", code="method_not_allowed")
    denied = require_passcode(event)
    if denied is not None:
        return denied

    params = event.get("pathParameters")
    if not isinstance(params, dict):
        params = {}
    date = str(params.get("date", ""))
    raw_job_id = str(params.get("job_id", ""))
    if not _valid_date(date):
        return error(400, "date must use YYYY-MM-DD.", code="invalid_job")
    job_id = _valid_job_id(raw_job_id)
    if job_id is None:
        return error(400, "job_id must be a UUID.", code="invalid_job")

    bucket = os.environ.get("BUCKET_NAME", "").strip()
    if not bucket:
        return error(500, "Job service is not configured.", code="configuration_error")

    s3 = _s3()
    prefix = f"results/{date}/{job_id}"
    try:
        result = _read_json(s3, bucket, f"{prefix}/result.json")
        if result is not None:
            return response(
                200,
                _sign_result(s3, bucket, result, date=date, job_id=job_id),
            )
        failure = _read_json(s3, bucket, f"{prefix}/error.json")
    except (ClientError, ValueError, TypeError, KeyError) as exc:
        logger.exception("Could not read job result: %s", exc)
        return error(500, "Could not read the job result.", code="result_error")

    if failure is not None:
        message = failure.get("error", "The scan failed.")
        if not isinstance(message, str):
            message = "The scan failed."
        return response(
            200,
            {
                "status": "failed",
                "job_id": job_id,
                "date": date,
                "error": message[:1000],
            },
        )
    return response(200, {"status": "processing"})