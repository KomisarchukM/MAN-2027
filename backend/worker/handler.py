from __future__ import annotations

import json
import os
import re
import shutil
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Mapping
from urllib.parse import unquote_plus

import boto3

from ai_evaluator import EvaluationResult, evaluate_image, vision_required
from archive_guard import (
    MAX_SINGLE_IMAGE_BYTES,
    MAX_ZIP_BYTES,
    collect_inputs,
    remove_tree,
)
from cleaner import clean_image
from scanner import instruction_matches, make_enhanced_crop, scan_image

JOB_KEY_PATTERN = re.compile(
    r"^uploads/(?P<date>\d{4}-\d{2}-\d{2})/"
    r"(?P<job_id>[0-9a-fA-F-]{36})/"
    r"input\.(?P<ext>png|jpg|jpeg|zip)$"
)
VERDICT_RANK = {"clean": 0, "suspicious": 1, "malicious": 2, "needs_review": 3}
CLEANED_NOTICE = "Metadata removed only. Visual/pixel anomalies remain in this file."
_s3_client: Any | None = None


def _s3() -> Any:
    global _s3_client
    if _s3_client is None:
        _s3_client = boto3.client("s3")
    return _s3_client


def _local_test_enabled() -> bool:
    return os.environ.get("ALLOW_LOCAL_TEST") == "1"


def _safe_stem(filename: str) -> str:
    stem = Path(filename).stem
    safe = "".join(
        char if char.isalnum() or char in {"-", "_", "."} else "_"
        for char in stem
    ).strip(".")
    return (safe or "image")[:100]


def _cleaned_name(index: int, original_name: str, image_format: str) -> str:
    extension = "jpg" if image_format == "JPEG" else "png"
    return f"{index:02d}_{_safe_stem(original_name)}.{extension}"


def _iter_s3_objects(event: Mapping[str, Any]) -> Iterator[Mapping[str, Any]]:
    """Yield S3 object records from direct S3 events or SQS-wrapped events."""
    records = event.get("Records", [])
    if not isinstance(records, list):
        return
    for record in records:
        if not isinstance(record, Mapping):
            continue
        if "s3" in record:
            yield record["s3"]
            continue
        body = record.get("body")
        if not isinstance(body, str):
            continue
        try:
            parsed = json.loads(body)
        except json.JSONDecodeError:
            continue
        nested = parsed.get("Records", [])
        if isinstance(nested, list):
            for item in nested:
                if isinstance(item, Mapping) and "s3" in item:
                    yield item["s3"]


def _parse_s3_object(s3_object: Mapping[str, Any]) -> tuple[str, str, str, str, str]:
    bucket = str(s3_object["bucket"]["name"])
    key = unquote_plus(str(s3_object["object"]["key"]))
    match = JOB_KEY_PATTERN.fullmatch(key)
    if not match:
        raise ValueError(f"Unexpected S3 input key: {key!r}")
    date = match.group("date")
    datetime.strptime(date, "%Y-%m-%d")
    job_id = match.group("job_id")
    extension = match.group("ext")
    return bucket, key, date, job_id, extension


def _local_input(event: Mapping[str, Any]) -> tuple[str, str, str, Path]:
    if not _local_test_enabled():
        raise ValueError("Local test events require ALLOW_LOCAL_TEST=1.")
    raw_path = event.get("local_path")
    if not isinstance(raw_path, str) or not raw_path:
        raise ValueError("Local test event is missing local_path.")
    path = Path(raw_path)
    if not path.is_file():
        raise ValueError(f"Local test input does not exist: {path}")
    job_id = str(event.get("job_id") or uuid.uuid4())
    if not re.fullmatch(r"[0-9a-fA-F-]{36}", job_id):
        raise ValueError("Local test job_id must be a UUID.")
    date = str(event.get("date") or datetime.now(timezone.utc).date().isoformat())
    datetime.strptime(date, "%Y-%m-%d")
    return date, job_id, path.name, path


def _download_input(bucket: str, key: str, destination: Path, extension: str) -> None:
    head = _s3().head_object(Bucket=bucket, Key=key)
    size = int(head.get("ContentLength", 0))
    if size <= 0:
        raise ValueError("The uploaded object is empty.")
    limit = MAX_ZIP_BYTES if extension == "zip" else MAX_SINGLE_IMAGE_BYTES
    if size > limit:
        raise ValueError(f"The uploaded object exceeds the {limit}-byte limit.")
    _s3().download_file(bucket, key, str(destination))


def _ai_disabled_analysis(text_chunks: list[str]) -> dict[str, object]:
    categories = []
    if any(instruction_matches(str(text)) for text in text_chunks):
        categories.append("instruction_override")
    return {
        "used_vision": False,
        "categories": categories,
        "explanation": (
            "AI evaluation is disabled; this report reflects deterministic analysis only."
        ),
    }


def _image_report(
    fragment: dict[str, object],
    *,
    filename: str,
    cleaned_key: str,
    dimensions: tuple[int, int],
    evaluation: EvaluationResult | None,
) -> dict[str, object]:
    text_chunks = fragment.get("extracted_text_chunks", [])
    if not isinstance(text_chunks, list):
        text_chunks = []
    if evaluation is None:
        final_score = int(fragment["final_risk_score"])
        ai_score = 0
        verdict = str(fragment["verdict"])
        ai_analysis = _ai_disabled_analysis([str(text) for text in text_chunks])
    else:
        final_score = evaluation.final_risk_score
        ai_score = evaluation.ai_score
        verdict = evaluation.verdict
        ai_analysis = evaluation.as_ai_analysis()

    return {
        "filename": filename,
        "format": str(fragment["format"]),
        "dimensions": [int(dimensions[0]), int(dimensions[1])],
        "final_risk_score": final_score,
        "deterministic_score": int(fragment["deterministic_score"]),
        "ai_score": ai_score,
        "verdict": verdict,
        "metadata_had_entries": bool(fragment["metadata_had_entries"]),
        "pixel_threats_detected": bool(fragment["pixel_threats_detected"]),
        "triggered_layers": list(fragment["triggered_layers"]),
        "findings": list(fragment["findings"]),
        "diagnostics": list(fragment.get("diagnostics", [])),
        "ai_analysis": ai_analysis,
        "cleaned_s3_key": cleaned_key,
        "cleaned_notice": CLEANED_NOTICE,
    }


def _summarize(images: list[dict[str, object]]) -> dict[str, object]:
    verdicts = [str(image["verdict"]) for image in images]
    scores = [int(image["final_risk_score"]) for image in images]
    return {
        "total_images": len(images),
        "flagged_images": sum(verdict != "clean" for verdict in verdicts),
        "max_risk_score": max(scores, default=0),
        "highest_verdict": max(
            verdicts,
            key=lambda verdict: VERDICT_RANK[verdict],
            default="clean",
        ),
    }


def _evaluate_fragment(
    fragment: dict[str, object],
    image_path: Path,
) -> EvaluationResult:
    text_chunks = fragment.get("extracted_text_chunks", [])
    anomaly_flags = fragment.get("pixel_anomaly_flags", {})
    ocr_confidence = fragment.get("ocr_mean_confidence")
    vision_bytes = None
    if vision_required(text_chunks, anomaly_flags, ocr_confidence):
        vision_bytes = make_enhanced_crop(image_path)
    return evaluate_image(
        text_chunks=text_chunks,
        deterministic_score=int(fragment["deterministic_score"]),
        pixel_anomaly_flags=anomaly_flags,
        ocr_mean_confidence=ocr_confidence,
        vision_image_bytes=vision_bytes,
    )


def _process(
    *,
    inputs: list[Any],
    date: str,
    job_id: str,
    use_ai: bool,
    work_dir: Path,
    local_output_dir: Path | None,
    output_bucket: str | None,
) -> dict[str, object]:
    images: list[dict[str, object]] = []
    cleaned_dir = work_dir / "cleaned"
    cleaned_dir.mkdir(parents=True, exist_ok=True)

    for item in inputs:
        fragment = scan_image(item.path)
        image_format = str(fragment["format"])
        cleaned_name = _cleaned_name(item.index, item.original_name, image_format)
        if local_output_dir is not None:
            destination = local_output_dir / "cleaned" / cleaned_name
            destination.parent.mkdir(parents=True, exist_ok=True)
        else:
            destination = cleaned_dir / cleaned_name
        cleaned = clean_image(item.path, destination)

        if local_output_dir is not None:
            cleaned_key = str(destination)
        else:
            if not output_bucket:
                raise ValueError("No output bucket configured.")
            cleaned_key = (
                f"results/{date}/{job_id}/cleaned/{cleaned_name}"
            )
            _s3().upload_file(
                str(destination),
                output_bucket,
                cleaned_key,
                ExtraArgs={
                    "ContentType": "image/jpeg" if image_format == "JPEG" else "image/png"
                },
            )

        evaluation = _evaluate_fragment(fragment, item.path) if use_ai else None
        images.append(
            _image_report(
                fragment,
                filename=item.original_name,
                cleaned_key=cleaned_key,
                dimensions=cleaned.dimensions,
                evaluation=evaluation,
            )
        )

    return {
        "status": "completed",
        "job_id": job_id,
        "date": date,
        "input_filename": Path(inputs[0].original_name).name if inputs else "",
        "processed_at": datetime.now(timezone.utc)
        .replace(microsecond=0)
        .isoformat()
        .replace("+00:00", "Z"),
        "summary": _summarize(images),
        "images": images,
    }


def _write_local_result(output_dir: Path, payload: Mapping[str, Any], *, error: bool) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    name = "error.json" if error else "result.json"
    (output_dir / name).write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def _put_result(bucket: str, key: str, payload: Mapping[str, Any]) -> None:
    _s3().put_object(
        Bucket=bucket,
        Key=key,
        Body=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        ContentType="application/json",
    )


def handler(event: dict[str, Any], context: Any) -> dict[str, object]:
    """Lambda entrypoint for SQS-wrapped S3 events, with an opt-in local test mode."""
    date = datetime.now(timezone.utc).date().isoformat()
    job_id = str(uuid.uuid4())
    bucket: str | None = None
    input_key: str | None = None
    input_path: Path | None = None
    input_filename = ""
    local_output_dir: Path | None = None
    use_ai = False
    work_dir = Path(f"/tmp/{job_id}")

    try:
        if _local_test_enabled() and isinstance(event, Mapping) and event.get("local_path"):
            local_output_dir = Path(
                os.environ.get("LOCAL_OUTPUT_DIR", "/tmp/vps-local-output")
            )
            date, job_id, input_filename, input_path = _local_input(event)
            use_ai = event.get("use_ai") is True
            work_dir = Path(f"/tmp/{job_id}")
        else:
            objects = list(_iter_s3_objects(event))
            if len(objects) != 1:
                raise ValueError(f"Expected exactly one S3 object, got {len(objects)}.")
            bucket, input_key, date, job_id, extension = _parse_s3_object(objects[0])
            input_filename = Path(input_key).name
            input_path = Path(f"/tmp/{job_id}/input.{extension}")
            use_ai = os.environ.get("ENABLE_BEDROCK", "0") == "1"
            work_dir = Path(f"/tmp/{job_id}")

        work_dir.mkdir(parents=True, exist_ok=True)
        if bucket is not None:
            if input_path is None or input_key is None:
                raise ValueError("Missing S3 input location.")
            _download_input(
                bucket,
                input_key,
                input_path,
                Path(input_key).suffix.lstrip("."),
            )
        if input_path is None:
            raise ValueError("No input image was provided.")

        inputs = collect_inputs(input_path, work_dir / "input")
        output_bucket = os.environ.get("BUCKET_NAME") or bucket
        result = _process(
            inputs=inputs,
            date=date,
            job_id=job_id,
            use_ai=use_ai,
            work_dir=work_dir,
            local_output_dir=local_output_dir,
            output_bucket=output_bucket,
        )
        result["input_filename"] = input_filename or (
            Path(inputs[0].original_name).name if inputs else ""
        )

        if local_output_dir is not None:
            _write_local_result(local_output_dir, result, error=False)
        else:
            if not output_bucket:
                raise ValueError("BUCKET_NAME is not configured.")
            _put_result(
                output_bucket,
                f"results/{date}/{job_id}/result.json",
                result,
            )
        return {"statusCode": 200, "body": json.dumps(result, ensure_ascii=False)}
    except Exception as exc:
        error_payload = {
            "status": "failed",
            "job_id": job_id,
            "date": date,
            "error": str(exc)[:1000],
        }
        try:
            if local_output_dir is not None:
                _write_local_result(local_output_dir, error_payload, error=True)
            elif bucket:
                output_bucket = os.environ.get("BUCKET_NAME") or bucket
                _put_result(
                    output_bucket,
                    f"results/{date}/{job_id}/error.json",
                    error_payload,
                )
        except Exception:
            pass
        return {
            "statusCode": 200,
            "body": json.dumps(error_payload, ensure_ascii=False),
        }
    finally:
        remove_tree(work_dir)