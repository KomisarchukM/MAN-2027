from __future__ import annotations

import argparse
import json
import os
import re
import sys
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
WORKER_DIR = PROJECT_ROOT / "backend" / "worker"
if str(WORKER_DIR) not in sys.path:
    sys.path.insert(0, str(WORKER_DIR))

from archive_guard import collect_inputs, remove_tree  # noqa: E402
from cleaner import clean_image  # noqa: E402
from scanner import instruction_matches, make_enhanced_crop, scan_image  # noqa: E402
from ai_evaluator import (  # noqa: E402
    EvaluationResult,
    evaluate_image,
    vision_required,
)

TOP_LEVEL_FIELDS = {
    "status",
    "job_id",
    "date",
    "input_filename",
    "processed_at",
    "summary",
    "images",
}
SUMMARY_FIELDS = {"total_images", "flagged_images", "max_risk_score", "highest_verdict"}
IMAGE_FIELDS = {
    "filename",
    "format",
    "dimensions",
    "final_risk_score",
    "deterministic_score",
    "ai_score",
    "verdict",
    "metadata_had_entries",
    "pixel_threats_detected",
    "triggered_layers",
    "findings",
    "diagnostics",
    "ai_analysis",
    "cleaned_download_url",
    "cleaned_notice",
}
FINDING_FIELDS = {"layer", "severity", "confidence", "detail", "evidence_snippet"}
VERDICT_RANK = {"clean": 0, "suspicious": 1, "malicious": 2, "needs_review": 3}


def _safe_cleaned_name(index: int, original_name: str, image_format: str) -> str:
    source = Path(original_name)
    suffix = ".jpg" if image_format == "JPEG" else ".png"
    safe_stem = "".join(
        char if char.isalnum() or char in {"-", "_", "."} else "_"
        for char in source.stem
    ).strip(".")
    if not safe_stem:
        safe_stem = "image"
    return f"{index:02d}_{safe_stem[:100]}.cleaned{suffix}"


def _local_image_report(
    fragment: dict[str, object],
    *,
    filename: str,
    cleaned_path: Path,
    dimensions: tuple[int, int],
    evaluation: EvaluationResult | None = None,
) -> dict[str, object]:
    chunks = fragment.get("extracted_text_chunks", [])
    texts = chunks if isinstance(chunks, list) else []
    has_instruction = any(instruction_matches(str(text)) for text in texts)
    categories = ["instruction_override"] if has_instruction else []

    if evaluation is None:
        final_score = int(fragment["final_risk_score"])
        ai_score = 0
        verdict = str(fragment["verdict"])
        ai_analysis = {
            "used_vision": False,
            "categories": categories,
            "explanation": (
                "AI evaluation is disabled in local mode; "
                "this report reflects deterministic analysis only."
            ),
        }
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
        "cleaned_download_url": cleaned_path.resolve().as_uri(),
        "cleaned_notice": (
            "Metadata removed only. Visual/pixel anomalies remain in this file."
        ),
    }


def validate_report(report: dict[str, object]) -> None:
    """Validate the local subset of the section-9 report contract."""
    if not TOP_LEVEL_FIELDS.issubset(report):
        raise ValueError("Report is missing top-level fields.")
    if report["status"] not in {"completed", "failed"}:
        raise ValueError("Invalid report status.")
    if not isinstance(report["job_id"], str):
        raise ValueError("job_id must be a string.")
    uuid.UUID(report["job_id"])
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(report["date"])):
        raise ValueError("date must use YYYY-MM-DD.")
    if not isinstance(report["processed_at"], str):
        raise ValueError("processed_at must be a string.")

    summary = report["summary"]
    images = report["images"]
    if not isinstance(summary, dict) or not SUMMARY_FIELDS.issubset(summary):
        raise ValueError("Report summary is incomplete.")
    if not isinstance(images, list):
        raise ValueError("images must be a list.")
    if summary["total_images"] != len(images):
        raise ValueError("summary.total_images does not match images.")

    flagged = 0
    highest = "clean"
    max_score = 0
    for image in images:
        if not isinstance(image, dict) or not IMAGE_FIELDS.issubset(image):
            raise ValueError("An image report is incomplete.")
        if not isinstance(image["dimensions"], list) or len(image["dimensions"]) != 2:
            raise ValueError("Image dimensions must be [width, height].")
        if not isinstance(image["findings"], list):
            raise ValueError("findings must be a list.")
        for finding in image["findings"]:
            if not isinstance(finding, dict) or not FINDING_FIELDS.issubset(finding):
                raise ValueError("A finding is incomplete.")
        score = int(image["final_risk_score"])
        if not 0 <= score <= 100:
            raise ValueError("Risk score must be between 0 and 100.")
        max_score = max(max_score, score)
        if image["verdict"] != "clean":
            flagged += 1
        if VERDICT_RANK[str(image["verdict"])] > VERDICT_RANK[highest]:
            highest = str(image["verdict"])

    if summary["flagged_images"] != flagged:
        raise ValueError("summary.flagged_images does not match images.")
    if summary["max_risk_score"] != max_score:
        raise ValueError("summary.max_risk_score does not match images.")
    if summary["highest_verdict"] != highest:
        raise ValueError("summary.highest_verdict does not match images.")


def build_report(
    input_path: Path,
    output_dir: Path,
    *,
    use_ai: bool = False,
) -> dict[str, object]:
    input_path = Path(input_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    now = datetime.now(timezone.utc).replace(microsecond=0)
    job_id = str(uuid.uuid4())
    work_dir = Path(tempfile.mkdtemp(prefix=f"vps_{job_id}_"))
    images: list[dict[str, object]] = []

    try:
        inputs = collect_inputs(input_path, work_dir)
        for item in inputs:
            fragment = scan_image(item.path)
            cleaned_path = output_dir / _safe_cleaned_name(
                item.index,
                item.original_name,
                str(fragment["format"]),
            )
            cleaned = clean_image(item.path, cleaned_path)
            evaluation = None
            if use_ai:
                text_chunks = fragment.get("extracted_text_chunks", [])
                anomaly_flags = fragment.get("pixel_anomaly_flags", {})
                ocr_confidence = fragment.get("ocr_mean_confidence")
                vision_bytes = None
                if vision_required(text_chunks, anomaly_flags, ocr_confidence):
                    vision_bytes = make_enhanced_crop(item.path)
                evaluation = evaluate_image(
                    text_chunks=text_chunks,
                    deterministic_score=int(fragment["deterministic_score"]),
                    pixel_anomaly_flags=anomaly_flags,
                    ocr_mean_confidence=ocr_confidence,
                    vision_image_bytes=vision_bytes,
                )
            images.append(
                _local_image_report(
                    fragment,
                    filename=item.original_name,
                    cleaned_path=cleaned.path,
                    dimensions=cleaned.dimensions,
                    evaluation=evaluation,
                )
            )
    finally:
        remove_tree(work_dir)

    verdicts = [str(image["verdict"]) for image in images]
    highest = max(verdicts, key=lambda verdict: VERDICT_RANK[verdict], default="clean")
    scores = [int(image["final_risk_score"]) for image in images]
    report: dict[str, object] = {
        "status": "completed",
        "job_id": job_id,
        "date": now.date().isoformat(),
        "input_filename": input_path.name,
        "processed_at": now.isoformat().replace("+00:00", "Z"),
        "summary": {
            "total_images": len(images),
            "flagged_images": sum(verdict != "clean" for verdict in verdicts),
            "max_risk_score": max(scores, default=0),
            "highest_verdict": highest,
        },
        "images": images,
    }
    validate_report(report)
    return report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Scan an image or ZIP locally and write metadata-free copies."
    )
    parser.add_argument("input", type=Path, help="PNG, JPG, JPEG, or ZIP input")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("cleaned"),
        help="directory for cleaned images (default: ./cleaned)",
    )
    parser.add_argument(
        "--compact",
        action="store_true",
        help="print compact JSON instead of indented JSON",
    )
    parser.add_argument(
        "--ai",
        action="store_true",
        help="enable Bedrock evaluation using the configured environment",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        report = build_report(args.input, args.output_dir, use_ai=args.ai)
    except Exception as exc:
        if os.environ.get("VPS_DEBUG"):
            raise
        failure = {"status": "failed", "error": str(exc)}
        print(json.dumps(failure, ensure_ascii=False))
        return 1

    indent = None if args.compact else 2
    print(json.dumps(report, ensure_ascii=False, indent=indent))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())