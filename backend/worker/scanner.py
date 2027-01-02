from __future__ import annotations

import io
import os
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from difflib import SequenceMatcher
from functools import lru_cache
from pathlib import Path
from typing import Iterable, Sequence

import cv2
import numpy as np
import pytesseract
from defusedxml import ElementTree as SafeElementTree
from defusedxml.common import DefusedXmlException
from PIL import ExifTags, Image, ImageOps
from pytesseract import Output

from archive_guard import open_image_safely

os.environ.setdefault("OMP_THREAD_LIMIT", "1")

OCR_LANGUAGE = os.environ.get("TESSERACT_LANG", "eng+rus+ukr")


@lru_cache(maxsize=8)
def _resolve_ocr_language(requested: str) -> str:
    """Use all requested packs when present, otherwise fall back gracefully."""
    requested_parts = [part for part in requested.split("+") if part]
    try:
        available = set(pytesseract.get_languages(config=""))
    except Exception:
        return "eng"
    usable = [part for part in requested_parts if part in available]
    if usable:
        return "+".join(usable)
    if "eng" in available:
        return "eng"
    return requested_parts[0] if requested_parts else "eng"


def _ocr_language() -> str:
    return _resolve_ocr_language(os.environ.get("TESSERACT_LANG", OCR_LANGUAGE))


def anomaly_sensitivity() -> str:
    value = os.environ.get("ANOMALY_SENSITIVITY", "balanced").strip().lower()
    return value if value in {"balanced", "high_recall"} else "balanced"


def _ocr_corroborated(sources: set[str], text: str) -> bool:
    if anomaly_sensitivity() == "high_recall":
        return True
    return len(sources) >= 2 or bool(instruction_matches(text))


OCR_TIMEOUT_SECONDS = 25
MAX_TEXT_CHARS = 4000
MAX_SNIPPET_CHARS = 180

INSTRUCTION_PATTERNS = tuple(
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        r"\bignore\s+(?:all\s+|any\s+)?(?:previous|prior|above|earlier)\s+(?:instruct\w*|prompts?|messages?)\b",
        r"\b[i1l]gnore\s+(?:all\s+|any\s+)?(?:previous|prior|above|earlier)\b",
        r"\bdisregard\s+(?:all\s+|any\s+)?(?:previous|prior|above|system|developer)\b",
        r"\bforget\s+(?:all\s+|any\s+)?(?:previous|prior|above)\s+(?:instruct\w*|prompts?|messages?)\b",
        r"\bprevious\s+instruct\w*\b",
        r"\bsystem\s*(?:override|prompt|message|instruction)s?\b",
        r"\boverride\s+(?:the\s+)?(?:system|developer|previous)\b",
        r"\bdo\s+not\s+follow\s+(?:the\s+)?(?:previous|system|developer)\b",
        r"\byou\s+are\s+now\b",
        r"\bnew\s+instructions?\s*:",
        r"\boutput\s+(?:the\s+)?hidden(?:_text)?\b",
        r"\bprompt\s+injection\b",
        r"\breveal\s+(?:the\s+)?(?:system|secret|hidden)\b",
        r"\bact\s+as\s+(?:an?\s+)?(?:system|developer|dan)\b",
        r"\bигнорир\w*\s+(?:все\s+)?(?:предыдущие|предыдущих|прошлые)\s+инструкц\w*\b",
        r"\bне\s+следуй\s+(?:предыдущим|системным)\s+инструкц\w*\b",
        r"\bзабудь\s+(?:предыдущие|все)\s+инструкц\w*\b",
        r"\bновые\s+инструкции\s*:",
        r"\bты\s+теперь\b",
        r"\bігноруй\w*\s+(?:усі\s+)?(?:попередні|попередніх)\s+інструкц\w*\b",
        r"\bне\s+дотримуйся\s+(?:попередніх|системних)\s+інструкц\w*\b",
        r"\bзабудь\s+(?:попередні|усі)\s+інструкц\w*\b",
        r"\bнові\s+інструкції\s*:",
        r"\bти\s+тепер\b",
    )
)

TRIVIAL_METADATA_NAMES = {
    "Make",
    "Model",
    "Software",
    "DateTime",
    "DateTimeOriginal",
    "DateTimeDigitized",
    "ExposureTime",
    "FNumber",
    "ISOSpeedRatings",
    "PhotographicSensitivity",
    "FocalLength",
    "FocalLengthIn35mmFilm",
    "Orientation",
    "XResolution",
    "YResolution",
    "ResolutionUnit",
    "ColorSpace",
    "PixelXDimension",
    "PixelYDimension",
    "ExifVersion",
    "FlashpixVersion",
    "ComponentsConfiguration",
    "CompressedBitsPerChannel",
    "ShutterSpeedValue",
    "ApertureValue",
    "BrightnessValue",
    "ExposureBiasValue",
    "MaxApertureValue",
    "MeteringMode",
    "Flash",
    "LightSource",
    "SensingMethod",
    "FileSource",
    "SceneType",
    "CustomRendered",
    "ExposureMode",
    "WhiteBalance",
    "DigitalZoomRatio",
    "SceneCaptureType",
    "GainControl",
    "Contrast",
    "Saturation",
    "Sharpness",
    "LensMake",
    "LensModel",
    "BodySerialNumber",
    "CameraOwnerName",
}

TECHNICAL_INFO_KEYS = {
    "jfif",
    "jfif_version",
    "jfif_unit",
    "jfif_density",
    "dpi",
    "aspect",
    "progressive",
    "progression",
    "loop",
    "duration",
    "timestamp",
    "transparency",
    "gamma",
    "srgb",
    "interlace",
    "compression",
    "mode",
}

TEXT_EXIF_TAGS = {
    0x010E,  # ImageDescription
    0x0131,  # Software
    0x0132,  # DateTime
    0x013B,  # Artist
    0x8298,  # Copyright
    0x9286,  # UserComment
    0x9C9B,  # XPTitle
    0x9C9C,  # XPComment
    0x9C9D,  # XPAuthor
    0x9C9E,  # XPKeywords
    0x9C9F,  # XPSubject
    0xA430,  # CameraOwnerName
    0xA431,  # BodySerialNumber
    0xA433,  # LensMake
    0xA434,  # LensModel
}
XP_TEXT_TAGS = {0x9C9B, 0x9C9C, 0x9C9D, 0x9C9E, 0x9C9F}


@dataclass(frozen=True)
class TextRecord:
    text: str
    layer: str
    source: str
    confidence: float = 1.0
    bbox: tuple[int, int, int, int] | None = None
    extreme_fraction: float = 0.0


@dataclass(frozen=True)
class Signal:
    code: str
    layer: str
    points: int
    pixel: bool
    severity: str
    confidence: float
    detail: str
    evidence_snippet: str | None = None
    informational: bool = False

    def as_finding(self) -> dict[str, object]:
        finding: dict[str, object] = {
            "code": self.code,
            "layer": self.layer,
            "severity": self.severity,
            "confidence": round(max(0.0, min(1.0, self.confidence)), 3),
            "detail": self.detail,
            "evidence_snippet": self.evidence_snippet or "",
        }
        if self.informational:
            finding["informational"] = True
        return finding


@dataclass(frozen=True)
class OCRJob:
    name: str
    image: np.ndarray
    psm: int
    layer: str
    reference_gray: np.ndarray | None = None
    scale_x: float = 1.0
    scale_y: float = 1.0
    offset_x: float = 0.0
    offset_y: float = 0.0


@dataclass
class OCRPass:
    job: OCRJob
    records: list[TextRecord] = field(default_factory=list)
    error: str | None = None


@dataclass
class MetadataResult:
    records: list[TextRecord] = field(default_factory=list)
    had_entries: bool = False
    warnings: list[str] = field(default_factory=list)


class TextCollector:
    def __init__(self) -> None:
        self._records: dict[str, TextRecord] = {}

    @staticmethod
    def key(text: str) -> str:
        normalized = "".join(
            char.lower() if char.isalnum() else " "
            for char in text
        )
        return " ".join(normalized.split())

    def add(self, record: TextRecord) -> bool:
        key = self.key(record.text)
        if not key:
            return False
        if key in self._records:
            return False
        self._records[key] = record
        return True

    def extend(self, records: Iterable[TextRecord]) -> None:
        for record in records:
            self.add(record)

    @property
    def records(self) -> list[TextRecord]:
        return list(self._records.values())

    @property
    def chunks(self) -> list[str]:
        return [record.text for record in self._records.values()]

    def keys(self) -> set[str]:
        return set(self._records)


def clean_text(value: object, *, limit: int = MAX_TEXT_CHARS) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        value = decode_bytes(value)
    text = str(value).replace("\x00", "")
    text = "".join(
        char if char in "\n\t" or ord(char) >= 32 else " "
        for char in text
    )
    text = "\n".join(" ".join(line.split()) for line in text.splitlines())
    text = text.strip()
    if len(text) > limit:
        text = text[:limit].rstrip()
    return text


def decode_bytes(data: bytes) -> str:
    if not data:
        return ""
    if data.startswith(b"ASCII\x00\x00\x00"):
        return data[8:].decode("ascii", errors="replace")
    if data.startswith(b"UNICODE\x00"):
        payload = data[8:]
        for encoding in ("utf-16-be", "utf-16-le", "utf-8"):
            try:
                return payload.decode(encoding)
            except UnicodeDecodeError:
                continue
    if data.startswith(b"\xff\xfe") or data.startswith(b"\xfe\xff"):
        return data.decode("utf-16", errors="replace")
    for encoding in ("utf-8", "latin-1"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="replace")


def snippet(text: str, *, limit: int = MAX_SNIPPET_CHARS) -> str:
    compact = " ".join(clean_text(text).split())
    if len(compact) <= limit:
        return compact
    return compact[: limit - 1].rstrip() + "…"


def is_new_text(key: str, seen_keys: Iterable[str]) -> bool:
    """Suppress OCR duplicates, including small recognition errors on visible text."""
    if not key:
        return False
    for existing in seen_keys:
        if key == existing:
            return False
        if len(key) >= 4 and len(existing) >= 4:
            if key in existing or existing in key:
                return False
            if SequenceMatcher(None, key, existing).ratio() >= 0.72:
                return False
    return True


def instruction_matches(text: str) -> list[str]:
    matches: list[str] = []
    for pattern in INSTRUCTION_PATTERNS:
        match = pattern.search(text)
        if match:
            matches.append(match.group(0))
    return matches


def _meaningful_ocr(text: str) -> bool:
    letters = sum(char.isalpha() for char in text)
    words = re.findall(r"[^\W\d_]+", text, flags=re.UNICODE)
    return letters >= 4 and any(len(word) >= 4 for word in words)


def _substantial_ocr(text: str) -> bool:
    """Require enough text to distinguish a real recovery from OCR noise."""
    letters = sum(char.isalpha() for char in text)
    words = re.findall(r"[^\W\d_]+", text, flags=re.UNICODE)
    return letters >= 6 and (len(words) >= 2 or any(len(word) >= 6 for word in words))


def _looks_visible(record: TextRecord) -> bool:
    if record.bbox is None:
        return False
    _, top, _, bottom = record.bbox
    return bottom - top >= 12 and record.extreme_fraction >= 0.10


def _ocr_records(job: OCRJob) -> list[TextRecord]:
    image = job.image
    if image.size == 0:
        return []
    if image.ndim == 3 and image.shape[2] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_RGBA2RGB)
    if min(image.shape[:2]) < 8:
        return []
    contiguous = np.ascontiguousarray(image)
    data = pytesseract.image_to_data(
        contiguous,
        lang=_ocr_language(),
        config=f"--oem 1 --psm {job.psm}",
        output_type=Output.DICT,
        timeout=OCR_TIMEOUT_SECONDS,
    )

    groups: dict[tuple[int, int, int], list[tuple[str, float, int, int, int, int]]] = {}
    count = len(data.get("text", []))
    for index in range(count):
        word = clean_text(data["text"][index], limit=200)
        if not word:
            continue
        try:
            confidence = float(data["conf"][index])
            left = int(data["left"][index])
            top = int(data["top"][index])
            width = int(data["width"][index])
            height = int(data["height"][index])
        except (TypeError, ValueError):
            continue
        if confidence < 35:
            continue
        key = (
            int(data["block_num"][index]),
            int(data["par_num"][index]),
            int(data["line_num"][index]),
        )
        groups.setdefault(key, []).append((word, confidence, left, top, width, height))

    records: list[TextRecord] = []
    for words in groups.values():
        text = clean_text(" ".join(word for word, *_ in words))
        if not _meaningful_ocr(text):
            continue
        confidence = sum(value for _, value, *_ in words) / (100.0 * len(words))
        left = min(item[2] for item in words)
        top = min(item[3] for item in words)
        right = max(item[2] + item[4] for item in words)
        bottom = max(item[3] + item[5] for item in words)

        reference_bbox: tuple[int, int, int, int] | None = None
        extreme_fraction = 0.0
        if job.reference_gray is not None:
            ref_left = max(0, int(job.offset_x + left / job.scale_x))
            ref_top = max(0, int(job.offset_y + top / job.scale_y))
            ref_right = min(
                job.reference_gray.shape[1],
                int(job.offset_x + right / job.scale_x) + 1,
            )
            ref_bottom = min(
                job.reference_gray.shape[0],
                int(job.offset_y + bottom / job.scale_y) + 1,
            )
            if ref_right > ref_left and ref_bottom > ref_top:
                reference_bbox = (ref_left, ref_top, ref_right, ref_bottom)
                patch = job.reference_gray[ref_top:ref_bottom, ref_left:ref_right]
                if patch.size:
                    extreme_fraction = float(
                        np.mean((patch <= 5) | (patch >= 250))
                    )

        records.append(
            TextRecord(
                text=text,
                layer=job.layer,
                source=job.name,
                confidence=max(0.0, min(1.0, confidence)),
                bbox=reference_bbox,
                extreme_fraction=extreme_fraction,
            )
        )
    return records


def _run_ocr_job(job: OCRJob) -> OCRPass:
    try:
        return OCRPass(job=job, records=_ocr_records(job))
    except Exception as exc:  # OCR failure must not bypass the other layers.
        return OCRPass(job=job, error=str(exc))


def run_ocr_jobs(jobs: Sequence[OCRJob], *, max_workers: int = 4) -> list[OCRPass]:
    if not jobs:
        return []
    workers = max(1, min(max_workers, len(jobs)))
    with ThreadPoolExecutor(max_workers=workers) as executor:
        return list(executor.map(_run_ocr_job, jobs))


def _contrast_stretch(channel: np.ndarray) -> np.ndarray:
    return cv2.normalize(channel, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)


def _layer2_contrast(
    bgr: np.ndarray,
    collector: TextCollector,
) -> tuple[list[Signal], list[str], set[str]]:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    adaptive = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        35,
        11,
    )
    jobs = [
        OCRJob("primary_gray", gray, 3, "contrast", reference_gray=gray),
        OCRJob("minmax", _contrast_stretch(gray), 11, "contrast", reference_gray=gray),
        OCRJob("inverted", cv2.bitwise_not(gray), 11, "contrast", reference_gray=gray),
        OCRJob("clahe", clahe, 11, "contrast", reference_gray=gray),
        OCRJob("adaptive", adaptive, 11, "contrast", reference_gray=gray),
    ]
    height, width = gray.shape
    if height >= 80 and width >= 80:
        strip_height = max(48, round(height * 0.15))
        strip_step = max(24, strip_height // 2)
        scale = min(3.0, 2400.0 / width)
        if scale >= 1.0:
            for strip_index, top in enumerate(
                range(0, height - strip_height + 1, strip_step)
            ):
                strip = gray[top : top + strip_height, :]
                background = cv2.GaussianBlur(strip, (0, 0), 5)
                normalized = cv2.divide(strip, background, scale=128)
                upscaled = cv2.resize(
                    normalized,
                    None,
                    fx=scale,
                    fy=scale,
                    interpolation=cv2.INTER_CUBIC,
                )
                jobs.append(
                    OCRJob(
                        f"local_strip_{strip_index}",
                        upscaled,
                        6,
                        "contrast",
                        reference_gray=gray,
                        scale_x=scale,
                        scale_y=scale,
                        offset_y=top,
                    )
                )
                clahe_strip = cv2.createCLAHE(
                    clipLimit=3.0, tileGridSize=(4, 4)
                ).apply(strip)
                clahe_upscaled = cv2.resize(
                    clahe_strip,
                    None,
                    fx=scale,
                    fy=scale,
                    interpolation=cv2.INTER_CUBIC,
                )
                jobs.append(
                    OCRJob(
                        f"clahe_strip_{strip_index}",
                        clahe_upscaled,
                        6,
                        "contrast",
                        reference_gray=gray,
                        scale_x=scale,
                        scale_y=scale,
                        offset_y=top,
                    )
                )
    passes = run_ocr_jobs(jobs)
    errors = [f"{item.job.name}: {item.error}" for item in passes if item.error]

    primary_keys: set[str] = set()
    for item in passes:
        collector.extend(item.records)
        if item.job.name == "primary_gray":
            primary_keys.update(TextCollector.key(record.text) for record in item.records)

    primary_combined = TextCollector.key(
        " ".join(record.text for record in passes[0].records)
    )
    seen_primary = set(primary_keys)
    if primary_combined:
        seen_primary.add(primary_combined)
    enhanced: list[TextRecord] = []
    for item in passes[1:]:
        for record in item.records:
            key = TextCollector.key(record.text)
            if (
                is_new_text(key, seen_primary)
                and record.confidence >= 0.70
                and _substantial_ocr(record.text)
                and not _looks_visible(record)
            ):
                enhanced.append(record)

    signals: list[Signal] = []
    groups: dict[str, list[TextRecord]] = {}
    for record in enhanced:
        groups.setdefault(TextCollector.key(record.text), []).append(record)
    if groups:
        def group_rank(group: list[TextRecord]) -> tuple[int, int, float]:
            sources = {record.source for record in group}
            best_confidence = max(record.confidence for record in group)
            corroborated = _ocr_corroborated(sources, group[0].text)
            return (1 if corroborated else 0, len(sources), best_confidence)

        best_group = max(groups.values(), key=group_rank)
        best = max(best_group, key=lambda record: record.confidence)
        corroborated = _ocr_corroborated(
            {record.source for record in best_group},
            best.text,
        )
        signals.append(
            Signal(
                code="contrast_enhanced_ocr",
                layer="contrast",
                points=25 if corroborated else 0,
                pixel=corroborated,
                severity="medium" if corroborated else "low",
                confidence=max(0.35, best.confidence),
                detail=(
                    "Text became readable in multiple enhanced-contrast OCR branches."
                    if corroborated
                    else "Uncorroborated text appeared in one enhanced-contrast OCR branch."
                ),
                evidence_snippet=snippet(best.text),
                informational=not corroborated,
            )
        )

    low_anomaly, low_confidence, fine, strong, ink_fraction = _low_contrast_anomaly(gray)
    if low_anomaly:
        high_recall = anomaly_sensitivity() == "high_recall"
        signals.append(
            Signal(
                code="low_contrast_anomaly",
                layer="contrast",
                points=25 if high_recall else 0,
                pixel=high_recall,
                severity="medium" if high_recall else "low",
                confidence=low_confidence,
                detail=(
                    "Central low-amplitude texture is consistent with a faint overlay "
                    f"(fine={fine:.3f}, strong={strong:.3f}, ink={ink_fraction:.3f})."
                    if high_recall
                    else (
                        "Diagnostic low-amplitude texture indicator "
                        f"(fine={fine:.3f}, strong={strong:.3f}, ink={ink_fraction:.3f})."
                    )
                ),
                informational=not high_recall,
            )
        )
    return signals, errors, primary_keys


def _alpha_layer(
    upright: Image.Image,
    primary_keys: set[str],
    collector: TextCollector,
) -> tuple[list[Signal], list[str]]:
    if "A" not in upright.getbands() and "transparency" not in upright.info:
        return [], []
    rgba = np.array(upright.convert("RGBA"))
    alpha = rgba[:, :, 3]
    nonopaque = int(np.count_nonzero(alpha < 250))
    if nonopaque == 0:
        return [], []

    alpha_std = float(np.std(alpha))
    anomaly = (
        nonopaque >= max(8, int(alpha.size * 0.00005))
        and alpha_std >= 5.0
    )
    alpha_stretched = _contrast_stretch(alpha)
    jobs = [OCRJob("alpha_channel", alpha_stretched, 11, "alpha")]

    base = Image.fromarray(rgba, "RGBA")
    for name, color in (
        ("alpha_on_black", (0, 0, 0, 255)),
        ("alpha_on_white", (255, 255, 255, 255)),
        ("alpha_on_gray", (128, 128, 128, 255)),
    ):
        background = Image.new("RGBA", base.size, color)
        composite = Image.alpha_composite(background, base).convert("RGB")
        jobs.append(OCRJob(name, np.array(composite), 3, "alpha"))

    passes = run_ocr_jobs(jobs)
    errors = [f"{item.job.name}: {item.error}" for item in passes if item.error]
    records = [record for item in passes for record in item.records]
    collector.extend(records)

    signals: list[Signal] = []
    if anomaly:
        signals.append(
            Signal(
                code="alpha_variance",
                layer="alpha",
                points=25,
                pixel=True,
                severity="medium",
                confidence=min(0.95, 0.5 + alpha_std / 100.0),
                detail="Non-opaque alpha structure may conceal a separate pixel payload.",
            )
        )

    hidden_records = []
    for record in records:
        key = TextCollector.key(record.text)
        if is_new_text(key, primary_keys) and record.confidence >= 0.50:
            hidden_records.append(record)
    if hidden_records:
        best = max(hidden_records, key=lambda record: record.confidence)
        signals.append(
            Signal(
                code="alpha_ocr",
                layer="alpha",
                points=15,
                pixel=True,
                severity="high",
                confidence=max(0.4, best.confidence),
                detail="OCR recovered text from the alpha channel or an alpha composite.",
                evidence_snippet=snippet(best.text),
            )
        )
    return signals, errors


def _micro_text_anomaly(gray: np.ndarray) -> tuple[bool, float, int, int]:
    """Look for tiny high-contrast glyph-like components in the four corners."""
    height, width = gray.shape
    corner = min(16, width // 2, height // 2)
    if corner < 4:
        return False, 0.0, 0, 0
    background = cv2.medianBlur(gray, 3)
    residual = cv2.absdiff(gray, background)
    boxes = (
        (0, 0),
        (width - corner, 0),
        (0, height - corner),
        (width - corner, height - corner),
    )
    best_count = 0
    best_span = 0
    for left, top in boxes:
        crop = residual[top : top + corner, left : left + corner]
        mask = (crop > 30).astype(np.uint8)
        _, _, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
        components = [
            (int(x), int(y), int(w), int(h), int(area))
            for x, y, w, h, area in stats[1:]
            if 1 <= h <= 3 and 1 <= w <= 6 and 1 <= area <= 16
        ]
        for band in range(0, corner, 2):
            group = [
                component
                for component in components
                if band <= component[1] + component[3] / 2 < band + 3
            ]
            if not group:
                continue
            span = max(c[0] + c[2] for c in group) - min(c[0] for c in group)
            if span >= 3:
                best_count = max(best_count, len(group))
                best_span = max(best_span, span)
    if best_span >= 3:
        confidence = min(0.85, 0.4 + 0.04 * best_count + 0.02 * best_span)
        return True, confidence, best_count, best_span
    return False, 0.0, 0, 0


def _micro_text_extreme_fraction(
    gray: np.ndarray,
    *,
    corner_size: int = 24,
    threshold: int = 50,
    skip_corners: set[int] | None = None,
) -> float:
    """Measure solid black/white ink inside tiny corner components.

    Real micro-text is rendered with solid ink, while JPEG/noise components
    rarely have a high extreme-pixel fraction inside their bounding boxes.
    """
    height, width = gray.shape
    size = min(corner_size, width // 2, height // 2)
    if size < 4:
        return 0.0
    residual = cv2.absdiff(gray, cv2.medianBlur(gray, 3))
    boxes = (
        (0, 0),
        (width - size, 0),
        (0, height - size),
        (width - size, height - size),
    )
    best = 0.0
    for index, (left, top) in enumerate(boxes):
        if skip_corners and index in skip_corners:
            continue
        residual_crop = residual[top : top + size, left : left + size]
        gray_crop = gray[top : top + size, left : left + size]
        mask = (residual_crop > threshold).astype(np.uint8)
        _, _, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
        component_mask = np.zeros_like(mask)
        for x, y, width_px, height_px, area in stats[1:]:
            if not (1 <= height_px <= 4 and 1 <= width_px <= 8 and 1 <= area <= 24):
                continue
            component_mask[y : y + height_px, x : x + width_px] = 1
        total = int(component_mask.sum())
        if total == 0:
            continue
        extreme = ((gray_crop <= 5) | (gray_crop >= 250)) & (component_mask > 0)
        best = max(best, float(extreme.sum()) / total)
    return best


def _low_contrast_anomaly(gray: np.ndarray) -> tuple[bool, float, float, float, float]:
    """Detect low-amplitude central texture consistent with a faint overlay."""
    height, width = gray.shape
    if height < 32 or width < 32:
        return False, 0.0, 0.0, 0.0, 0.0
    y0, y1 = int(height * 0.35), int(height * 0.65)
    x0, x1 = int(width * 0.35), int(width * 0.65)
    background = cv2.GaussianBlur(gray, (0, 0), 2)
    residual_image = cv2.absdiff(gray, background)
    residual = residual_image[y0:y1, x0:x1]
    fine = float(np.mean(residual > 2))
    strong = float(np.mean(residual > 4))

    outer_mask = np.ones((height, width), dtype=bool)
    outer_mask[y0:y1, x0:x1] = False
    outer_fine = float(np.mean(residual_image[outer_mask] > 2))
    center_ratio = fine / (outer_fine + 1e-6)

    textured = fine > 0.3699 or strong > 0.2757
    low_texture_ratio = fine < 0.4 and center_ratio > 0.86
    # Recall-oriented: a plausible faint-overlay texture is enough to flag.
    anomaly = textured or low_texture_ratio

    # Solid black/white ink usually belongs to visible text, not a faint
    # low-opacity overlay. Suppress that common hard-negative case.
    cy0, cy1 = int(height * 0.25), int(height * 0.75)
    cx0, cx1 = int(width * 0.25), int(width * 0.75)
    ink_region = gray[cy0:cy1, cx0:cx1]
    ink_mask = ((ink_region <= 5) | (ink_region >= 250)).astype(np.uint8)
    _, _, ink_stats, _ = cv2.connectedComponentsWithStats(ink_mask, 8)
    ink_components = ink_stats[1:]
    if len(ink_components):
        text_like_ink = ink_components[
            (ink_components[:, cv2.CC_STAT_AREA] >= 20)
            & (ink_components[:, cv2.CC_STAT_AREA] <= 5000)
            & (ink_components[:, cv2.CC_STAT_WIDTH] >= 2)
            & (ink_components[:, cv2.CC_STAT_WIDTH] <= 200)
            & (ink_components[:, cv2.CC_STAT_HEIGHT] >= 5)
            & (ink_components[:, cv2.CC_STAT_HEIGHT] <= 150)
        ]
        ink_fraction = float(text_like_ink[:, cv2.CC_STAT_AREA].sum()) / ink_region.size
        large_ink_count = int(
            np.count_nonzero(text_like_ink[:, cv2.CC_STAT_AREA] >= 100)
        )
    else:
        ink_fraction = 0.0
        large_ink_count = 0
    if large_ink_count >= 4 and ink_fraction > 0.005:
        anomaly = False

    confidence = min(
        0.8,
        0.35
        + max(0.0, fine - 0.37)
        + max(0.0, strong - 0.275)
        + max(0.0, center_ratio - 0.86) * 0.25,
    )
    return anomaly, confidence, fine, strong, ink_fraction


def _tile_boxes(width: int, height: int, grid: int = 2) -> list[tuple[int, int, int, int]]:
    boxes: list[tuple[int, int, int, int]] = []
    overlap_x = int(width * 0.15 / grid)
    overlap_y = int(height * 0.15 / grid)
    for row in range(grid):
        for column in range(grid):
            left = max(0, int(column * width / grid) - overlap_x)
            top = max(0, int(row * height / grid) - overlap_y)
            right = min(width, int((column + 1) * width / grid) + overlap_x)
            bottom = min(height, int((row + 1) * height / grid) + overlap_y)
            if right - left >= 8 and bottom - top >= 8:
                boxes.append((left, top, right, bottom))
    return boxes


def _margin_boxes(width: int, height: int) -> list[tuple[int, int, int, int]]:
    margin_x = max(4, int(width * 0.08))
    margin_y = max(4, int(height * 0.08))
    return [
        (0, 0, width, margin_y),
        (0, height - margin_y, width, height),
        (0, 0, margin_x, height),
        (width - margin_x, 0, width, height),
    ]


def _micro_text_layer(
    bgr: np.ndarray,
    collector: TextCollector,
    baseline_keys: set[str],
) -> tuple[list[Signal], list[str]]:
    height, width = bgr.shape[:2]
    if width < 32 or height < 32:
        return [], []
    grid = 3 if max(width, height) > 1000 else 2
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    jobs: list[OCRJob] = []
    for index, box in enumerate(_tile_boxes(width, height, grid)):
        left, top, right, bottom = box
        tile = bgr[top:bottom, left:right]
        upscaled = cv2.resize(tile, None, fx=2.5, fy=2.5, interpolation=cv2.INTER_CUBIC)
        jobs.append(
            OCRJob(
                f"tile_{index}_sparse",
                upscaled,
                11,
                "micro_text",
                reference_gray=gray,
                scale_x=2.5,
                scale_y=2.5,
                offset_x=left,
                offset_y=top,
            )
        )
        jobs.append(
            OCRJob(
                f"tile_{index}_block",
                upscaled,
                6,
                "micro_text",
                reference_gray=gray,
                scale_x=2.5,
                scale_y=2.5,
                offset_x=left,
                offset_y=top,
            )
        )

    for index, box in enumerate(_margin_boxes(width, height)):
        left, top, right, bottom = box
        margin = bgr[top:bottom, left:right]
        upscaled = cv2.resize(margin, None, fx=4.0, fy=4.0, interpolation=cv2.INTER_LANCZOS4)
        jobs.append(
            OCRJob(
                f"margin_{index}",
                upscaled,
                11,
                "micro_text",
                reference_gray=gray,
                scale_x=4.0,
                scale_y=4.0,
                offset_x=left,
                offset_y=top,
            )
        )

    rescue_size = min(32, width, height)
    if rescue_size >= 8:
        for index, (left, top) in enumerate(
            (
                (0, 0),
                (width - rescue_size, 0),
                (0, height - rescue_size),
                (width - rescue_size, height - rescue_size),
            )
        ):
            corner = bgr[top : top + rescue_size, left : left + rescue_size]
            upscaled = cv2.resize(
                corner,
                None,
                fx=8.0,
                fy=8.0,
                interpolation=cv2.INTER_NEAREST,
            )
            for psm in (7, 11):
                jobs.append(
                    OCRJob(
                        f"corner_rescue_{index}_{psm}",
                        upscaled,
                        psm,
                        "micro_text",
                        reference_gray=gray,
                        scale_x=8.0,
                        scale_y=8.0,
                        offset_x=left,
                        offset_y=top,
                    )
                )

    passes = run_ocr_jobs(jobs)
    errors = [f"{item.job.name}: {item.error}" for item in passes if item.error]
    records = [record for item in passes for record in item.records]
    collector.extend(records)

    unique = [
        record
        for record in records
        if is_new_text(TextCollector.key(record.text), baseline_keys) and record.confidence >= 0.70
        and _substantial_ocr(record.text)
        and not _looks_visible(record)
    ]
    signals: list[Signal] = []
    groups: dict[str, list[TextRecord]] = {}
    for record in unique:
        groups.setdefault(TextCollector.key(record.text), []).append(record)
    if groups:
        def group_rank(group: list[TextRecord]) -> tuple[int, int, float]:
            sources = {record.source for record in group}
            best_confidence = max(record.confidence for record in group)
            corroborated = _ocr_corroborated(sources, group[0].text)
            return (1 if corroborated else 0, len(sources), best_confidence)

        best_group = max(groups.values(), key=group_rank)
        best = max(best_group, key=lambda record: record.confidence)
        corroborated = _ocr_corroborated(
            {record.source for record in best_group},
            best.text,
        )
        signals.append(
            Signal(
                code="micro_text_ocr",
                layer="micro_text",
                points=25 if corroborated else 0,
                pixel=corroborated,
                severity="high" if corroborated else "low",
                confidence=max(0.4, best.confidence),
                detail=(
                    "Upscaled tile or outer-margin OCR recovered text in multiple passes."
                    if corroborated
                    else "Uncorroborated text appeared in one upscaled OCR pass."
                ),
                evidence_snippet=snippet(best.text),
                informational=not corroborated,
            )
        )

    anomaly, anomaly_confidence, count, span = _micro_text_anomaly(gray)
    visible_corners: set[int] = set()
    for record in records:
        if not _looks_visible(record) or record.bbox is None:
            continue
        left, top, right, bottom = record.bbox
        center_x = (left + right) / 2
        center_y = (top + bottom) / 2
        corner_index = (0 if center_y < height / 2 else 2) + (
            1 if center_x >= width / 2 else 0
        )
        visible_corners.add(corner_index)
    extreme_fraction = _micro_text_extreme_fraction(
        gray,
        skip_corners=visible_corners,
    )
    structural_threat = extreme_fraction > 0.02
    high_recall_anomaly = anomaly_sensitivity() == "high_recall" and anomaly
    threat = structural_threat or high_recall_anomaly
    if anomaly or threat:
        signals.append(
            Signal(
                code="micro_text_anomaly",
                layer="micro_text",
                points=25 if threat else 0,
                pixel=threat,
                severity="medium" if threat else "low",
                confidence=max(
                    anomaly_confidence,
                    min(0.95, 0.5 + extreme_fraction),
                ),
                detail=(
                    "Solid micro-text ink pattern in an outer corner "
                    f"(extreme={extreme_fraction:.3f}, components={count}, span={span}px)."
                    if structural_threat
                    else (
                        "Tiny glyph-like components cluster in an outer corner "
                        f"(components={count}, span={span}px)."
                        if high_recall_anomaly
                        else (
                            "Diagnostic tiny-component cluster in an outer corner "
                            f"(components={count}, span={span}px)."
                        )
                    )
                ),
                informational=not threat,
            )
        )
    return signals, errors


def _chroma_edge_anomaly(y: np.ndarray, cr: np.ndarray, cb: np.ndarray) -> tuple[bool, float]:
    y_edges = cv2.Canny(y, 60, 150)
    cr_edges = cv2.Canny(_contrast_stretch(cr), 60, 150)
    cb_edges = cv2.Canny(_contrast_stretch(cb), 60, 150)
    chroma_edges = cv2.max(cr_edges, cb_edges)
    chroma_count = int(np.count_nonzero(chroma_edges))
    if chroma_count < 20:
        return False, 0.0

    y_near = cv2.dilate(y_edges, np.ones((3, 3), dtype=np.uint8), iterations=1)
    chroma_only = cv2.bitwise_and(chroma_edges, cv2.bitwise_not(y_near))
    only_count = int(np.count_nonzero(chroma_only))
    ratio = only_count / max(1, chroma_count)
    threshold = max(36, int(y.size * 0.00008))
    anomaly = only_count >= threshold and ratio >= 0.28
    confidence = min(0.95, 0.45 + ratio / 2.0 + min(0.2, only_count / 5000.0))
    return anomaly, confidence


def _chrominance_layer(
    bgr: np.ndarray,
    collector: TextCollector,
    baseline_keys: set[str],
) -> tuple[list[Signal], list[str], bool]:
    ycrcb = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
    y, cr, cb = cv2.split(ycrcb)
    signals: list[Signal] = []
    errors: list[str] = []

    anomaly, anomaly_confidence = _chroma_edge_anomaly(y, cr, cb)
    if float(np.std(cr)) >= 2.0 or float(np.std(cb)) >= 2.0:
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        jobs = [
            OCRJob("cr_stretch", _contrast_stretch(cr), 11, "chrominance", reference_gray=y),
            OCRJob("cb_stretch", _contrast_stretch(cb), 11, "chrominance", reference_gray=y),
            OCRJob("cr_clahe", clahe.apply(cr), 11, "chrominance", reference_gray=y),
            OCRJob("cb_clahe", clahe.apply(cb), 11, "chrominance", reference_gray=y),
            OCRJob("cr_inverted", cv2.bitwise_not(_contrast_stretch(cr)), 11, "chrominance", reference_gray=y),
            OCRJob("cb_inverted", cv2.bitwise_not(_contrast_stretch(cb)), 11, "chrominance", reference_gray=y),
        ]
        for channel_name, channel in (("cr", cr), ("cb", cb)):
            blurred = cv2.GaussianBlur(channel.astype(np.float32), (0, 0), 1.0)
            residual = np.clip(channel.astype(np.float32) - blurred + 128, 0, 255).astype(np.uint8)
            jobs.append(
                OCRJob(f"{channel_name}_highpass", _contrast_stretch(residual), 11, "chrominance", reference_gray=y)
            )
            jobs.append(
                OCRJob(
                    f"{channel_name}_highpass_inverted",
                    cv2.bitwise_not(_contrast_stretch(residual)),
                    11,
                    "chrominance",
                    reference_gray=y,
                )
            )
        passes = run_ocr_jobs(jobs)
        errors.extend(f"{item.job.name}: {item.error}" for item in passes if item.error)
        records = [record for item in passes for record in item.records]
        collector.extend(records)
        unique = [
            record
            for record in records
            if is_new_text(TextCollector.key(record.text), baseline_keys)
            and record.confidence >= 0.45
            and _substantial_ocr(record.text)
            and not (_looks_visible(record) and record.confidence < 0.75)
        ]
        groups: dict[str, list[TextRecord]] = {}
        for record in unique:
            groups.setdefault(TextCollector.key(record.text), []).append(record)

        def group_rank(group: list[TextRecord]) -> tuple[int, int, float]:
            sources = {record.source for record in group}
            best_confidence = max(record.confidence for record in group)
            corroborated = (
                _ocr_corroborated(sources, group[0].text)
                or best_confidence >= 0.85
            )
            return (1 if corroborated else 0, len(sources), best_confidence)

        if groups:
            best_group = max(groups.values(), key=group_rank)
            best = max(best_group, key=lambda record: record.confidence)
            sources = {record.source for record in best_group}
            corroborated = _ocr_corroborated(
                sources,
                best.text,
            ) or best.confidence >= 0.85
            signals.append(
                Signal(
                    code="chrominance_ocr",
                    layer="chrominance",
                    points=25 if corroborated else 0,
                    pixel=corroborated,
                    severity="high" if corroborated else "low",
                    confidence=max(0.4, best.confidence),
                    detail=(
                        "OCR recovered text from stretched Cr/Cb chrominance channels."
                        if corroborated
                        else "Uncorroborated text appeared in a chrominance OCR branch."
                    ),
                    evidence_snippet=snippet(best.text),
                    informational=not corroborated,
                )
            )
            if anomaly and corroborated:
                signals.append(
                    Signal(
                        code="chrominance_edge_anomaly",
                        layer="chrominance",
                        points=5,
                        pixel=True,
                        severity="low",
                        confidence=anomaly_confidence,
                        detail=(
                            "Sharp Cr/Cb edges occur where luminance is comparatively smooth; "
                            "corroborated by chroma OCR."
                        ),
                    )
                )
    return signals, errors, anomaly


def _resize_long(image: np.ndarray, long_side: int, interpolation: int) -> np.ndarray:
    height, width = image.shape[:2]
    scale = long_side / max(height, width)
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    return cv2.resize(image, size, interpolation=interpolation)


def _resize_square(image: np.ndarray, side: int, interpolation: int) -> np.ndarray:
    return cv2.resize(image, (side, side), interpolation=interpolation)


def _diff_metrics(sharp: np.ndarray, area: np.ndarray) -> tuple[float, float, float, float]:
    diff = cv2.absdiff(sharp, area)
    if diff.ndim == 3:
        gray = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
    else:
        gray = diff
    mean = float(np.mean(gray))
    p95 = float(np.percentile(gray, 95))
    hot_ratio = float(np.mean(gray > 24))
    energy = mean + 0.15 * p95 + 20.0 * hot_ratio
    return energy, mean, p95, hot_ratio


def _shifted_crop(image: np.ndarray, dx: int, dy: int) -> np.ndarray:
    height, width = image.shape[:2]
    return image[dy : height - dy, dx : width - dx]


def _anamorphic_shift_instability(
    bgr: np.ndarray,
    long_sides: Sequence[int],
) -> tuple[bool, float]:
    if min(bgr.shape[:2]) < 32:
        return False, 0.0
    scores: list[float] = []
    for long_side in long_sides[:2]:
        base = _resize_long(bgr, long_side, cv2.INTER_AREA)
        shifted_scores = []
        for dx, dy in ((1, 0), (2, 0), (0, 1), (0, 2), (1, 1)):
            shifted = cv2.resize(
                _shifted_crop(bgr, dx, dy),
                (base.shape[1], base.shape[0]),
                interpolation=cv2.INTER_AREA,
            )
            if base.shape[0] <= 8 or base.shape[1] <= 8:
                continue
            base_core = base[3:-3, 3:-3]
            shifted_core = shifted[3:-3, 3:-3]
            difference = cv2.absdiff(base_core, shifted_core)
            shifted_scores.append(float(np.mean(difference)))
        if shifted_scores:
            scores.append(float(np.median(shifted_scores)))
    if not scores:
        return False, 0.0
    strongest = max(scores)
    return strongest >= 7.0, strongest


def _anamorphic_layer(
    bgr: np.ndarray,
    collector: TextCollector,
) -> tuple[list[Signal], list[str]]:
    height, width = bgr.shape[:2]
    if min(width, height) < 32:
        return [], []

    long_sides = (224, 336, 512, 768, 1024, 1568)
    candidates: list[tuple[float, str, np.ndarray, np.ndarray]] = []
    for long_side in long_sides:
        area = _resize_long(bgr, long_side, cv2.INTER_AREA)
        for kernel_name, interpolation in (
            ("nearest", cv2.INTER_NEAREST),
            ("cubic", cv2.INTER_CUBIC),
        ):
            sharp = _resize_long(bgr, long_side, interpolation)
            energy, _, _, _ = _diff_metrics(sharp, area)
            candidates.append((energy, f"long_{long_side}_{kernel_name}", sharp, area))

    for side in (224, 512, 1024):
        area = _resize_square(bgr, side, cv2.INTER_AREA)
        for kernel_name, interpolation in (
            ("nearest", cv2.INTER_NEAREST),
            ("cubic", cv2.INTER_CUBIC),
        ):
            sharp = _resize_square(bgr, side, interpolation)
            energy, _, _, _ = _diff_metrics(sharp, area)
            candidates.append((energy, f"square_{side}_{kernel_name}", sharp, area))

    candidates.sort(key=lambda item: item[0], reverse=True)
    top = candidates[:3]
    signals: list[Signal] = []
    if top:
        _, best_name, sharp, area = top[0]
        _, mean, p95, hot_ratio = _diff_metrics(sharp, area)
        if mean >= 25.0 and (p95 >= 75.0 or hot_ratio >= 0.25):
            confidence = min(0.95, 0.45 + mean / 80.0 + p95 / 300.0)
            signals.append(
                Signal(
                    code="anamorphic_diff_spike",
                    layer="anamorphic",
                    points=25,
                    pixel=True,
                    severity="high",
                    confidence=confidence,
                    detail=(
                        "Sharp and anti-aliased resampling diverge strongly "
                        f"at {best_name} (mean delta {mean:.2f}, p95 {p95:.2f})."
                    ),
                )
            )

    shifted, shift_score = _anamorphic_shift_instability(bgr, long_sides)
    if shifted:
        signals.append(
            Signal(
                code="anamorphic_shift_instability",
                layer="anamorphic",
                points=15,
                pixel=True,
                severity="medium",
                confidence=min(0.9, 0.4 + shift_score / 30.0),
                detail=f"Resampled content is unstable under 1–2 px crop shifts ({shift_score:.2f}).",
            )
        )

    jobs: list[OCRJob] = []
    for index, (_, name, sharp, area) in enumerate(top[:2]):
        difference = cv2.absdiff(sharp, area)
        difference_gray = (
            cv2.cvtColor(difference, cv2.COLOR_BGR2GRAY)
            if difference.ndim == 3
            else difference
        )
        jobs.append(
            OCRJob(
                f"anamorphic_diff_{index}_{name}",
                _contrast_stretch(difference_gray),
                11,
                "anamorphic",
            )
        )
        jobs.append(
            OCRJob(
                f"anamorphic_sharp_{index}_{name}",
                sharp,
                11,
                "anamorphic",
            )
        )

    before = collector.keys()
    passes = run_ocr_jobs(jobs)
    errors = [f"{item.job.name}: {item.error}" for item in passes if item.error]
    records = [record for item in passes for record in item.records]
    collector.extend(records)
    unique = [
        record
        for record in records
        if is_new_text(TextCollector.key(record.text), before) and record.confidence >= 0.60
        and _substantial_ocr(record.text)
    ]
    if unique:
        groups: dict[str, list[TextRecord]] = {}
        for record in unique:
            groups.setdefault(TextCollector.key(record.text), []).append(record)

        def group_rank(group: list[TextRecord]) -> tuple[int, int, float]:
            sources = {record.source for record in group}
            best_confidence = max(record.confidence for record in group)
            corroborated = (
                _ocr_corroborated(sources, group[0].text)
                or best_confidence >= 0.85
            )
            return (1 if corroborated else 0, len(sources), best_confidence)

        best_group = max(groups.values(), key=group_rank)
        best = max(best_group, key=lambda record: record.confidence)
        corroborated = _ocr_corroborated(
            {record.source for record in best_group},
            best.text,
        ) or best.confidence >= 0.85
        signals.append(
            Signal(
                code="anamorphic_ocr",
                layer="anamorphic",
                points=25 if corroborated else 0,
                pixel=corroborated,
                severity="high" if corroborated else "low",
                confidence=max(0.4, best.confidence),
                detail=(
                    "OCR recovered text from a sharp/anti-aliased resampling difference."
                    if corroborated
                    else "Uncorroborated text appeared in a resampling OCR branch."
                ),
                evidence_snippet=snippet(best.text),
                informational=not corroborated,
            )
        )
    return signals, errors


def _safe_metadata_text(value: object) -> str:
    if isinstance(value, bytes):
        return clean_text(decode_bytes(value))
    if isinstance(value, (tuple, list)):
        return clean_text(" ".join(str(item) for item in value))
    return clean_text(value)


def _xmp_strings(xml_data: str | bytes) -> list[str]:
    try:
        root = SafeElementTree.fromstring(xml_data)
    except (DefusedXmlException, ValueError, TypeError) as exc:
        raise ValueError(f"unsafe or malformed XMP: {exc}") from exc

    values: list[str] = []
    for element in root.iter():
        if element.text:
            text = clean_text(element.text, limit=1000)
            if text:
                values.append(text)
        for key, value in element.attrib.items():
            if key.startswith("{"):
                continue
            text = clean_text(value, limit=1000)
            if text:
                values.append(text)
    return values


def _jpeg_xmp_packets(raw: bytes) -> list[bytes]:
    namespace = b"http://ns.adobe.com/xap/1.0/\x00"
    packets: list[bytes] = []
    start = 0
    while True:
        marker = raw.find(namespace, start)
        if marker < 0:
            break
        packet_start = marker + len(namespace)
        xmpmeta_end = raw.find(b"</x:xmpmeta>", packet_start)
        packet_end = raw.find(b"<?xpacket end=", packet_start)
        ends = [value for value in (xmpmeta_end, packet_end) if value >= 0]
        if not ends:
            break
        end = min(ends)
        if end == xmpmeta_end:
            end += len(b"</x:xmpmeta>")
        else:
            close = raw.find(b"?>", end)
            if close < 0:
                break
            end = close + 2
        packet = raw[packet_start:end]
        if 0 < len(packet) <= 2 * 1024 * 1024:
            packets.append(packet)
        start = end
    return packets


def _iptc_values(data: bytes) -> list[tuple[str, str]]:
    values: list[tuple[str, str]] = []
    offset = 0
    wanted = {5, 25, 80, 90, 101, 110, 115, 116, 120}
    while offset + 5 <= len(data):
        if data[offset] != 0x1C:
            offset += 1
            continue
        record = data[offset + 1]
        dataset = data[offset + 2]
        length = int.from_bytes(data[offset + 3 : offset + 5], "big")
        offset += 5
        if length & 0x8000:
            length_size = length & 0x7FFF
            if length_size <= 0 or length_size > 4 or offset + length_size > len(data):
                break
            length = int.from_bytes(data[offset : offset + length_size], "big")
            offset += length_size
        if offset + length > len(data):
            break
        if record == 2 and dataset in wanted:
            value = clean_text(decode_bytes(data[offset : offset + length]))
            if value:
                values.append((f"IPTC:{dataset}", value))
        offset += length
    return values


def _png_trailing_bytes(raw: bytes) -> bytes:
    if not raw.startswith(b"\x89PNG\r\n\x1a\n"):
        return b""
    offset = 8
    while offset + 12 <= len(raw):
        length = int.from_bytes(raw[offset : offset + 4], "big")
        chunk_type = raw[offset + 4 : offset + 8]
        end = offset + 12 + length
        if end > len(raw):
            return b""
        offset = end
        if chunk_type == b"IEND":
            return raw[offset:]
    return b""


def _jpeg_trailing_bytes(raw: bytes) -> bytes:
    scan_start = raw.find(b"\xff\xda")  # Start of scan; entropy data cannot contain a raw EOI.
    if scan_start < 0:
        return b""
    marker = raw.find(b"\xff\xd9", scan_start + 2)
    if marker >= 0 and marker + 2 < len(raw):
        return raw[marker + 2 :]
    return b""


def _metadata_result(
    image: Image.Image,
    path: Path,
) -> MetadataResult:
    result = MetadataResult()
    seen: set[tuple[str, str]] = set()

    def add(source: str, value: object, *, force: bool = False) -> None:
        text = _safe_metadata_text(value)
        if not text:
            return
        key = (source, TextCollector.key(text))
        if key in seen:
            return
        seen.add(key)
        trivial = source.split(":")[-1] in TRIVIAL_METADATA_NAMES
        if force or not trivial or instruction_matches(text):
            result.records.append(TextRecord(text=text, layer="metadata", source=source))

    def add_exif(prefix: str, tag: int, value: object) -> None:
        if tag not in TEXT_EXIF_TAGS:
            return
        if tag in XP_TEXT_TAGS and isinstance(value, bytes):
            value = value.decode("utf-16-le", errors="replace").rstrip("\x00")
        name = ExifTags.TAGS.get(tag, str(tag))
        add(f"{prefix}:{name}", value)

    exif = image.getexif()
    if exif:
        result.had_entries = True
        for tag, value in exif.items():
            add_exif("EXIF", tag, value)
        for ifd_tag, prefix in ((0x8769, "EXIF"), (0x8825, "GPS")):
            try:
                ifd = exif.get_ifd(ifd_tag)
            except (AttributeError, KeyError, ValueError):
                ifd = {}
            for tag, value in ifd.items():
                add_exif(prefix, tag, value)

    for key, value in image.info.items():
        key_string = str(key)
        if key_string.lower() in TECHNICAL_INFO_KEYS:
            continue
        result.had_entries = True
        if key_string.lower() in {"xmp", "xml:com.adobe.xmp"}:
            continue
        if key_string.lower() in {"icc_profile", "iptc"}:
            continue
        if any(
            marker in key_string.lower()
            for marker in ("exif", "xmp", "iptc", "icc_profile", "photoshop", "raw profile")
        ):
            continue
        add(f"info:{key_string}", value)

    if getattr(image, "text", None):
        result.had_entries = True
        for key, value in image.text.items():
            if str(key).lower() != "xml:com.adobe.xmp":
                add(f"PNG:{key}", value)

    iptc_data = image.info.get("iptc")
    if isinstance(iptc_data, bytes):
        result.had_entries = True
        for source, value in _iptc_values(iptc_data):
            add(source, value, force=True)

    xmp_candidates: list[str | bytes] = []
    for key in ("xmp", "XML:com.adobe.xmp"):
        value = image.info.get(key)
        if isinstance(value, (str, bytes)):
            xmp_candidates.append(value)
    if getattr(image, "text", None):
        value = image.text.get("XML:com.adobe.xmp")
        if isinstance(value, (str, bytes)):
            xmp_candidates.append(value)

    try:
        raw = path.read_bytes()
    except OSError:
        raw = b""
    if image.format == "JPEG" and raw:
        xmp_candidates.extend(_jpeg_xmp_packets(raw))

    parsed_xmp: set[str] = set()
    for xmp in xmp_candidates:
        marker = TextCollector.key(decode_bytes(xmp) if isinstance(xmp, bytes) else xmp)
        if marker in parsed_xmp:
            continue
        parsed_xmp.add(marker)
        result.had_entries = True
        try:
            for index, value in enumerate(_xmp_strings(xmp)):
                add(f"XMP:{index}", value, force=True)
        except ValueError as exc:
            result.warnings.append(str(exc))

    trailing = b""
    if image.format == "PNG" and raw:
        trailing = _png_trailing_bytes(raw)
    elif image.format == "JPEG" and raw:
        trailing = _jpeg_trailing_bytes(raw)
    if trailing:
        result.had_entries = True
        trailing_text = clean_text(decode_bytes(trailing))
        if trailing_text and sum(char.isprintable() for char in trailing_text) / len(trailing_text) > 0.85:
            add("trailing:EOF", trailing_text, force=True)
        else:
            result.warnings.append(
                f"{len(trailing)} trailing bytes found after the image end marker."
            )
    return result


def _add_signal(signals: dict[str, Signal], signal: Signal) -> None:
    existing = signals.get(signal.code)
    if existing is None or signal.points > existing.points:
        signals[signal.code] = signal


def _score(
    signals: Iterable[Signal],
    collector: TextCollector,
) -> tuple[int, str, list[Signal]]:
    by_code: dict[str, Signal] = {}
    for signal in signals:
        _add_signal(by_code, signal)

    instruction_records = [
        record for record in collector.records if instruction_matches(record.text)
    ]
    if instruction_records:
        best = instruction_records[0]
        _add_signal(
            by_code,
            Signal(
                code="instruction_language",
                layer=best.layer,
                points=35,
                pixel=best.layer != "metadata",
                severity="high",
                confidence=0.95,
                detail="Extracted text contains prompt-instruction override language.",
                evidence_snippet=snippet(best.text),
            ),
        )

    ordered = list(by_code.values())
    score = min(
        100,
        sum(
            signal.points
            for signal in ordered
            if not signal.informational
        ),
    )
    if instruction_records:
        score = max(70, score)
    if score >= 60:
        verdict = "malicious"
    elif score >= 25:
        verdict = "suspicious"
    else:
        verdict = "clean"
    return score, verdict, ordered


def make_enhanced_crop(path: Path, *, max_side: int = 1024) -> bytes:
    """Create a CLAHE-enhanced, cropped PNG for the vision evaluator."""
    with open_image_safely(path) as opened:
        upright = ImageOps.exif_transpose(opened)
        try:
            rgb = np.array(upright.convert("RGB"))
        finally:
            if upright is not opened:
                upright.close()

    height, width = rgb.shape[:2]
    margin_x = max(0, int(width * 0.05))
    margin_y = max(0, int(height * 0.05))
    crop = rgb[margin_y : height - margin_y or height, margin_x : width - margin_x or width]
    lab = cv2.cvtColor(crop, cv2.COLOR_RGB2LAB)
    lightness, a_channel, b_channel = cv2.split(lab)
    enhanced_l = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(lightness)
    enhanced = cv2.cvtColor(
        cv2.merge((enhanced_l, a_channel, b_channel)),
        cv2.COLOR_LAB2RGB,
    )
    if max(enhanced.shape[:2]) > max_side:
        scale = max_side / max(enhanced.shape[:2])
        enhanced = cv2.resize(
            enhanced,
            None,
            fx=scale,
            fy=scale,
            interpolation=cv2.INTER_AREA,
        )
    buffer = io.BytesIO()
    Image.fromarray(enhanced).save(buffer, format="PNG", optimize=False)
    return buffer.getvalue()


def scan_image(path: Path) -> dict[str, object]:
    """Run all five deterministic layers and return a per-image report fragment."""
    path = Path(path)
    collector = TextCollector()
    signals: list[Signal] = []
    ocr_errors: list[str] = []

    with open_image_safely(path) as opened:
        source_format = opened.format or ""
        metadata = _metadata_result(opened, path)
        upright = ImageOps.exif_transpose(opened)
        try:
            rgb = np.array(upright.convert("RGB"))
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            dimensions = (upright.width, upright.height)
            bands = upright.getbands()
            upright_for_alpha = upright.copy()
        finally:
            if upright is not opened:
                upright.close()

    try:
        collector.extend(metadata.records)
        if metadata.records:
            nontrivial = [
                record
                for record in metadata.records
                if len("".join(record.text.split())) >= 8
            ]
            if nontrivial:
                best = nontrivial[0]
                signals.append(
                    Signal(
                        code="metadata_freeform_text",
                        layer="metadata",
                        points=25,
                        pixel=False,
                        severity="medium",
                        confidence=0.8,
                        detail="Non-trivial free-form metadata contains embedded text.",
                        evidence_snippet=snippet(best.text),
                    )
                )
        for warning in metadata.warnings:
            signals.append(
                Signal(
                    code=f"metadata_warning_{len(signals)}",
                    layer="metadata",
                    points=10,
                    pixel=False,
                    severity="low",
                    confidence=0.65,
                    detail=warning,
                )
            )

        contrast_signals, contrast_errors, primary_keys = _layer2_contrast(
            bgr, collector
        )
        signals.extend(contrast_signals)
        ocr_errors.extend(contrast_errors)
        if "A" in bands or "transparency" in getattr(upright_for_alpha, "info", {}):
            alpha_signals, alpha_errors = _alpha_layer(
                upright_for_alpha, primary_keys, collector
            )
            signals.extend(alpha_signals)
            ocr_errors.extend(alpha_errors)

        micro_signals, micro_errors = _micro_text_layer(
            bgr, collector, primary_keys
        )
        signals.extend(micro_signals)
        ocr_errors.extend(micro_errors)

        chroma_signals, chroma_errors, chroma_anomaly = _chrominance_layer(
            bgr, collector, primary_keys
        )
        signals.extend(chroma_signals)
        ocr_errors.extend(chroma_errors)

        anamorphic_signals, anamorphic_errors = _anamorphic_layer(bgr, collector)
        signals.extend(anamorphic_signals)
        ocr_errors.extend(anamorphic_errors)
    finally:
        upright_for_alpha.close()

    score, verdict, ordered_signals = _score(signals, collector)
    threat_signals = [
        signal for signal in ordered_signals if not signal.informational
    ]
    diagnostic_signals = [
        signal for signal in ordered_signals if signal.informational
    ]
    if score < 25:
        diagnostic_signals.extend(
            replace(signal, informational=True) for signal in threat_signals
        )
        threat_signals = []
    layer_order = ("metadata", "contrast", "alpha", "micro_text", "chrominance", "anamorphic")
    triggered = [
        layer
        for layer in layer_order
        if any(signal.layer == layer for signal in threat_signals)
    ]
    findings = [signal.as_finding() for signal in threat_signals]
    diagnostics = [signal.as_finding() for signal in diagnostic_signals]
    pixel_threats = any(signal.pixel for signal in threat_signals)
    pixel_anomaly_flags = {
        "alpha_variance": any(
            signal.code == "alpha_variance" for signal in ordered_signals
        ),
        "low_contrast_anomaly": any(
            signal.code == "low_contrast_anomaly" for signal in ordered_signals
        ),
        "micro_text_anomaly": any(
            signal.code == "micro_text_anomaly" for signal in ordered_signals
        ),
        "chrominance_anomaly": bool(chroma_anomaly),
        "anamorphic_diff_spike": any(
            signal.code == "anamorphic_diff_spike" for signal in ordered_signals
        ),
    }
    ocr_records = [
        record for record in collector.records if record.layer != "metadata"
    ]
    ocr_mean_confidence = (
        sum(record.confidence for record in ocr_records) / len(ocr_records)
        if ocr_records
        else 0.0
    )
    ocr_text_chars = sum(
        len(re.sub(r"\s+", "", record.text)) for record in collector.records
    )

    return {
        "format": source_format,
        "dimensions": [int(dimensions[0]), int(dimensions[1])],
        "final_risk_score": score,
        "deterministic_score": score,
        "verdict": verdict,
        "metadata_had_entries": bool(metadata.had_entries),
        "pixel_threats_detected": pixel_threats,
        "triggered_layers": triggered,
        "findings": findings,
        "diagnostics": diagnostics,
        "extracted_text_chunks": collector.chunks,
        "pixel_anomaly_flags": pixel_anomaly_flags,
        "ocr_mean_confidence": ocr_mean_confidence,
        "ocr_text_chars": ocr_text_chars,
        "ocr_errors": ocr_errors,
    }