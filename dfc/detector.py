"""Content-aware file Detector combining bounded sampling, magic signatures, entropy, and text analysis."""

from __future__ import annotations

import json
import os
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from dfc.detection.entropy import calculate_entropy
from dfc.detection.magic_detector import detect_magic
from dfc.detection.mime_detector import detect_mime
from dfc.detection.sampler import SamplingConfig, sample_file
from dfc.detection.text_analyzer import analyze_text

_LOG_LINE_RE = re.compile(
    r"^(?:"
    r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}"  # ISO-8601 timestamp
    r"|[A-Z][a-z]{2}\s+\d{1,2}\s+\d{2}:\d{2}:\d{2}"  # Syslog timestamp
    r"|\[?(?:TRACE|DEBUG|INFO|WARN|WARNING|ERROR|CRITICAL|FATAL)\]?(?:[\s:\]]|$)"
    r")",
    re.IGNORECASE,
)

_HIGH_ENTROPY_THRESHOLD = 7.5
_MAX_STRUCTURED_LINES = 50


@dataclass(frozen=True, slots=True)
class DetectionResult:
    """Structured file characteristics returned by :class:`Detector`.

    Fields with unavailable or inconclusive values use explicit defaults:
    ``None`` for optional categorical/boolean values (``magic_type``, ``mime_type``,
    ``utf8_valid`` on empty files, ``delimiter``), ``"none"`` or ``"unknown"`` for
    ``line_endings``, and conservative ``confidence`` scores in ``[0.0, 1.0]``.

    Note:
        ``already_compressed`` is ``True`` only when a positive compressed-format
        magic signature matches. High entropy alone never sets it to ``True``.
    """

    filename: str
    file_size: int
    magic_type: str | None
    mime_type: str | None
    detected_type: str
    content_category: str
    entropy: float
    text_ratio: float
    binary_ratio: float
    utf8_valid: bool | None
    line_endings: str
    newline_count: int
    delimiter: str | None
    already_compressed: bool
    confidence: float
    bytes_sampled: int = 0
    modified_during_read: bool = False
    warnings: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Serialize the detection result to a JSON-friendly dictionary."""
        return asdict(self)


def _is_ndjson(lines: tuple[str, ...]) -> tuple[bool, float]:
    """Check whether sampled complete lines represent newline-delimited JSON records."""
    candidates = [line.strip() for line in lines[:_MAX_STRUCTURED_LINES] if line.strip()]
    if len(candidates) < 2:
        return False, 0.0

    valid_records = 0
    for line in candidates:
        if not (
            (line.startswith("{") and line.endswith("}"))
            or (line.startswith("[") and line.endswith("]"))
        ):
            continue
        try:
            parsed = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, (dict, list)):
            valid_records += 1

    ratio = valid_records / len(candidates)
    return valid_records >= 2 and ratio >= 0.9, ratio


def _is_json_document(head: bytes, *, truncated: bool) -> tuple[bool, float]:
    """Check whether the content is a single JSON object or array document."""
    try:
        head_text = head.decode("utf-8").lstrip()
    except UnicodeDecodeError:
        return False, 0.0

    if not head_text or head_text[0] not in ("{", "["):
        return False, 0.0

    if not truncated:
        try:
            parsed = json.loads(head_text)
        except json.JSONDecodeError:
            return False, 0.0
        if isinstance(parsed, (dict, list)):
            return True, 0.96
        return False, 0.0

    # For truncated large JSON files, check structural cues conservatively.
    if head_text[0] == "{" and '":' in head_text:
        return True, 0.72
    if head_text[0] == "[" and ('":' in head_text or "{" in head_text[:256]):
        return True, 0.68
    return False, 0.0


def _is_log_content(lines: tuple[str, ...], *, mime_hint_log: bool) -> tuple[bool, float]:
    """Detect common log file patterns from sampled complete lines."""
    candidates = [line.strip() for line in lines[:_MAX_STRUCTURED_LINES] if line.strip()]
    if len(candidates) < 2:
        return False, 0.0

    matches = sum(1 for line in candidates if _LOG_LINE_RE.match(line))
    ratio = matches / len(candidates)
    if ratio >= 0.6:
        return True, round(min(0.92, 0.70 + ratio * 0.2), 2)
    if mime_hint_log and ratio >= 0.25:
        return True, round(min(0.80, 0.55 + ratio * 0.25), 2)
    return False, 0.0


class Detector:
    """Content-aware file detector using bounded sampling and layered heuristics.

    The Detector never performs compression and never selects a final codec; it
    exposes structured characteristics for consumption by the Strategy module.
    """

    def __init__(self, sampling_config: SamplingConfig | None = None) -> None:
        self._sampling_config = sampling_config or SamplingConfig()

    @property
    def sampling_config(self) -> SamplingConfig:
        """Return the active :class:`SamplingConfig`."""
        return self._sampling_config

    def detect(self, path: str | os.PathLike[str]) -> DetectionResult:
        """Inspect ``path`` using bounded sampling and return a :class:`DetectionResult`.

        Args:
            path: Path to the file to inspect.

        Returns:
            Structured :class:`DetectionResult` describing detected format and content traits.

        Raises:
            FileNotFoundError: If ``path`` does not exist.
            IsADirectoryError: If ``path`` points to a directory.
            PermissionError: If ``path`` is unreadable.
            OSError: For other filesystem errors during inspection.
        """
        target = Path(path)
        mime_result = detect_mime(target)
        sample = sample_file(target, self._sampling_config)
        warnings = list(sample.warnings)

        # Empty file: explicit deterministic defaults.
        if sample.is_empty:
            return DetectionResult(
                filename=target.name,
                file_size=0,
                magic_type=None,
                mime_type=mime_result.mime_type,
                detected_type="empty",
                content_category="unknown",
                entropy=0.0,
                text_ratio=0.0,
                binary_ratio=0.0,
                utf8_valid=None,
                line_endings="none",
                newline_count=0,
                delimiter=None,
                already_compressed=False,
                confidence=1.0,
                bytes_sampled=0,
                modified_during_read=sample.modified_during_read,
                warnings=tuple(warnings),
            )

        entropy = round(calculate_entropy(sample.combined), 4)
        magic = detect_magic(sample.head, sample.tail)
        text_info = analyze_text(
            sample.head,
            sample.middle,
            sample.tail,
            truncated=sample.truncated,
        )

        # Priority 1: Magic-byte match always overrides MIME/extension guesses.
        if magic is not None:
            confidence = magic.confidence
            if sample.modified_during_read:
                confidence = round(min(confidence, 0.50), 2)
            return DetectionResult(
                filename=target.name,
                file_size=sample.file_size,
                magic_type=magic.format_name,
                mime_type=mime_result.mime_type,
                detected_type=magic.format_name,
                content_category=magic.category_hint,
                entropy=entropy,
                text_ratio=text_info.text_ratio,
                binary_ratio=text_info.binary_ratio,
                utf8_valid=text_info.utf8_valid,
                line_endings="unknown",
                newline_count=text_info.newline_count,
                delimiter=None,
                already_compressed=magic.already_compressed,
                confidence=round(confidence, 2),
                bytes_sampled=sample.bytes_sampled,
                modified_during_read=sample.modified_during_read,
                warnings=tuple(warnings),
            )

        # Priority 2: Text and structured-text classification.
        is_text_like = text_info.binary_ratio < 0.05 and text_info.text_ratio >= 0.85
        suffix = target.suffix.lower()
        mime_type = mime_result.mime_type

        if is_text_like:
            detected_type = "text"
            content_category = "text"
            delimiter: str | None = None
            confidence = 0.82 if text_info.utf8_valid else 0.70

            is_ndjson, ndjson_ratio = (
                _is_ndjson(text_info.sample_lines) if text_info.utf8_valid else (False, 0.0)
            )
            is_json, json_conf = (
                _is_json_document(sample.head, truncated=sample.truncated)
                if not is_ndjson and text_info.utf8_valid
                else (False, 0.0)
            )

            if is_ndjson:
                detected_type = "ndjson"
                content_category = "structured_text"
                confidence = round(min(0.97, 0.75 + ndjson_ratio * 0.2), 2)
                if mime_type == "application/x-ndjson":
                    confidence = round(min(0.98, confidence + 0.02), 2)
            elif is_json:
                detected_type = "json"
                content_category = "structured_text"
                confidence = json_conf
                if sample.truncated and mime_type == "application/json":
                    confidence = round(min(0.86, confidence + 0.12), 2)
            elif text_info.delimiter is not None:
                delimiter = text_info.delimiter
                content_category = "structured_text"
                if delimiter == "\t":
                    detected_type = "tsv"
                    confidence = 0.86 if mime_type == "text/tab-separated-values" else 0.78
                elif delimiter == ",":
                    detected_type = "csv"
                    confidence = 0.88 if mime_type == "text/csv" else 0.78
                elif delimiter == ";":
                    detected_type = "csv"
                    confidence = 0.84 if mime_type == "text/csv" else 0.72
                else:
                    detected_type = "delimited_text"
                    confidence = 0.72
            else:
                is_log, log_conf = _is_log_content(
                    text_info.sample_lines,
                    mime_hint_log=(suffix == ".log"),
                )
                if is_log:
                    detected_type = "log"
                    content_category = "text"
                    confidence = log_conf
                elif mime_type and mime_type.startswith("text/"):
                    confidence = round(min(0.90, confidence + 0.05), 2)

            if sample.modified_during_read:
                confidence = round(min(confidence, 0.50), 2)

            return DetectionResult(
                filename=target.name,
                file_size=sample.file_size,
                magic_type=None,
                mime_type=mime_type,
                detected_type=detected_type,
                content_category=content_category,
                entropy=entropy,
                text_ratio=text_info.text_ratio,
                binary_ratio=text_info.binary_ratio,
                utf8_valid=text_info.utf8_valid,
                line_endings=text_info.line_endings,
                newline_count=text_info.newline_count,
                delimiter=delimiter,
                already_compressed=False,
                confidence=round(confidence, 2),
                bytes_sampled=sample.bytes_sampled,
                modified_during_read=sample.modified_during_read,
                warnings=tuple(warnings),
            )

        # Priority 3: Binary or unknown content without a magic signature.
        # Do NOT infer already_compressed from high entropy alone.
        has_nul = b"\x00" in sample.head or b"\x00" in sample.middle or b"\x00" in sample.tail
        if has_nul or text_info.binary_ratio >= 0.05 or text_info.text_ratio < 0.70:
            detected_type = "binary"
            content_category = "binary"
            confidence = 0.72
            if entropy >= _HIGH_ENTROPY_THRESHOLD:
                warnings.append("high_entropy_without_magic_signature")
                confidence = 0.60
        else:
            detected_type = "unknown"
            content_category = "unknown"
            confidence = 0.30
            warnings.append("ambiguous_content_profile")

        if sample.modified_during_read:
            confidence = round(min(confidence, 0.50), 2)

        return DetectionResult(
            filename=target.name,
            file_size=sample.file_size,
            magic_type=None,
            mime_type=mime_type,
            detected_type=detected_type,
            content_category=content_category,
            entropy=entropy,
            text_ratio=text_info.text_ratio,
            binary_ratio=text_info.binary_ratio,
            utf8_valid=text_info.utf8_valid,
            line_endings="unknown",
            newline_count=text_info.newline_count,
            delimiter=None,
            already_compressed=False,
            confidence=round(confidence, 2),
            bytes_sampled=sample.bytes_sampled,
            modified_during_read=sample.modified_during_read,
            warnings=tuple(warnings),
        )


def detect_file(
    path: str | os.PathLike[str],
    config: SamplingConfig | None = None,
) -> DetectionResult:
    """Convenience function to detect a single file's type and characteristics."""
    return Detector(sampling_config=config).detect(path)
