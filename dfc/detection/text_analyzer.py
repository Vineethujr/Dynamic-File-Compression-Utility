"""Text, encoding, line-ending, and delimiter analysis over sampled byte windows."""

from __future__ import annotations

import csv
import io
import statistics
from dataclasses import dataclass

_CANDIDATE_DELIMITERS: tuple[str, ...] = (",", "\t", ";", "|")
_WHITESPACE_BYTES = frozenset(b"\t\n\r\f\v")
_BINARY_CONTROL_BYTES = frozenset(range(0x00, 0x09)) | frozenset(range(0x0E, 0x20)) | {0x7F}
_MAX_DELIMITER_LINES = 50


@dataclass(frozen=True, slots=True)
class TextAnalysisResult:
    """Summary of textual characteristics extracted from sampled windows.

    Attributes:
        text_ratio: Fraction of printable/whitespace characters or bytes in ``[0.0, 1.0]``.
        binary_ratio: Fraction of control/NUL/non-text bytes in ``[0.0, 1.0]``.
        utf8_valid: ``True`` if valid UTF-8, ``False`` if invalid, ``None`` if empty.
        newline_count: Total logical line breaks (CRLF counts as one break).
        lf_count: Standalone LF (``\\n``) line-ending count.
        crlf_count: CRLF (``\\r\\n``) line-ending count.
        cr_count: Standalone CR (``\\r``) line-ending count.
        line_endings: One of ``"none"``, ``"LF"``, ``"CRLF"``, ``"CR"``, ``"mixed"``,
            or ``"unknown"``.
        delimiter: Likely structured delimiter (``,``, ``\\t``, ``;``, ``|``) or ``None``.
        sample_lines: Complete text lines extracted safely for downstream sniffing.
    """

    text_ratio: float
    binary_ratio: float
    utf8_valid: bool | None
    newline_count: int
    lf_count: int
    crlf_count: int
    cr_count: int
    line_endings: str
    delimiter: str | None
    sample_lines: tuple[str, ...] = ()


def _is_utf8_continuation(byte: int) -> bool:
    return (byte & 0xC0) == 0x80


def _decode_window_utf8(
    data: bytes,
    *,
    trim_start: bool,
    trim_end: bool,
) -> tuple[str | None, bool]:
    """Decode a window as UTF-8, trimming at most 3 cut boundary bytes when truncated.

    Only edges created by mid-file seeking may be trimmed; genuine start-of-file
    and end-of-file bytes are always validated strictly.
    """
    if not data:
        return "", True

    view = data
    if trim_start:
        # Skip up to 3 leading continuation bytes created by seeking mid-codepoint.
        skipped = 0
        while skipped < min(3, len(view)) and _is_utf8_continuation(view[skipped]):
            skipped += 1
        if skipped:
            view = view[skipped:]

    if trim_end and view:
        # Try stripping up to 3 trailing bytes only if they form an incomplete sequence.
        for drop in range(0, min(4, len(view) + 1)):
            candidate = view if drop == 0 else view[:-drop]
            if not candidate:
                return "", True
            try:
                decoded = candidate.decode("utf-8")
            except UnicodeDecodeError as exc:
                if drop == 0 and exc.reason == "unexpected end of data":
                    continue
                if exc.start >= len(candidate) - 3 and exc.reason in (
                    "unexpected end of data",
                    "invalid continuation byte",
                ):
                    continue
                return None, False
            else:
                # Only allow dropping trailing bytes if the dropped tail looks incomplete.
                if drop == 0:
                    return decoded, True
                tail = view[-drop:]
                lead = tail[0]
                expected_len = (
                    2
                    if 0xC2 <= lead <= 0xDF
                    else 3
                    if 0xE0 <= lead <= 0xEF
                    else 4
                    if 0xF0 <= lead <= 0xF4
                    else 0
                )
                if expected_len > drop and all(_is_utf8_continuation(b) for b in tail[1:]):
                    return decoded, True
                return None, False
        return None, False

    try:
        return view.decode("utf-8"), True
    except UnicodeDecodeError:
        return None, False


def _count_line_endings(data: bytes) -> tuple[int, int, int]:
    """Count CRLF, standalone LF, and standalone CR occurrences without double-counting."""
    crlf = data.count(b"\r\n")
    lf = data.count(b"\n") - crlf
    cr = data.count(b"\r") - crlf
    return crlf, lf, cr


def _classify_line_endings(crlf: int, lf: int, cr: int, *, is_text: bool) -> str:
    """Summarize dominant line-ending convention."""
    present = []
    if crlf > 0:
        present.append("CRLF")
    if lf > 0:
        present.append("LF")
    if cr > 0:
        present.append("CR")

    if not present:
        return "none" if is_text else "unknown"
    if len(present) > 1:
        return "mixed"
    return present[0]


def _extract_complete_lines(decoded_windows: list[tuple[str, bool, bool]]) -> tuple[str, ...]:
    """Collect complete lines from decoded windows, skipping lines split by seek cuts."""
    lines: list[str] = []
    for text, trim_start, trim_end in decoded_windows:
        if not text:
            continue
        raw_lines = text.splitlines()
        if trim_start and raw_lines:
            raw_lines = raw_lines[1:]
        if trim_end and raw_lines:
            raw_lines = raw_lines[:-1]
        for line in raw_lines:
            if line:
                lines.append(line)
    return tuple(lines)


def _looks_like_json_lines(lines: list[str]) -> bool:
    """Avoid misclassifying JSON/NDJSON commas as tabular CSV delimiters."""
    if not lines:
        return False
    json_like = sum(
        1
        for line in lines
        if (
            (stripped := line.strip()).startswith("{") and stripped.endswith("}")
        )
        or (stripped.startswith("[") and stripped.endswith("]"))
    )
    return (json_like / len(lines)) >= 0.7


def _detect_delimiter(lines: tuple[str, ...]) -> str | None:
    """Identify a consistent tabular delimiter from complete text lines."""
    sample = [line for line in lines[:_MAX_DELIMITER_LINES] if line.strip()]
    if len(sample) < 2 or _looks_like_json_lines(sample):
        return None

    best_delim: str | None = None
    best_score: tuple[float, float, float] = (0.0, 0.0, 0.0)

    for delim in _CANDIDATE_DELIMITERS:
        # Fast pre-filter: delimiter must appear on most lines.
        if sum(1 for line in sample if delim in line) < max(2, int(len(sample) * 0.75)):
            continue

        counts: list[int] = []
        valid_parse = True
        for line in sample:
            try:
                reader = csv.reader(io.StringIO(line), delimiter=delim)
                row = next(reader, [])
            except csv.Error:
                valid_parse = False
                break
            field_count = len(row)
            counts.append(max(0, field_count - 1))

        if not valid_parse or not counts:
            continue

        nonzero = [c for c in counts if c >= 1]
        if len(nonzero) < max(2, int(len(counts) * 0.8)):
            continue

        mode_count = max(set(nonzero), key=nonzero.count)
        consistency = sum(1 for c in counts if c == mode_count) / len(counts)
        if consistency < 0.75:
            continue

        stdev = statistics.pstdev(counts) if len(counts) > 1 else 0.0
        # Penalize high variance so prose with coincidental commas is rejected.
        if stdev > 0.75 and consistency < 0.9:
            continue

        # Score: higher consistency, lower relative spread, higher column count.
        score = (round(consistency, 4), round(-stdev, 4), float(mode_count))
        if score > best_score:
            best_score = score
            best_delim = delim

    return best_delim


def analyze_text(
    head: bytes,
    middle: bytes = b"",
    tail: bytes = b"",
    *,
    truncated: bool = False,
) -> TextAnalysisResult:
    """Analyze printable/binary byte ratios, UTF-8 validity, line endings, and delimiters.

    Args:
        head: Beginning window bytes.
        middle: Optional interior window bytes (from a truncated large file).
        tail: Optional trailing window bytes (from a truncated large file).
        truncated: Whether the input was only partially sampled.

    Returns:
        A :class:`TextAnalysisResult` summarizing the sampled content.
    """
    raw_windows: list[tuple[bytes, bool, bool]] = []
    if head:
        raw_windows.append((head, False, truncated))
    if middle:
        raw_windows.append((middle, True, True))
    if tail:
        raw_windows.append((tail, truncated, False))

    total_bytes = sum(len(w) for w, _, _ in raw_windows)
    if total_bytes == 0:
        return TextAnalysisResult(
            text_ratio=0.0,
            binary_ratio=0.0,
            utf8_valid=None,
            newline_count=0,
            lf_count=0,
            crlf_count=0,
            cr_count=0,
            line_endings="none",
            delimiter=None,
            sample_lines=(),
        )

    # Validate UTF-8 per window (avoiding false failures at seek boundaries).
    all_utf8 = True
    decoded_windows: list[tuple[str, bool, bool]] = []
    for window_bytes, trim_start, trim_end in raw_windows:
        decoded, ok = _decode_window_utf8(
            window_bytes,
            trim_start=trim_start,
            trim_end=trim_end,
        )
        if not ok or decoded is None:
            all_utf8 = False
        else:
            decoded_windows.append((decoded, trim_start, trim_end))

    # Binary control byte ratio (NUL + non-whitespace ASCII control chars).
    combined = b"".join(w for w, _, _ in raw_windows)
    binary_bytes = sum(1 for b in combined if b in _BINARY_CONTROL_BYTES)

    if all_utf8:
        full_text = "".join(text for text, _, _ in decoded_windows)
        if full_text:
            printable_chars = sum(
                1 for ch in full_text if ch.isprintable() or ch in ("\t", "\n", "\r", "\f", "\v")
            )
            text_ratio = printable_chars / len(full_text)
        else:
            text_ratio = 0.0
        binary_ratio = binary_bytes / total_bytes
    else:
        ascii_printable = sum(
            1 for b in combined if (0x20 <= b <= 0x7E) or b in _WHITESPACE_BYTES
        )
        non_ascii = sum(1 for b in combined if b >= 0x80)
        text_ratio = ascii_printable / total_bytes
        # Invalid UTF-8 high bytes count partially toward non-text ratio so
        # random binary data is not mistaken for text.
        binary_ratio = min(1.0, (binary_bytes + non_ascii) / total_bytes)

    # Count line endings per window so CRLF split won't merge unrelated windows.
    crlf_total = 0
    lf_total = 0
    cr_total = 0
    for window_bytes, _, _ in raw_windows:
        c, l, r = _count_line_endings(window_bytes)
        crlf_total += c
        lf_total += l
        cr_total += r
    newline_count = crlf_total + lf_total + cr_total

    is_text_like = binary_ratio < 0.05 and text_ratio >= 0.85
    line_endings = _classify_line_endings(crlf_total, lf_total, cr_total, is_text=is_text_like)

    sample_lines: tuple[str, ...] = ()
    delimiter: str | None = None
    if is_text_like and all_utf8:
        sample_lines = _extract_complete_lines(decoded_windows)
        delimiter = _detect_delimiter(sample_lines)

    return TextAnalysisResult(
        text_ratio=round(min(1.0, max(0.0, text_ratio)), 4),
        binary_ratio=round(min(1.0, max(0.0, binary_ratio)), 4),
        utf8_valid=all_utf8,
        newline_count=newline_count,
        lf_count=lf_total,
        crlf_count=crlf_total,
        cr_count=cr_total,
        line_endings=line_endings,
        delimiter=delimiter,
        sample_lines=sample_lines,
    )
