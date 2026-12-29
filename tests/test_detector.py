"""Unit tests for the DFC Detector and its bounded detection components."""

from __future__ import annotations

import bz2
import gzip
import json
import lzma
import os
import random
from pathlib import Path
from unittest import mock

import pytest

from dfc.detection import (
    SamplingConfig,
    calculate_entropy,
    detect_magic,
    detect_mime,
    sample_file,
)
from dfc.detector import DetectionResult, Detector, detect_file


def _write_bytes(path: Path, data: bytes) -> Path:
    path.write_bytes(data)
    return path


def _write_text(path: Path, text: str, *, newline: str = "\n") -> Path:
    with path.open("w", encoding="utf-8", newline=newline) as handle:
        handle.write(text)
    return path


# ---------------------------------------------------------------------------
# Required Test Scenarios (1–20)
# ---------------------------------------------------------------------------


def test_01_empty_file(tmp_path: Path) -> None:
    target = _write_bytes(tmp_path / "empty.txt", b"")
    result = detect_file(target)

    assert isinstance(result, DetectionResult)
    assert result.filename == "empty.txt"
    assert result.file_size == 0
    assert result.magic_type is None
    assert result.detected_type == "empty"
    assert result.content_category == "unknown"
    assert result.entropy == 0.0
    assert result.text_ratio == 0.0
    assert result.binary_ratio == 0.0
    assert result.utf8_valid is None
    assert result.line_endings == "none"
    assert result.newline_count == 0
    assert result.delimiter is None
    assert result.already_compressed is False
    assert result.confidence == 1.0
    assert result.bytes_sampled == 0


def test_02_plain_text_file(tmp_path: Path) -> None:
    content = (
        "The quick brown fox jumps over the lazy dog.\n"
        "This paragraph has some prose, and an occasional comma, without being CSV.\n"
        "Another sentence continues here cleanly.\n"
    ) * 5
    target = _write_text(tmp_path / "notes.txt", content)
    result = detect_file(target)

    assert result.magic_type is None
    assert result.mime_type == "text/plain"
    assert result.detected_type == "text"
    assert result.content_category == "text"
    assert result.utf8_valid is True
    assert result.text_ratio >= 0.99
    assert result.binary_ratio == 0.0
    assert result.delimiter is None
    assert result.line_endings == "LF"
    assert result.newline_count == 15
    assert result.already_compressed is False
    assert 0.7 <= result.confidence <= 1.0


def test_03_csv_file(tmp_path: Path) -> None:
    rows = ["id,name,city,score"] + [
        f'{i},"User, #{i}",Berlin,{i * 10}' for i in range(1, 25)
    ]
    target = _write_text(tmp_path / "data.csv", "\n".join(rows) + "\n")
    result = detect_file(target)

    assert result.detected_type == "csv"
    assert result.content_category == "structured_text"
    assert result.delimiter == ","
    assert result.utf8_valid is True
    assert result.already_compressed is False
    assert result.newline_count == 25


def test_04_json_file(tmp_path: Path) -> None:
    payload = {"service": "dfc", "version": 1, "items": [{"id": i, "ok": True} for i in range(10)]}
    target = _write_text(tmp_path / "config.json", json.dumps(payload, indent=2) + "\n")
    result = detect_file(target)

    assert result.detected_type == "json"
    assert result.content_category == "structured_text"
    assert result.delimiter is None
    assert result.utf8_valid is True
    assert result.already_compressed is False
    assert result.confidence >= 0.9


def test_05_ndjson_file(tmp_path: Path) -> None:
    lines = [json.dumps({"event": "click", "seq": i, "tags": ["a", "b"]}) for i in range(20)]
    target = _write_text(tmp_path / "events.ndjson", "\n".join(lines) + "\n")
    result = detect_file(target)

    assert result.detected_type == "ndjson"
    assert result.content_category == "structured_text"
    assert result.delimiter is None
    assert result.utf8_valid is True
    assert result.already_compressed is False
    assert result.confidence >= 0.9


def test_06_random_binary_file(tmp_path: Path) -> None:
    rng = random.Random(42)
    data = rng.randbytes(16 * 1024)
    # Guard against accidental magic byte match in PRNG stream.
    data = b"\xaa\xbb\xcc\xdd" + data[4:]
    target = _write_bytes(tmp_path / "random.bin", data)
    result = detect_file(target)

    assert result.magic_type is None
    assert result.detected_type == "binary"
    assert result.content_category == "binary"
    assert result.entropy > 7.5
    assert result.binary_ratio > 0.1
    assert result.delimiter is None
    # High entropy alone must NOT mark the file as already compressed.
    assert result.already_compressed is False
    assert "high_entropy_without_magic_signature" in result.warnings


@pytest.mark.parametrize(
    ("filename", "payload", "expected_type", "expected_category", "expected_compressed"),
    [
        ("photo.jpg", b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01" + b"\x12" * 64, "jpeg", "already_compressed", True),
        ("image.png", b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR" + b"\x00" * 32, "png", "already_compressed", True),
        ("archive.zip", b"PK\x03\x04\x14\x00\x00\x00\x08\x00" + b"\x00" * 40, "zip", "already_compressed", True),
        ("data.gz", gzip.compress(b"hello world " * 50), "gzip", "already_compressed", True),
        ("data.xz", lzma.compress(b"hello world " * 50, format=lzma.FORMAT_XZ), "xz", "already_compressed", True),
        ("data.zst", b"\x28\xb5\x2f\xfd\x20\x10" + b"\x55" * 40, "zstd", "already_compressed", True),
        ("data.bz2", bz2.compress(b"hello world " * 50), "bzip2", "already_compressed", True),
        ("doc.pdf", b"%PDF-1.7\n%\xe2\xe3\xcf\xd3\n1 0 obj\n<<>>\nendobj\n", "pdf", "binary", False),
        ("clip.mp4", b"\x00\x00\x00\x18ftypisom\x00\x00\x02\x00isomiso2", "mp4", "already_compressed", True),
        ("table.parquet", b"PAR1" + b"\x01\x02\x03\x04" * 20 + b"PAR1", "parquet", "already_compressed", True),
        ("anim.gif", b"GIF89a\x01\x00\x01\x00\x80\x00\x00" + b"\x00" * 20, "gif", "already_compressed", True),
        ("pic.webp", b"RIFF\x24\x00\x00\x00WEBPVP8 " + b"\x00" * 24, "webp", "already_compressed", True),
    ],
)
def test_07_to_12_and_additional_magic_signatures(
    tmp_path: Path,
    filename: str,
    payload: bytes,
    expected_type: str,
    expected_category: str,
    expected_compressed: bool,
) -> None:
    target = _write_bytes(tmp_path / filename, payload)
    result = detect_file(target)

    assert result.magic_type == expected_type
    assert result.detected_type == expected_type
    assert result.content_category == expected_category
    assert result.already_compressed is expected_compressed
    assert result.delimiter is None
    assert result.line_endings == "unknown"


def test_13_large_file_bounded_sampling(tmp_path: Path) -> None:
    # Build a 2 MiB file with distinct head, middle, and tail markers.
    head_block = b"HEAD_LINE,1,alpha\n" * 4000
    mid_block = b"MIDD_LINE,2,bravo\n" * 60000
    tail_block = b"TAIL_LINE,3,charlie\n" * 4000
    data = head_block + mid_block + tail_block
    target = _write_bytes(tmp_path / "large.csv", data)

    cfg = SamplingConfig(head_size=4096, middle_size=4096, tail_size=4096, max_total_bytes=12288)
    sample = sample_file(target, cfg)

    assert sample.file_size == len(data)
    assert sample.truncated is True
    assert sample.bytes_sampled == 12288
    assert set(sample.windows_read) == {"head", "middle", "tail"}
    assert b"HEAD_LINE" in sample.head
    assert b"MIDD_LINE" in sample.middle
    assert b"TAIL_LINE" in sample.tail

    result = Detector(sampling_config=cfg).detect(target)
    assert result.file_size == len(data)
    assert result.bytes_sampled <= cfg.max_total_bytes
    assert result.detected_type == "csv"
    assert result.content_category == "structured_text"
    assert result.delimiter == ","


def test_14_utf8_text_including_multibyte_boundaries(tmp_path: Path) -> None:
    # Multibyte UTF-8 characters (accented Latin, CJK, emoji) spanning seek boundaries.
    line = "Café résumé 日本語 🚀 données structurées.\n"
    content = line * 400
    target = _write_text(tmp_path / "unicode.txt", content)

    cfg = SamplingConfig(head_size=1025, middle_size=1025, tail_size=1025, max_total_bytes=3075)
    result = detect_file(target, config=cfg)

    assert result.utf8_valid is True
    assert result.detected_type == "text"
    assert result.content_category == "text"
    assert result.text_ratio >= 0.99
    assert result.binary_ratio == 0.0


@pytest.mark.parametrize(
    ("content", "expected_ending", "expected_count"),
    [
        ("line1\nline2\nline3\n", "LF", 3),
        ("line1\r\nline2\r\nline3\r\n", "CRLF", 3),
        ("line1\rline2\rline3\r", "CR", 3),
        ("line1\nline2\r\nline3\r", "mixed", 3),
        ("single line without break", "none", 0),
    ],
)
def test_15_newline_conventions(
    tmp_path: Path,
    content: str,
    expected_ending: str,
    expected_count: int,
) -> None:
    target = _write_bytes(tmp_path / "lines.txt", content.encode("utf-8"))
    result = detect_file(target)

    assert result.line_endings == expected_ending
    assert result.newline_count == expected_count


@pytest.mark.parametrize(
    ("filename", "delimiter", "expected_type"),
    [
        ("table.csv", ",", "csv"),
        ("table.tsv", "\t", "tsv"),
        ("table.csv", ";", "csv"),
        ("table.psv", "|", "delimited_text"),
    ],
)
def test_16_delimiters(
    tmp_path: Path,
    filename: str,
    delimiter: str,
    expected_type: str,
) -> None:
    rows = [delimiter.join(["col1", "col2", "col3", "col4"])]
    rows.extend(delimiter.join([f"r{i}", f"v{i}", f"k{i}", str(i)]) for i in range(20))
    target = _write_text(tmp_path / filename, "\n".join(rows) + "\n")
    result = detect_file(target)

    assert result.content_category == "structured_text"
    assert result.detected_type == expected_type
    assert result.delimiter == delimiter


def test_17_unknown_file_type(tmp_path: Path) -> None:
    # Construct valid UTF-8 with ~20% C1 non-printable control characters so it falls
    # cleanly in the ambiguous band (0.70 <= text_ratio < 0.85, binary_ratio < 0.05).
    ambiguous = ("abcd\u0085" * 100).encode("utf-8")
    target = _write_bytes(tmp_path / "mystery.unknownext", ambiguous)
    result = detect_file(target)

    assert result.magic_type is None
    assert result.mime_type is None
    assert result.detected_type == "unknown"
    assert result.content_category == "unknown"
    assert result.already_compressed is False
    assert result.confidence <= 0.40
    assert "ambiguous_content_profile" in result.warnings


def test_18_missing_file(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist.bin"
    with pytest.raises(FileNotFoundError):
        detect_file(missing)


def test_19_unreadable_file(tmp_path: Path) -> None:
    target = _write_text(tmp_path / "secret.txt", "classified")
    # Mock open() for cross-platform reliability (Windows ignores owner chmod 0o000).
    with mock.patch.object(Path, "open", side_effect=PermissionError("Access denied")):
        with pytest.raises(PermissionError):
            detect_file(target)

    # Also confirm directories raise an OSError subclass instead of being misclassified.
    with pytest.raises(OSError):
        detect_file(tmp_path)


def test_20_file_modified_during_inspection(tmp_path: Path) -> None:
    target = _write_text(tmp_path / "changing.txt", "initial content line\n" * 10)
    real_fstat = os.fstat
    calls = {"count": 0}

    def fake_fstat(fd: int) -> os.stat_result:
        st = real_fstat(fd)
        calls["count"] += 1
        if calls["count"] >= 2:
            return os.stat_result(
                (
                    st.st_mode,
                    st.st_ino,
                    st.st_dev,
                    st.st_nlink,
                    st.st_uid,
                    st.st_gid,
                    st.st_size + 128,
                    st.st_atime,
                    st.st_mtime + 10,
                    st.st_ctime,
                )
            )
        return st

    with mock.patch("dfc.detection.sampler.os.fstat", side_effect=fake_fstat):
        result = detect_file(target)

    assert result.modified_during_read is True
    assert "file_modified_during_inspection" in result.warnings
    assert result.confidence <= 0.50


# ---------------------------------------------------------------------------
# Additional Component & Constraint Tests
# ---------------------------------------------------------------------------


def test_magic_overrides_wrong_extension(tmp_path: Path) -> None:
    # Real gzip content disguised with a .txt extension.
    target = _write_bytes(tmp_path / "actually_gzip.txt", gzip.compress(b"secret payload " * 40))
    result = detect_file(target)

    assert result.magic_type == "gzip"
    assert result.detected_type == "gzip"
    assert result.content_category == "already_compressed"
    assert result.already_compressed is True
    assert result.mime_type == "text/plain"


def test_entropy_edge_cases() -> None:
    assert calculate_entropy(b"") == 0.0
    assert calculate_entropy(b"A" * 1000) == 0.0
    assert calculate_entropy(bytes(range(256))) == pytest.approx(8.0)
    assert 0.0 <= calculate_entropy(b"ab" * 100) <= 8.0
    assert calculate_entropy(b"ab" * 100) == pytest.approx(1.0)


def test_log_detection(tmp_path: Path) -> None:
    lines = [
        f"2026-12-28 10:00:{i:02d} INFO Request completed in {i}ms"
        for i in range(15)
    ]
    target = _write_text(tmp_path / "app.log", "\n".join(lines) + "\n")
    result = detect_file(target)

    assert result.detected_type == "log"
    assert result.content_category == "text"
    assert result.delimiter is None


def test_sampling_budget_keeps_all_windows_represented(tmp_path: Path) -> None:
    data = b"X" * 1000
    target = _write_bytes(tmp_path / "medium.txt", data)
    cfg = SamplingConfig(head_size=100, middle_size=100, tail_size=100, max_total_bytes=120)
    sample = sample_file(target, cfg)

    assert sample.bytes_sampled == 120
    assert sample.windows_read == ("head", "tail", "middle")
    assert len(sample.head) == 40
    assert len(sample.middle) == 40
    assert len(sample.tail) == 40


def test_sampling_config_validation() -> None:
    with pytest.raises(ValueError):
        SamplingConfig(head_size=-1)
    with pytest.raises(ValueError):
        SamplingConfig(max_total_bytes=True)  # type: ignore[arg-type]


def test_parquet_footer_increases_confidence() -> None:
    with_footer = detect_magic(b"PAR1" + b"\x00" * 32 + b"PAR1")
    header_only = detect_magic(b"PAR1" + b"\x00" * 32)
    assert with_footer is not None and header_only is not None
    assert with_footer.confidence > header_only.confidence


def test_mime_detector_is_supplementary() -> None:
    res = detect_mime("events.ndjson")
    assert res.mime_type == "application/x-ndjson"
    assert res.encoding is None

    gz = detect_mime("backup.tar.gz")
    assert gz.encoding == "gzip"


def test_result_to_dict_is_json_serializable(tmp_path: Path) -> None:
    target = _write_text(tmp_path / "sample.txt", "hello world\n")
    result = detect_file(target)
    serialized = json.dumps(result.to_dict())
    parsed = json.loads(serialized)
    assert parsed["filename"] == "sample.txt"
    assert parsed["detected_type"] == "text"
