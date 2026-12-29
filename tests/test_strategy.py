"""Unit and integration tests for the DFC Strategy Engine (Step 3)."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import pytest

from dfc.detector import DetectionResult, detect_file
from dfc.strategies import detect_available_codecs, validate_level
from dfc.strategy import (
    CompressionPlan,
    Strategy,
    StrategyConfig,
    StrategyOptions,
    select_strategy,
)

ALL_CODECS = frozenset({"store", "gzip", "bz2", "lzma", "zstd", "brotli"})
STDLIB_ONLY = frozenset({"store", "gzip", "bz2", "lzma"})


def _make_detection(
    *,
    filename: str = "sample.bin",
    file_size: int = 2 * 1024 * 1024,
    magic_type: str | None = None,
    mime_type: str | None = None,
    detected_type: str = "text",
    content_category: str = "text",
    entropy: float = 4.2,
    text_ratio: float = 0.99,
    binary_ratio: float = 0.0,
    utf8_valid: bool | None = True,
    line_endings: str = "LF",
    newline_count: int = 100,
    delimiter: str | None = None,
    already_compressed: bool = False,
    confidence: float = 0.90,
) -> DetectionResult:
    return DetectionResult(
        filename=filename,
        file_size=file_size,
        magic_type=magic_type,
        mime_type=mime_type,
        detected_type=detected_type,
        content_category=content_category,
        entropy=entropy,
        text_ratio=text_ratio,
        binary_ratio=binary_ratio,
        utf8_valid=utf8_valid,
        line_endings=line_endings,
        newline_count=newline_count,
        delimiter=delimiter,
        already_compressed=already_compressed,
        confidence=confidence,
    )


# ---------------------------------------------------------------------------
# Required Test Scenarios (1–30)
# ---------------------------------------------------------------------------


def test_01_csv_strategy() -> None:
    det = _make_detection(
        filename="sales.csv",
        mime_type="text/csv",
        detected_type="csv",
        content_category="structured_text",
        delimiter=",",
    )
    plan = select_strategy(det, available_codecs=ALL_CODECS, cpu_count=4)
    assert isinstance(plan, CompressionPlan)
    assert plan.codec == "zstd"
    assert plan.level == 6
    assert plan.store is False
    assert plan.mode == "auto"


def test_02_json_strategy() -> None:
    det = _make_detection(
        filename="data.json",
        mime_type="application/json",
        detected_type="json",
        content_category="structured_text",
    )
    plan = select_strategy(det, available_codecs=ALL_CODECS, cpu_count=4)
    assert plan.codec == "zstd"
    assert plan.level == 6
    assert plan.store is False


def test_03_ndjson_strategy() -> None:
    det = _make_detection(
        filename="events.ndjson",
        mime_type="application/x-ndjson",
        detected_type="ndjson",
        content_category="structured_text",
    )
    plan = select_strategy(det, available_codecs=ALL_CODECS, cpu_count=4)
    assert plan.codec == "zstd"
    assert plan.store is False
    assert "dictionary recommended" in plan.reason.lower()


def test_04_log_strategy() -> None:
    det = _make_detection(
        filename="app.log",
        mime_type="text/plain",
        detected_type="log",
        content_category="text",
    )
    plan = select_strategy(det, available_codecs=ALL_CODECS, cpu_count=4)
    assert plan.codec == "zstd"
    assert plan.store is False


def test_05_plain_text_strategy() -> None:
    det = _make_detection(
        filename="readme.txt",
        mime_type="text/plain",
        detected_type="text",
        content_category="text",
    )
    plan = select_strategy(det, available_codecs=ALL_CODECS, cpu_count=4)
    assert plan.codec == "zstd"
    assert plan.level == 6
    assert plan.store is False


@pytest.mark.parametrize(
    ("filename", "detected_type"),
    [
        ("photo.jpg", "jpeg"),
        ("image.png", "png"),
        ("bundle.zip", "zip"),
    ],
)
def test_06_to_08_already_compressed_store_strategy(filename: str, detected_type: str) -> None:
    det = _make_detection(
        filename=filename,
        magic_type=detected_type,
        detected_type=detected_type,
        content_category="already_compressed",
        entropy=7.9,
        text_ratio=0.35,
        binary_ratio=0.65,
        utf8_valid=False,
        line_endings="unknown",
        newline_count=0,
        already_compressed=True,
        confidence=0.97,
    )
    plan = select_strategy(det, available_codecs=ALL_CODECS)
    assert plan.codec == "store"
    assert plan.level == 0
    assert plan.store is True
    assert "already-compressed" in plan.reason.lower()


def test_09_gzip_input_detection_integration(tmp_path: Path) -> None:
    gz_file = tmp_path / "backup.gz"
    gz_file.write_bytes(gzip.compress(b"log line entry\n" * 100))
    det = detect_file(gz_file)

    assert det.detected_type == "gzip"
    assert det.already_compressed is True

    plan = select_strategy(det, available_codecs=ALL_CODECS)
    assert plan.codec == "store"
    assert plan.store is True

    recompress_plan = select_strategy(det, force_recompress=True, available_codecs=ALL_CODECS)
    assert recompress_plan.store is False
    assert recompress_plan.codec != "store"


def test_10_low_entropy_binary_strategy() -> None:
    det = _make_detection(
        filename="sparse.bin",
        detected_type="binary",
        content_category="binary",
        entropy=2.1,
        text_ratio=0.1,
        binary_ratio=0.9,
        utf8_valid=False,
        line_endings="unknown",
        newline_count=0,
        confidence=0.80,
    )
    plan = select_strategy(det, available_codecs=ALL_CODECS)
    assert plan.codec == "lzma"
    assert plan.level == 7
    assert plan.store is False


def test_11_high_entropy_binary_strategy() -> None:
    det = _make_detection(
        filename="random.bin",
        detected_type="binary",
        content_category="binary",
        entropy=7.95,
        text_ratio=0.36,
        binary_ratio=0.64,
        utf8_valid=False,
        line_endings="unknown",
        newline_count=0,
        already_compressed=False,
        confidence=0.60,
    )
    plan = select_strategy(det, available_codecs=ALL_CODECS)
    # Must NOT assume already compressed just from high entropy.
    assert plan.codec == "zstd"
    assert plan.level == 3
    assert plan.store is False
    assert "high-entropy" in plan.reason.lower()


def test_12_unknown_file_strategy() -> None:
    det = _make_detection(
        filename="mystery.dat",
        detected_type="unknown",
        content_category="unknown",
        entropy=5.5,
        text_ratio=0.78,
        binary_ratio=0.02,
        confidence=0.70,
    )
    plan = select_strategy(det, available_codecs=ALL_CODECS)
    assert plan.codec == "zstd"
    assert plan.level == 5
    assert plan.store is False


def test_13_fast_mode() -> None:
    det = _make_detection()
    plan_zstd = select_strategy(det, mode="fast", available_codecs=ALL_CODECS)
    assert plan_zstd.mode == "fast"
    assert plan_zstd.codec == "zstd"
    assert 3 <= plan_zstd.level <= 5

    plan_gzip = select_strategy(det, mode="fast", available_codecs=STDLIB_ONLY)
    assert plan_gzip.codec == "gzip"
    assert plan_gzip.level == 3


def test_14_max_mode() -> None:
    det = _make_detection()
    plan_lzma = select_strategy(det, mode="max", available_codecs=ALL_CODECS)
    assert plan_lzma.mode == "max"
    assert plan_lzma.codec == "lzma"
    assert plan_lzma.level == 7

    plan_zstd = select_strategy(
        det,
        mode="max",
        available_codecs=frozenset({"store", "zstd", "gzip"}),
    )
    assert plan_zstd.codec == "zstd"
    assert plan_zstd.level == 19

    # Disabling expensive presets avoids lzma / zstd 19.
    plan_capped = select_strategy(
        det,
        mode="max",
        allow_expensive=False,
        available_codecs=ALL_CODECS,
    )
    assert plan_capped.codec == "zstd"
    assert plan_capped.level < 19
    assert "expensive" in plan_capped.reason.lower()


def test_15_balanced_mode() -> None:
    det = _make_detection()
    plan = select_strategy(det, mode="balanced", available_codecs=ALL_CODECS)
    assert plan.mode == "balanced"
    assert plan.codec == "zstd"
    assert plan.level == 6


def test_16_archive_mode() -> None:
    det = _make_detection(
        filename="project.tar",
        file_size=64 * 1024 * 1024,
        detected_type="binary",
        content_category="binary",
        already_compressed=True,
    )
    plan = select_strategy(det, mode="archive", available_codecs=ALL_CODECS, cpu_count=8)
    assert plan.mode == "archive"
    assert plan.store is False
    assert plan.codec == "zstd"
    assert plan.chunk_size == 16 * 1024 * 1024
    assert plan.threads >= 2
    assert "tar" in plan.reason.lower()


def test_17_ndjson_mode() -> None:
    det = _make_detection(
        filename="stream.ndjson",
        detected_type="ndjson",
        content_category="structured_text",
        file_size=1024 * 1024,
    )
    plan = select_strategy(det, mode="ndjson", available_codecs=ALL_CODECS)
    assert plan.mode == "ndjson"
    assert plan.codec == "zstd"
    assert plan.level == 6
    assert "dictionary" in plan.reason.lower()


@pytest.mark.parametrize(
    ("codec", "bad_level"),
    [
        ("gzip", -1),
        ("gzip", 10),
        ("bz2", 0),
        ("bz2", 10),
        ("lzma", -1),
        ("lzma", 10),
        ("zstd", 0),
        ("zstd", 23),
        ("brotli", -1),
        ("brotli", 12),
        ("store", 1),
    ],
)
def test_18_invalid_compression_levels(codec: str, bad_level: int) -> None:
    det = _make_detection()
    with pytest.raises(ValueError, match="level|range"):
        select_strategy(det, codec=codec, level=bad_level, available_codecs=ALL_CODECS)
    with pytest.raises(ValueError):
        validate_level(codec, bad_level)


def test_19_missing_optional_codec_fallback_and_explicit_error() -> None:
    det = _make_detection()
    # Automatic selection falls back cleanly and documents it.
    fallback_plan = select_strategy(det, mode="balanced", available_codecs=STDLIB_ONLY)
    assert fallback_plan.codec == "gzip"
    assert "unavailable" in fallback_plan.reason.lower()
    assert "fell back" in fallback_plan.reason.lower()
    assert fallback_plan.confidence < det.confidence

    # Explicit request for an unavailable codec must fail loudly.
    with pytest.raises(ValueError, match="not available"):
        select_strategy(det, codec="zstd", available_codecs=STDLIB_ONLY)
    with pytest.raises(ValueError, match="not available"):
        select_strategy(det, codec="brotli", available_codecs=STDLIB_ONLY)


def test_20_explicit_codec_override() -> None:
    det = _make_detection(
        detected_type="jpeg",
        content_category="already_compressed",
        already_compressed=True,
    )
    plan = select_strategy(det, codec="brotli", available_codecs=ALL_CODECS)
    assert plan.codec == "brotli"
    assert plan.store is False
    assert "explicitly selected" in plan.reason.lower()


def test_21_explicit_level_override() -> None:
    det = _make_detection()
    plan = select_strategy(det, codec="gzip", level=9, available_codecs=ALL_CODECS)
    assert plan.codec == "gzip"
    assert plan.level == 9
    assert "explicitly set level 9" in plan.reason.lower()


def test_22_explicit_chunk_size_override() -> None:
    det = _make_detection()
    plan = select_strategy(det, chunk_size=512 * 1024, available_codecs=ALL_CODECS)
    assert plan.chunk_size == 512 * 1024


def test_23_thread_configuration() -> None:
    # Small file stays single-threaded by default.
    small = _make_detection(file_size=512 * 1024)
    small_plan = select_strategy(small, available_codecs=ALL_CODECS, cpu_count=8)
    assert small_plan.threads == 1

    # Large file scales up to max_default_threads capped by cpu_count.
    large = _make_detection(file_size=64 * 1024 * 1024)
    large_plan = select_strategy(large, available_codecs=ALL_CODECS, cpu_count=8)
    assert large_plan.threads == 4

    # High-memory codec (lzma) caps default threads at 2.
    lzma_plan = select_strategy(
        large,
        mode="max",
        available_codecs=ALL_CODECS,
        cpu_count=16,
    )
    assert lzma_plan.codec == "lzma"
    assert lzma_plan.threads == 2

    # Explicit user thread count overrides default.
    override_plan = select_strategy(large, threads=6, available_codecs=ALL_CODECS, cpu_count=8)
    assert override_plan.threads == 6


def test_24_low_confidence_detection() -> None:
    det = _make_detection(
        detected_type="binary",
        content_category="binary",
        entropy=2.0,
        confidence=0.35,
    )
    plan = select_strategy(det, mode="max", available_codecs=ALL_CODECS)
    # Must avoid aggressive lzma even in max mode when confidence is low.
    assert plan.codec == "zstd"
    assert plan.level == 5
    assert "low detection confidence" in plan.reason.lower()
    assert "conservative" in plan.reason.lower()


def test_25_empty_file() -> None:
    det = _make_detection(
        filename="empty.txt",
        file_size=0,
        detected_type="empty",
        content_category="unknown",
        entropy=0.0,
        text_ratio=0.0,
        binary_ratio=0.0,
        utf8_valid=None,
        line_endings="none",
        newline_count=0,
        confidence=1.0,
    )
    plan = select_strategy(det, available_codecs=ALL_CODECS)
    assert plan.codec == "store"
    assert plan.store is True
    assert plan.level == 0
    assert plan.threads == 1
    assert plan.chunk_size > 0


def test_26_dictionary_recommendation() -> None:
    det = _make_detection(
        filename="events.ndjson",
        detected_type="ndjson",
        content_category="structured_text",
        file_size=256 * 1024,
    )
    cfg = StrategyConfig(default_ndjson_dict_id="events-dict-v1")
    plan = select_strategy(det, mode="ndjson", config=cfg, available_codecs=ALL_CODECS)
    assert plan.codec == "zstd"
    assert plan.dict_id == "events-dict-v1"

    # Explicit user dict_id works on zstd.
    user_plan = select_strategy(
        det,
        codec="zstd",
        dict_id="custom-dict-9",
        available_codecs=ALL_CODECS,
    )
    assert user_plan.dict_id == "custom-dict-9"

    # Explicit dict_id on non-dictionary codec must raise clearly.
    with pytest.raises(ValueError, match="does not support|cannot be used"):
        select_strategy(det, codec="gzip", dict_id="bad-dict", available_codecs=ALL_CODECS)


def test_27_store_decision() -> None:
    det = _make_detection()
    plan = select_strategy(det, codec="store", available_codecs=ALL_CODECS)
    assert plan.codec == "store"
    assert plan.store is True
    assert plan.level == 0
    assert plan.threads == 1


def test_28_unsupported_mode() -> None:
    det = _make_detection()
    with pytest.raises(ValueError, match="Unsupported mode"):
        select_strategy(det, mode="turbo", available_codecs=ALL_CODECS)


def test_29_invalid_user_configuration() -> None:
    with pytest.raises(ValueError):
        StrategyOptions(codec="unknown_codec")
    with pytest.raises(ValueError):
        StrategyOptions(chunk_size=0)
    with pytest.raises(ValueError):
        StrategyOptions(threads=0)
    with pytest.raises(ValueError):
        StrategyOptions(level=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        StrategyOptions(dict_id="   ")
    with pytest.raises(ValueError):
        StrategyConfig(low_entropy_threshold=7.8, high_entropy_threshold=4.0)
    with pytest.raises(ValueError):
        StrategyConfig(low_confidence_threshold=1.5)
    with pytest.raises(ValueError):
        StrategyConfig(content_preferences={"text": ()})
    with pytest.raises(ValueError):
        CompressionPlan(
            codec="gzip",
            level=6,
            chunk_size=1024,
            threads=1,
            store=True,
            dict_id=None,
            mode="auto",
            reason="invalid store mismatch",
            confidence=0.9,
        )


def test_30_strategy_determinism() -> None:
    det = _make_detection(file_size=32 * 1024 * 1024)
    strategy = Strategy(available_codecs=ALL_CODECS, cpu_count=8)
    plans = [strategy.select(det, StrategyOptions(mode="auto")) for _ in range(5)]
    assert all(plan == plans[0] for plan in plans[1:])


# ---------------------------------------------------------------------------
# Additional Architectural Tests
# ---------------------------------------------------------------------------


def test_brotli_alternative_for_text_content() -> None:
    det = _make_detection(detected_type="text", content_category="text")
    cfg = StrategyConfig(prefer_brotli_for_text=True)
    plan = select_strategy(det, config=cfg, available_codecs=ALL_CODECS)
    assert plan.codec == "brotli"
    assert plan.level == 5


def test_detect_available_codecs_includes_stdlib_defaults() -> None:
    available = detect_available_codecs()
    assert "store" in available
    assert "gzip" in available


def test_plan_to_dict_is_json_serializable() -> None:
    det = _make_detection()
    plan = select_strategy(det, available_codecs=ALL_CODECS, cpu_count=4)
    parsed = json.loads(json.dumps(plan.to_dict()))
    assert parsed["codec"] == plan.codec
    assert parsed["level"] == plan.level
    assert parsed["store"] is False
