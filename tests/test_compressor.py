"""Unit and integration tests for DFC Step 4 streaming compressors."""

from __future__ import annotations

import bz2
import gzip
import hashlib
import importlib.util
import io
import json
import lzma
import os
import random
import threading
import time
from pathlib import Path
from unittest import mock

import pytest

from dfc.compressor import CompressionResult, Compressor, compress_file
from dfc.compressors import (
    BrotliCompressor,
    Bz2Compressor,
    CodecUnavailableError,
    CompressionError,
    GzipCompressor,
    LzmaCompressor,
    StoreCompressor,
    ZstdCompressor,
    compress_parallel_frames,
    get_compressor,
)
from dfc.detector import detect_file
from dfc.strategy import CompressionPlan, select_strategy

HAS_ZSTD = importlib.util.find_spec("zstandard") is not None
HAS_BROTLI = importlib.util.find_spec("brotli") is not None


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _make_plan(
    codec: str = "gzip",
    *,
    level: int | None = None,
    chunk_size: int = 64 * 1024,
    threads: int = 1,
    mode: str = "balanced",
    dict_id: str | None = None,
) -> CompressionPlan:
    default_levels = {"store": 0, "gzip": 6, "bz2": 6, "lzma": 6, "zstd": 3, "brotli": 4}
    resolved_level = default_levels[codec] if level is None else level
    return CompressionPlan(
        codec=codec,
        level=resolved_level,
        chunk_size=chunk_size,
        threads=threads,
        store=(codec == "store"),
        dict_id=dict_id,
        mode=mode,
        reason="test plan",
        confidence=0.95,
    )


def _decompress_output(codec: str, data: bytes) -> bytes:
    if codec == "store":
        return data
    if codec == "gzip":
        return gzip.decompress(data)
    if codec == "bz2":
        return bz2.decompress(data)
    if codec == "lzma":
        return lzma.decompress(data, format=lzma.FORMAT_XZ)
    if codec == "zstd":
        import zstandard

        dctx = zstandard.ZstdDecompressor()
        with dctx.stream_reader(io.BytesIO(data), read_across_frames=True) as reader:
            return reader.read()
    if codec == "brotli":
        import brotli

        return brotli.decompress(data)
    raise AssertionError(f"Unsupported test codec: {codec}")


# ---------------------------------------------------------------------------
# 1–10: Empty, small/large text, binary, all codecs, store, decompression,
#       unchanged original, SHA-256, manifest contents
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("codec", ["store", "gzip", "bz2", "lzma"])
def test_01_empty_file_stdlib_and_store(tmp_path: Path, codec: str) -> None:
    src = tmp_path / "empty.bin"
    src.write_bytes(b"")

    result = compress_file(src, _make_plan(codec, chunk_size=1024))
    assert isinstance(result, CompressionResult)
    assert result.output_path.exists()
    assert result.manifest_path.exists()
    assert result.stats.original_size == 0
    assert result.stats.chunk_count == 0
    assert result.stats.sha256 == _sha256(b"")
    assert _decompress_output(codec, result.output_path.read_bytes()) == b""
    assert src.read_bytes() == b""


@pytest.mark.parametrize("codec", ["store", "gzip", "bz2", "lzma"])
def test_02_05_07_08_09_small_text_and_integrity(tmp_path: Path, codec: str) -> None:
    payload = ("Dynamic File Compression Utility test line.\n" * 20).encode("utf-8")
    src = tmp_path / "notes.txt"
    src.write_bytes(payload)

    result = compress_file(src, _make_plan(codec, chunk_size=256))
    compressed = result.output_path.read_bytes()

    assert _decompress_output(codec, compressed) == payload
    assert src.read_bytes() == payload
    assert result.stats.original_size == len(payload)
    assert result.stats.compressed_size == len(compressed)
    assert result.stats.sha256 == _sha256(payload)
    assert result.stats.parallel_used is False
    assert result.stats.workers_used == 1


def test_03_large_text_file_chunked_streaming(tmp_path: Path) -> None:
    payload = ("2026-12-28 INFO event=heartbeat host=node01 status=ok\n" * 25000).encode("utf-8")
    src = tmp_path / "large.log"
    src.write_bytes(payload)

    result = compress_file(src, _make_plan("gzip", level=3, chunk_size=64 * 1024))
    assert result.stats.chunk_count > 10
    assert result.stats.compressed_size < result.stats.original_size
    assert _decompress_output("gzip", result.output_path.read_bytes()) == payload
    assert result.stats.sha256 == _sha256(payload)


def test_04_binary_file_roundtrip(tmp_path: Path) -> None:
    rng = random.Random(12345)
    payload = rng.randbytes(150 * 1024)
    src = tmp_path / "blob.bin"
    src.write_bytes(payload)

    result = compress_file(src, _make_plan("lzma", level=1, chunk_size=32 * 1024))
    assert _decompress_output("lzma", result.output_path.read_bytes()) == payload
    assert result.stats.sha256 == _sha256(payload)


def test_06_store_mode_copies_without_hardlink(tmp_path: Path) -> None:
    payload = b"Store mode payload " * 100
    src = tmp_path / "raw.dat"
    src.write_bytes(payload)

    result = compress_file(src, _make_plan("store", chunk_size=256))
    assert result.output_path.read_bytes() == payload
    assert result.manifest.store is True
    assert result.manifest.framing == "raw_store"
    assert result.stats.original_size == result.stats.compressed_size == len(payload)
    # Confirm copy is a distinct file, not a hard link.
    assert not os.path.samefile(src, result.output_path)
    assert src.stat().st_nlink == 1


def test_10_manifest_contents_and_schema(tmp_path: Path) -> None:
    payload = b"manifest verification data\n" * 50
    src = tmp_path / "sample.txt"
    src.write_bytes(payload)

    result = compress_file(src, _make_plan("gzip", level=5, chunk_size=512, mode="balanced"))
    assert result.manifest_path.name == "sample.txt.gz.dfc"

    manifest = json.loads(result.manifest_path.read_text(encoding="utf-8"))
    expected_keys = {
        "schema_name",
        "schema_version",
        "source_filename",
        "output_filename",
        "original_size",
        "compressed_size",
        "compression_ratio",
        "codec",
        "level",
        "mode",
        "store",
        "chunk_size",
        "chunk_count",
        "workers",
        "original_sha256",
        "dict_id",
        "started_at",
        "finished_at",
        "duration_ms",
        "parallel_used",
        "framing",
    }
    assert expected_keys.issubset(manifest.keys())
    assert manifest["source_filename"] == "sample.txt"
    assert manifest["output_filename"] == "sample.txt.gz"
    assert manifest["original_size"] == len(payload)
    assert manifest["compressed_size"] == result.output_path.stat().st_size
    assert manifest["codec"] == "gzip"
    assert manifest["level"] == 5
    assert manifest["mode"] == "balanced"
    assert manifest["chunk_size"] == 512
    assert manifest["chunk_count"] >= 2
    assert manifest["workers"] == 1
    assert manifest["original_sha256"] == _sha256(payload)
    assert manifest["dict_id"] is None
    assert manifest["parallel_used"] is False
    assert manifest["framing"] == "gzip_stream"
    assert manifest["duration_ms"] >= 0.0


# ---------------------------------------------------------------------------
# 11–12: Small chunk sizes & multiple chunks
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("codec", ["gzip", "bz2", "lzma", "store"])
def test_11_12_small_chunk_sizes_multiple_chunks(tmp_path: Path, codec: str) -> None:
    payload = b"0123456789abcdef" * 100  # 1600 bytes
    src = tmp_path / "chunked.txt"
    src.write_bytes(payload)

    result = compress_file(src, _make_plan(codec, chunk_size=128))
    assert result.stats.chunk_count == 13  # ceil(1600 / 128)
    assert _decompress_output(codec, result.output_path.read_bytes()) == payload


# ---------------------------------------------------------------------------
# 13–14, 22: Parallel Zstandard compression, ordering, edge cases
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not HAS_ZSTD, reason="Optional dependency 'zstandard' is not installed")
def test_13_real_parallel_zstd_compression(tmp_path: Path) -> None:
    import zstandard

    payload = b"".join(f"record-{i:06d} payload data\n".encode() for i in range(4000))
    src = tmp_path / "events.log"
    src.write_bytes(payload)

    result = compress_file(src, _make_plan("zstd", level=3, chunk_size=16 * 1024, threads=4))
    compressed = result.output_path.read_bytes()
    assert result.stats.parallel_used is True
    assert result.stats.workers_used >= 2
    assert result.stats.framing == "zstd_concatenated_frames"
    # Verify multiple independent RFC 8878 Zstandard frames exist.
    frame_magic_count = compressed.count(b"\x28\xb5\x2f\xfd")
    assert frame_magic_count >= 2
    assert zstandard.get_frame_parameters(compressed).content_size < len(payload)
    # Verify standard decoder recovers the exact concatenated stream.
    assert _decompress_output("zstd", compressed) == payload
    assert result.stats.sha256 == _sha256(payload)


@pytest.mark.skipif(not HAS_ZSTD, reason="Optional dependency 'zstandard' is not installed")
def test_05_real_zstd_serial_empty_and_single_chunk(tmp_path: Path) -> None:
    empty = tmp_path / "empty.txt"
    empty.write_bytes(b"")
    res_empty = compress_file(empty, _make_plan("zstd", level=3, chunk_size=1024, threads=4))
    assert res_empty.stats.parallel_used is False
    assert res_empty.stats.workers_used == 1
    assert _decompress_output("zstd", res_empty.output_path.read_bytes()) == b""

    single = tmp_path / "single.txt"
    single_data = b"single chunk zstd data" * 10
    single.write_bytes(single_data)
    res_single = compress_file(single, _make_plan("zstd", level=3, chunk_size=4096, threads=4))
    assert res_single.stats.chunk_count == 1
    assert res_single.stats.parallel_used is False
    assert res_single.stats.workers_used == 1
    assert _decompress_output("zstd", res_single.output_path.read_bytes()) == single_data

    src = tmp_path / "small.txt"
    data = b"hello zstd " * 50
    src.write_bytes(data)
    res_small = compress_file(src, _make_plan("zstd", level=3, chunk_size=1024, threads=1))
    assert res_small.stats.parallel_used is False
    assert _decompress_output("zstd", res_small.output_path.read_bytes()) == data


@pytest.mark.skipif(not HAS_BROTLI, reason="Optional dependency 'brotli' is not installed")
def test_05_real_brotli_roundtrip_empty_and_single_chunk(tmp_path: Path) -> None:
    empty = tmp_path / "empty.html"
    empty.write_bytes(b"")
    res_empty = compress_file(empty, _make_plan("brotli", level=4, chunk_size=256))
    assert res_empty.stats.original_size == 0
    assert res_empty.stats.chunk_count == 0
    assert _decompress_output("brotli", res_empty.output_path.read_bytes()) == b""

    single = tmp_path / "single.html"
    single_data = b"<p>Single chunk Brotli</p>\n"
    single.write_bytes(single_data)
    res_single = compress_file(single, _make_plan("brotli", level=4, chunk_size=4096))
    assert res_single.stats.chunk_count == 1
    assert _decompress_output("brotli", res_single.output_path.read_bytes()) == single_data

    src = tmp_path / "page.html"
    data = b"<html><body><p>Hello Brotli</p></body></html>\n" * 40
    src.write_bytes(data)

    res = compress_file(src, _make_plan("brotli", level=4, chunk_size=256))
    assert res.stats.chunk_count > 1
    assert _decompress_output("brotli", res.output_path.read_bytes()) == data
    assert res.stats.sha256 == _sha256(data)


def test_14_parallel_chunk_ordering_and_backpressure() -> None:
    # Deterministic framed mock verifying order preservation even when earlier chunks
    # take longer to finish than later chunks.
    chunks = [f"CHUNK-{i:03d}:".encode() + (b"x" * 20) for i in range(12)]
    raw = b"".join(chunks)
    active = 0
    max_active = 0
    lock = threading.Lock()

    def slow_first_compress(chunk: bytes) -> bytes:
        nonlocal active, max_active
        idx = int(chunk[6:9])
        with lock:
            active += 1
            max_active = max(max_active, active)
        try:
            # Delay earlier chunks more than later chunks to force out-of-order completion.
            time.sleep(0.015 if idx % 3 == 0 else 0.002)
            return f"[{idx:03d}|".encode() + chunk + b"]"
        finally:
            with lock:
                active -= 1

    src = io.BytesIO(raw)
    dst = io.BytesIO()
    stats = compress_parallel_frames(
        src,
        dst,
        compress_chunk_fn=slow_first_compress,
        chunk_size=len(chunks[0]),
        threads=4,
        framing="mock_frames",
        max_pending_chunks=4,
    )

    assert stats.parallel_used is True
    assert stats.chunk_count == 12
    assert stats.original_size == len(raw)
    assert stats.sha256 == _sha256(raw)
    assert max_active <= 4

    expected = b"".join(f"[{i:03d}|".encode() + c + b"]" for i, c in enumerate(chunks))
    assert dst.getvalue() == expected


def test_22_parallel_empty_and_single_chunk_edge_cases() -> None:
    # Empty input emits optional empty frame cleanly with parallel_used=False.
    dst_empty = io.BytesIO()
    stats_empty = compress_parallel_frames(
        io.BytesIO(b""),
        dst_empty,
        compress_chunk_fn=lambda b: b"FRAME:" + b,
        chunk_size=1024,
        threads=4,
        framing="mock_frames",
        empty_frame_fn=lambda: b"<EMPTY>",
    )
    assert stats_empty.original_size == 0
    assert stats_empty.chunk_count == 0
    assert stats_empty.parallel_used is False
    assert stats_empty.workers_used == 1
    assert dst_empty.getvalue() == b"<EMPTY>"

    # Single-chunk input skips thread pool overhead.
    dst_single = io.BytesIO()
    stats_single = compress_parallel_frames(
        io.BytesIO(b"only one chunk"),
        dst_single,
        compress_chunk_fn=lambda b: b"FRAME:" + b,
        chunk_size=1024,
        threads=4,
        framing="mock_frames",
    )
    assert stats_single.chunk_count == 1
    assert stats_single.parallel_used is False
    assert stats_single.workers_used == 1
    assert dst_single.getvalue() == b"FRAME:only one chunk"


# ---------------------------------------------------------------------------
# 15–21: Corruption, missing optional codec, invalid params, existing dest,
#        cleanup on failure, memory-bounded reads
# ---------------------------------------------------------------------------


def test_15_corrupted_or_incomplete_output_detected() -> None:
    buf = io.BytesIO()
    GzipCompressor().compress_stream(io.BytesIO(b"hello world " * 50), buf, level=6, chunk_size=128)
    truncated = buf.getvalue()[:-6]
    with pytest.raises((EOFError, gzip.BadGzipFile, OSError)):
        gzip.decompress(truncated)


def test_16_missing_optional_codec_does_not_affect_others(tmp_path: Path) -> None:
    src = tmp_path / "data.txt"
    src.write_bytes(b"hello world\n" * 10)

    # Simulate both optional backends missing.
    with mock.patch("dfc.compressors.zstd_compressor.importlib.util.find_spec", return_value=None):
        with mock.patch(
            "dfc.compressors.zstd_compressor._import_zstandard",
            side_effect=CodecUnavailableError("zstd unavailable"),
        ):
            assert ZstdCompressor().is_available() is False
            with pytest.raises(CodecUnavailableError):
                compress_file(src, _make_plan("zstd"))

    with mock.patch("dfc.compressors.brotli_compressor.importlib.util.find_spec", return_value=None):
        with mock.patch(
            "dfc.compressors.brotli_compressor._import_brotli",
            side_effect=CodecUnavailableError("brotli unavailable"),
        ):
            assert BrotliCompressor().is_available() is False
            with pytest.raises(CodecUnavailableError):
                compress_file(src, _make_plan("brotli"))

    # Stdlib codecs remain fully functional.
    res = compress_file(src, _make_plan("bz2"))
    assert _decompress_output("bz2", res.output_path.read_bytes()) == src.read_bytes()


def test_17_invalid_compression_level_rejected() -> None:
    with pytest.raises(ValueError):
        GzipCompressor().compress_stream(io.BytesIO(b"abc"), io.BytesIO(), level=10, chunk_size=64)
    with pytest.raises(ValueError):
        Bz2Compressor().compress_stream(io.BytesIO(b"abc"), io.BytesIO(), level=0, chunk_size=64)
    with pytest.raises(ValueError):
        LzmaCompressor().compress_stream(io.BytesIO(b"abc"), io.BytesIO(), level=10, chunk_size=64)
    with pytest.raises(ValueError):
        StoreCompressor().compress_stream(io.BytesIO(b"abc"), io.BytesIO(), level=1, chunk_size=64)


def test_18_invalid_chunk_size_rejected() -> None:
    with pytest.raises(ValueError):
        GzipCompressor().compress_stream(io.BytesIO(b"abc"), io.BytesIO(), level=6, chunk_size=0)
    with pytest.raises(ValueError):
        StoreCompressor().compress_stream(io.BytesIO(b"abc"), io.BytesIO(), level=0, chunk_size=-10)
    with pytest.raises(ValueError):
        compress_parallel_frames(
            io.BytesIO(b"abc"),
            io.BytesIO(),
            compress_chunk_fn=lambda b: b,
            chunk_size=True,  # type: ignore[arg-type]
            threads=2,
            framing="mock",
        )


def test_19_existing_destination_and_source_overwrite_protection(tmp_path: Path) -> None:
    src = tmp_path / "source.txt"
    src.write_bytes(b"original data")

    # Never allow overwriting source directly.
    with pytest.raises(ValueError, match="source"):
        compress_file(src, _make_plan("gzip"), destination=src, overwrite=True)

    # First run succeeds.
    first = compress_file(src, _make_plan("gzip"))
    assert first.output_path.exists()

    # Second run refuses to overwrite by default.
    with pytest.raises(FileExistsError):
        compress_file(src, _make_plan("gzip"))

    # Explicit overwrite=True succeeds cleanly.
    second = compress_file(src, _make_plan("gzip"), overwrite=True)
    assert second.output_path == first.output_path
    assert _decompress_output("gzip", second.output_path.read_bytes()) == b"original data"


def test_20_compression_failure_cleans_up_temp_files(tmp_path: Path) -> None:
    src = tmp_path / "fail.txt"
    src.write_bytes(b"will fail mid-stream " * 50)
    dest = tmp_path / "fail.txt.gz"

    with mock.patch.object(
        GzipCompressor,
        "compress_stream",
        side_effect=CompressionError("simulated mid-stream failure"),
    ):
        with pytest.raises(CompressionError, match="simulated"):
            compress_file(src, _make_plan("gzip"), destination=dest)

    assert not dest.exists()
    assert not Path(f"{dest}.dfc").exists()
    assert list(tmp_path.glob("*.tmp")) == []


def test_21_memory_bounded_reads() -> None:
    class _TrackingReader(io.RawIOBase):
        def __init__(self, data: bytes) -> None:
            self._buf = io.BytesIO(data)
            self.read_sizes: list[int] = []

        def read(self, size: int = -1) -> bytes:
            self.read_sizes.append(size)
            return self._buf.read(size)

    payload = b"bounded read verification\n" * 500
    reader = _TrackingReader(payload)
    out = io.BytesIO()
    chunk_size = 256

    stats = GzipCompressor().compress_stream(reader, out, level=3, chunk_size=chunk_size)  # type: ignore[arg-type]
    assert all(0 < size <= chunk_size for size in reader.read_sizes)
    assert stats.original_size == len(payload)
    assert gzip.decompress(out.getvalue()) == payload


# ---------------------------------------------------------------------------
# End-to-End Pipeline Integration (Detector → Strategy → Compressor)
# ---------------------------------------------------------------------------


def test_detector_strategy_compressor_integration(tmp_path: Path) -> None:
    src = tmp_path / "events.csv"
    rows = ["id,name,value"] + [f"{i},item_{i},{i * 3}" for i in range(100)]
    raw = ("\n".join(rows) + "\n").encode("utf-8")
    src.write_bytes(raw)

    detection = detect_file(src)
    plan = select_strategy(
        detection,
        mode="balanced",
        available_codecs={"store", "gzip", "bz2", "lzma"},
    )
    result = Compressor().compress(src, plan)

    assert result.manifest.codec == plan.codec
    assert _decompress_output(plan.codec, result.output_path.read_bytes()) == raw
    assert result.manifest.original_sha256 == _sha256(raw)


def test_dict_id_rejected_explicitly_without_dict_path(tmp_path: Path) -> None:
    src = tmp_path / "events.ndjson"
    src.write_bytes(b'{"a":1}\n{"a":2}\n')

    for threads in (1, 4):
        plan = _make_plan("zstd", level=3, dict_id="dict-v1", threads=threads)
        with pytest.raises(CompressionError, match="requires a valid dictionary file"):
            compress_file(src, plan, overwrite=True)

    assert not (tmp_path / "events.ndjson.zst").exists()
    assert not (tmp_path / "events.ndjson.zst.dfc").exists()


def test_manifest_write_failure_new_and_overwrite_rollback(tmp_path: Path) -> None:
    src = tmp_path / "report.txt"
    v1_payload = b"version one content\n" * 30
    src.write_bytes(v1_payload)
    dest = tmp_path / "report.txt.gz"
    manifest_path = Path(f"{dest}.dfc")

    # Case 1: New output — manifest write failure removes partial/new output and temp files.
    with mock.patch(
        "dfc.compressor.write_manifest_to_temp",
        side_effect=OSError("disk full writing manifest"),
    ):
        with pytest.raises(OSError, match="disk full"):
            compress_file(src, _make_plan("gzip"), destination=dest)

    assert not dest.exists()
    assert not manifest_path.exists()
    assert list(tmp_path.glob("*.tmp")) == []

    # Establish consistent v1 payload + manifest.
    v1_res = compress_file(src, _make_plan("gzip", level=3), destination=dest)
    v1_bytes = v1_res.output_path.read_bytes()
    v1_manifest_text = v1_res.manifest_path.read_text(encoding="utf-8")

    # Modify source to v2 for overwrite tests.
    v2_payload = b"version two COMPLETELY DIFFERENT content\n" * 40
    src.write_bytes(v2_payload)

    # Case 2: Overwrite — manifest temp write failure leaves v1 payload and v1 manifest intact.
    with mock.patch(
        "dfc.compressor.write_manifest_to_temp",
        side_effect=OSError("temp manifest write error"),
    ):
        with pytest.raises(OSError, match="temp manifest"):
            compress_file(src, _make_plan("gzip", level=6), destination=dest, overwrite=True)

    assert dest.read_bytes() == v1_bytes
    assert manifest_path.read_text(encoding="utf-8") == v1_manifest_text
    assert list(tmp_path.glob("*.tmp")) == []

    # Case 3: Overwrite — manifest os.replace failure restores v1 payload so it still
    # matches the untouched v1 manifest (regression test for overwrite rollback defect).
    real_replace = os.replace

    def fail_manifest_replace(src_arg: os.PathLike[str] | str, dst_arg: os.PathLike[str] | str) -> None:
        if Path(dst_arg) == manifest_path:
            raise PermissionError("manifest locked")
        real_replace(src_arg, dst_arg)

    with mock.patch("dfc.compressor.os.replace", side_effect=fail_manifest_replace):
        with pytest.raises(PermissionError, match="manifest locked"):
            compress_file(src, _make_plan("gzip", level=6), destination=dest, overwrite=True)

    assert dest.read_bytes() == v1_bytes
    assert manifest_path.read_text(encoding="utf-8") == v1_manifest_text
    assert json.loads(manifest_path.read_text(encoding="utf-8"))["original_sha256"] == _sha256(v1_payload)
    assert list(tmp_path.glob("*.tmp")) == []


def test_get_compressor_unknown_codec() -> None:
    with pytest.raises(ValueError, match="Unsupported codec"):
        get_compressor("lz4")
