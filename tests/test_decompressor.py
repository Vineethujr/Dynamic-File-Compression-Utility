"""Unit and real-codec integration tests for Step 6 unified decompression."""

from __future__ import annotations

import hashlib
import importlib.util
import io
import json
from pathlib import Path
from unittest import mock

import pytest

from dfc.compressor import compress_file
from dfc.decompressor import DecompressionResult, Decompressor, decompress_file
from dfc.decompressors import (
    BrotliDecompressor,
    CodecUnavailableError,
    DecompressionError,
    GzipDecompressor,
    ZstdDecompressor,
    get_decompressor,
)
from dfc.dictionary_trainer import DictionaryError, train_dictionary
from dfc.manifest import ManifestValidationError
from dfc.strategy import CompressionPlan

HAS_ZSTD = importlib.util.find_spec("zstandard") is not None
HAS_BROTLI = importlib.util.find_spec("brotli") is not None


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _plan(
    codec: str,
    *,
    level: int | None = None,
    chunk_size: int = 8192,
    threads: int = 1,
    dict_id: str | None = None,
) -> CompressionPlan:
    defaults = {"store": 0, "gzip": 6, "bz2": 6, "lzma": 6, "zstd": 3, "brotli": 4}
    return CompressionPlan(
        codec=codec,
        level=defaults[codec] if level is None else level,
        chunk_size=chunk_size,
        threads=threads,
        store=(codec == "store"),
        dict_id=dict_id,
        mode="balanced",
        reason="step 6 test plan",
        confidence=0.95,
    )


def _train_log_dict(tmp_path: Path, name: str = "logs") -> tuple[Path, int, bytes]:
    corpus_dir = tmp_path / f"{name}_corpus"
    corpus_dir.mkdir(parents=True, exist_ok=True)
    files: list[Path] = []
    for f_idx in range(8):
        text = "".join(
            f"2026-12-28T10:{f_idx:02d}:{i % 60:02d}Z INFO svc=dfc-{name} "
            f"route=/api/v1/items/{i} status=200 latency_ms={5 + i}\n"
            for i in range(45)
        )
        path = corpus_dir / f"{name}_{f_idx}.log"
        path.write_bytes(text.encode("utf-8"))
        files.append(path)

    dict_path = tmp_path / f"{name}.dict"
    trained = train_dictionary(
        files,
        dict_size=8192,
        sample_size=2048,
        max_samples=150,
        output_path=dict_path,
    )
    return dict_path, trained.dict_id, b"".join(p.read_bytes() for p in files)


# ---------------------------------------------------------------------------
# 1–3, 7–8: Stdlib and store round trips + empty file decompression
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("codec", ["gzip", "bz2", "lzma", "store"])
def test_01_02_03_07_stdlib_and_store_round_trip(tmp_path: Path, codec: str) -> None:
    payload = ("DFC Step 6 round-trip line.\n" * 120).encode("utf-8")
    src = tmp_path / "notes.txt"
    src.write_bytes(payload)

    comp = compress_file(src, _plan(codec, chunk_size=512))
    restored = tmp_path / f"restored_{codec}.txt"
    res = decompress_file(comp.output_path, destination=restored)

    assert isinstance(res, DecompressionResult)
    assert res.codec == codec
    assert res.restored_size == len(payload)
    assert res.source_size == comp.output_path.stat().st_size
    assert res.sha256 == _sha256(payload)
    assert res.dictionary_used is False
    assert restored.read_bytes() == payload
    # Compressed source file preserved untouched.
    assert comp.output_path.exists()
    assert comp.output_path.stat().st_size == res.source_size


@pytest.mark.parametrize("codec", ["gzip", "bz2", "lzma", "store"])
def test_08_empty_file_decompression_stdlib_and_store(tmp_path: Path, codec: str) -> None:
    src = tmp_path / "empty.bin"
    src.write_bytes(b"")

    comp = compress_file(src, _plan(codec, chunk_size=1024))
    restored = tmp_path / f"restored_empty_{codec}.bin"
    res = decompress_file(comp.output_path, destination=restored)

    assert restored.read_bytes() == b""
    assert res.restored_size == 0
    assert res.sha256 == _sha256(b"")


# ---------------------------------------------------------------------------
# 4–6, 8: Real optional codecs (Zstd serial, Zstd parallel, Brotli)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not HAS_ZSTD, reason="Optional dependency 'zstandard' is not installed")
def test_04_05_zstd_serial_and_parallel_round_trip(tmp_path: Path) -> None:
    payload = b"".join(f"event-{i:06d} status=ok payload=abcdef\n".encode() for i in range(4000))
    src = tmp_path / "events.log"
    src.write_bytes(payload)

    # Serial
    comp_s = compress_file(src, _plan("zstd", chunk_size=16 * 1024, threads=1))
    out_s = tmp_path / "serial.log"
    res_s = decompress_file(comp_s.output_path, destination=out_s)
    assert res_s.codec == "zstd"
    assert out_s.read_bytes() == payload
    assert res_s.sha256 == _sha256(payload)

    # Parallel multi-frame
    comp_p = compress_file(
        src,
        _plan("zstd", chunk_size=16 * 1024, threads=4),
        destination=tmp_path / "parallel.zst",
    )
    assert comp_p.stats.parallel_used is True
    out_p = tmp_path / "parallel.log"
    res_p = decompress_file(comp_p.output_path, destination=out_p)
    assert out_p.read_bytes() == payload
    assert res_p.sha256 == _sha256(payload)

    # Empty Zstd
    empty = tmp_path / "empty.log"
    empty.write_bytes(b"")
    comp_e = compress_file(empty, _plan("zstd", chunk_size=1024, threads=4))
    out_e = tmp_path / "empty_out.log"
    res_e = decompress_file(comp_e.output_path, destination=out_e)
    assert out_e.read_bytes() == b""
    assert res_e.restored_size == 0


@pytest.mark.skipif(not HAS_BROTLI, reason="Optional dependency 'brotli' is not installed")
def test_06_brotli_round_trip_and_empty(tmp_path: Path) -> None:
    payload = b"<html><body><p>Brotli streaming test</p></body></html>\n" * 200
    src = tmp_path / "page.html"
    src.write_bytes(payload)

    comp = compress_file(src, _plan("brotli", chunk_size=1024))
    out = tmp_path / "page_restored.html"
    res = decompress_file(comp.output_path, destination=out)
    assert res.codec == "brotli"
    assert out.read_bytes() == payload
    assert res.sha256 == _sha256(payload)

    empty = tmp_path / "empty.html"
    empty.write_bytes(b"")
    comp_e = compress_file(empty, _plan("brotli", chunk_size=1024))
    out_e = tmp_path / "empty_restored.html"
    res_e = decompress_file(comp_e.output_path, destination=out_e)
    assert out_e.read_bytes() == b""
    assert res_e.restored_size == 0


# ---------------------------------------------------------------------------
# 9–14: Large streaming, overwrite protection, corruption, unsupported, missing
# ---------------------------------------------------------------------------


def test_09_large_file_bounded_streaming(tmp_path: Path) -> None:
    payload = ("2026-12-28 INFO service=dfc msg=streaming_check\n" * 30000).encode("utf-8")
    src = tmp_path / "large.log"
    src.write_bytes(payload)

    comp = compress_file(src, _plan("gzip", level=3, chunk_size=64 * 1024))
    read_sizes: list[int] = []
    real_read_size = 4096

    class _TrackingReader(io.RawIOBase):
        def __init__(self, path: Path) -> None:
            self._handle = path.open("rb")

        def read(self, size: int = -1) -> bytes:
            read_sizes.append(size)
            return self._handle.read(size)

        def close(self) -> None:
            self._handle.close()
            super().close()

    dst = io.BytesIO()
    with _TrackingReader(comp.output_path) as reader:
        stats = GzipDecompressor().decompress_stream(reader, dst, chunk_size=real_read_size)  # type: ignore[arg-type]

    assert all(0 < size <= real_read_size for size in read_sizes)
    assert stats.restored_size == len(payload)
    assert dst.getvalue() == payload


def test_10_11_existing_destination_protection_and_overwrite(tmp_path: Path) -> None:
    src = tmp_path / "doc.txt"
    src.write_bytes(b"hello safety")
    comp = compress_file(src, _plan("gzip"))

    # Default destination would be src (already exists) -> refused.
    with pytest.raises(FileExistsError):
        decompress_file(comp.output_path)

    # Never allow overwriting compressed source directly.
    with pytest.raises(ValueError, match="compressed source"):
        decompress_file(comp.output_path, destination=comp.output_path, overwrite=True)

    # Explicit overwrite=True replaces existing destination atomically.
    src.write_bytes(b"stale content")
    res = decompress_file(comp.output_path, overwrite=True)
    assert res.output_path == src
    assert src.read_bytes() == b"hello safety"


@pytest.mark.parametrize(
    "codec",
    ["gzip", "bz2", "lzma"] + (["zstd"] if HAS_ZSTD else []) + (["brotli"] if HAS_BROTLI else []),
)
def test_12_corrupted_truncated_compressed_file_cleans_temp(tmp_path: Path, codec: str) -> None:
    src = tmp_path / "data.txt"
    src.write_bytes(b"payload data to corrupt\n" * 100)
    comp = compress_file(src, _plan(codec, chunk_size=512))

    raw = comp.output_path.read_bytes()
    corrupt_path = tmp_path / f"corrupt_{codec}.bin"
    corrupt_path.write_bytes(raw[:-4])
    dest = tmp_path / f"out_{codec}.txt"

    with pytest.raises(DecompressionError):
        decompress_file(corrupt_path, destination=dest, codec=codec)

    assert not dest.exists()
    assert list(tmp_path.glob("*.tmp")) == []


def test_13_unsupported_codec(tmp_path: Path) -> None:
    src = tmp_path / "file.lz4"
    src.write_bytes(b"data")
    with pytest.raises(ValueError, match="Unsupported codec"):
        decompress_file(src, destination=tmp_path / "out.txt", codec="lz4")
    with pytest.raises(ValueError, match="Unsupported codec"):
        get_decompressor("lz4")


def test_14_missing_optional_dependencies(tmp_path: Path) -> None:
    src = tmp_path / "a.zst"
    src.write_bytes(b"dummy")
    with mock.patch.object(ZstdDecompressor, "is_available", return_value=False):
        with pytest.raises(CodecUnavailableError, match="not available"):
            decompress_file(src, destination=tmp_path / "out.txt", codec="zstd")

    br = tmp_path / "a.br"
    br.write_bytes(b"dummy")
    with mock.patch.object(BrotliDecompressor, "is_available", return_value=False):
        with pytest.raises(CodecUnavailableError, match="not available"):
            decompress_file(br, destination=tmp_path / "out.txt", codec="brotli")


def test_extension_fallback_without_manifest(tmp_path: Path) -> None:
    src = tmp_path / "plain.txt"
    src.write_bytes(b"no sidecar manifest here\n" * 10)
    comp = compress_file(src, _plan("gzip"))
    comp.manifest_path.unlink()

    out_dir = tmp_path / "extracted"
    out_dir.mkdir()
    moved = out_dir / "plain.txt.gz"
    moved.write_bytes(comp.output_path.read_bytes())

    res = decompress_file(moved)
    assert res.codec == "gzip"
    assert res.output_path == out_dir / "plain.txt"
    assert res.output_path.read_bytes() == src.read_bytes()


def test_manifest_path_traversal_rejected(tmp_path: Path) -> None:
    compressed = tmp_path / "evil.gz"
    compressed.write_bytes(b"dummy")
    evil_manifest = tmp_path / "evil.gz.dfc"
    evil_manifest.write_text(
        json.dumps(
            {
                "schema_name": "dfc.manifest",
                "schema_version": "1.0.0",
                "source_filename": "../../etc/passwd",
                "output_filename": "evil.gz",
                "original_size": 1,
                "compressed_size": 5,
                "codec": "gzip",
                "level": 6,
                "original_sha256": "0" * 64,
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ManifestValidationError, match="path separators"):
        Decompressor().decompress(compressed)


# ---------------------------------------------------------------------------
# 15–19: Dictionary-backed Zstandard decompression
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not HAS_ZSTD, reason="Optional dependency 'zstandard' is not installed")
def test_15_16_serial_and_parallel_dictionary_decompression(tmp_path: Path) -> None:
    dict_path, dict_id, raw = _train_log_dict(tmp_path, "dict_rt")
    src = tmp_path / "logs.log"
    src.write_bytes(raw * 3)

    # Serial
    comp_s = compress_file(
        src,
        _plan("zstd", chunk_size=8192, threads=1, dict_id=str(dict_id)),
        destination=tmp_path / "s.zst",
        dict_path=dict_path,
    )
    out_s = tmp_path / "s_out.log"
    res_s = decompress_file(comp_s.output_path, destination=out_s, dict_path=dict_path)
    assert res_s.dictionary_used is True
    assert res_s.dict_id == str(dict_id)
    assert out_s.read_bytes() == raw * 3

    # Parallel multi-frame
    comp_p = compress_file(
        src,
        _plan("zstd", chunk_size=8192, threads=4, dict_id=str(dict_id)),
        destination=tmp_path / "p.zst",
        dict_path=dict_path,
    )
    assert comp_p.stats.parallel_used is True
    out_p = tmp_path / "p_out.log"
    res_p = decompress_file(comp_p.output_path, destination=out_p, dict_path=dict_path)
    assert res_p.dictionary_used is True
    assert res_p.dict_id == str(dict_id)
    assert out_p.read_bytes() == raw * 3


@pytest.mark.skipif(not HAS_ZSTD, reason="Optional dependency 'zstandard' is not installed")
def test_17_18_19_missing_incorrect_and_mismatched_dictionary(tmp_path: Path) -> None:
    dict_a, dict_a_id, raw = _train_log_dict(tmp_path, "alpha")
    dict_b, dict_b_id, _ = _train_log_dict(tmp_path, "beta")
    assert dict_a_id != dict_b_id

    src = tmp_path / "alpha.log"
    src.write_bytes(raw)
    comp = compress_file(
        src,
        _plan("zstd", chunk_size=8192, threads=1, dict_id=str(dict_a_id)),
        dict_path=dict_a,
    )
    dest = tmp_path / "restored.log"

    # 17: Missing dict_path when manifest requires a dictionary.
    with pytest.raises(DictionaryError, match="requires Zstandard dictionary"):
        decompress_file(comp.output_path, destination=dest)
    assert not dest.exists()

    # 18: Incorrect (non-existent path) dictionary.
    with pytest.raises(FileNotFoundError):
        decompress_file(comp.output_path, destination=dest, dict_path=tmp_path / "nope.dict")
    assert not dest.exists()

    # 19: Wrong trained dictionary -> ID mismatch.
    with pytest.raises(DictionaryError, match="Dictionary ID mismatch"):
        decompress_file(comp.output_path, destination=dest, dict_path=dict_b)
    assert not dest.exists()

    # Even without manifest, decompressing with wrong dict fails loudly.
    comp.manifest_path.unlink()
    with pytest.raises(DecompressionError):
        decompress_file(comp.output_path, destination=dest, codec="zstd", dict_path=dict_b)
    assert not dest.exists()
    assert list(tmp_path.glob("*.tmp")) == []


@pytest.mark.skipif(not HAS_ZSTD, reason="Optional dependency 'zstandard' is not installed")
def test_zstd_trailing_garbage_empty_input_and_incomplete_final_frame() -> None:
    import zstandard

    f0 = zstandard.ZstdCompressor().compress(b"")
    f1 = zstandard.ZstdCompressor().compress(b"first frame payload")
    f2 = zstandard.ZstdCompressor().compress(b"second frame payload")

    # Empty frame and mixed empty+data concatenated frames succeed.
    out_empty = io.BytesIO()
    s0 = ZstdDecompressor().decompress_stream(io.BytesIO(f0), out_empty, chunk_size=16)
    assert out_empty.getvalue() == b""
    assert s0.restored_size == 0

    out_mix = io.BytesIO()
    ZstdDecompressor().decompress_stream(io.BytesIO(f0 + f1 + f0 + f2), out_mix, chunk_size=16)
    assert out_mix.getvalue() == b"first frame payloadsecond frame payload"

    # Empty input, trailing garbage, trailing zero byte, and truncated final frame all fail.
    for bad in (b"", f1 + b"GARBAGE", f1 + b"\x00", f1 + f2[:-2]):
        with pytest.raises(DecompressionError):
            ZstdDecompressor().decompress_stream(io.BytesIO(bad), io.BytesIO(), chunk_size=16)


@pytest.mark.skipif(not HAS_BROTLI, reason="Optional dependency 'brotli' is not installed")
def test_brotli_trailing_garbage_and_empty_input() -> None:
    import brotli

    valid = brotli.compress(b"hello brotli stream")
    for bad in (b"", valid[:-2], valid + b"GARBAGE", valid + b"\x00"):
        with pytest.raises(DecompressionError):
            BrotliDecompressor().decompress_stream(io.BytesIO(bad), io.BytesIO(), chunk_size=16)


def test_failed_overwrite_decompression_preserves_existing_destination(tmp_path: Path) -> None:
    corrupt = tmp_path / "broken.gz"
    corrupt.write_bytes(b"\x1f\x8b\x08\x00truncated")
    dest = tmp_path / "existing.txt"
    dest.write_bytes(b"precious existing content")

    with pytest.raises(DecompressionError):
        decompress_file(corrupt, destination=dest, codec="gzip", overwrite=True)

    assert dest.read_bytes() == b"precious existing content"
    assert list(tmp_path.glob("*.tmp")) == []
