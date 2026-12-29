"""Unit and real-codec integration tests for Step 6 manifest-based verification."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from dfc.compressor import compress_file
from dfc.dictionary_trainer import train_dictionary
from dfc.strategy import CompressionPlan
from dfc.verifier import VerificationResult, verify_file

HAS_ZSTD = importlib.util.find_spec("zstandard") is not None
HAS_BROTLI = importlib.util.find_spec("brotli") is not None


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
        reason="step 6 verifier test",
        confidence=0.95,
    )


def _train_dict(tmp_path: Path, name: str = "verify") -> tuple[Path, int, bytes]:
    corpus_dir = tmp_path / f"{name}_corpus"
    corpus_dir.mkdir(parents=True, exist_ok=True)
    files: list[Path] = []
    for f_idx in range(8):
        text = "".join(
            f"2026-12-28T11:{f_idx:02d}:{i % 60:02d}Z INFO svc={name} req={i} status=200\n"
            for i in range(45)
        )
        p = corpus_dir / f"{name}_{f_idx}.log"
        p.write_bytes(text.encode("utf-8"))
        files.append(p)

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
# 20, 27–29: Valid verification, temp cleanup, store, dictionary-backed
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "codec",
    ["gzip", "bz2", "lzma", "store"]
    + (["zstd"] if HAS_ZSTD else [])
    + (["brotli"] if HAS_BROTLI else []),
)
def test_20_27_28_valid_manifest_and_temp_cleanup(tmp_path: Path, codec: str) -> None:
    payload = ("verification payload line\n" * 100).encode("utf-8")
    src = tmp_path / "data.txt"
    src.write_bytes(payload)

    comp = compress_file(src, _plan(codec, chunk_size=512))
    result = verify_file(comp.manifest_path)

    assert isinstance(result, VerificationResult)
    assert result.success is True
    assert result.codec == codec
    assert result.original_size == len(payload)
    assert result.restored_size == len(payload)
    assert result.expected_sha256 == comp.manifest.original_sha256
    assert result.actual_sha256 == comp.manifest.original_sha256
    assert result.checksum_match is True
    assert result.size_match is True
    assert result.compressed_size_match is True
    assert result.expected_compressed_size == comp.output_path.stat().st_size
    assert result.actual_compressed_size == comp.output_path.stat().st_size
    assert result.dictionary_used is False
    assert result.errors == []
    # Temporary restored verification file must always be removed.
    assert list(tmp_path.glob("*.tmp")) == []


@pytest.mark.skipif(not HAS_ZSTD, reason="Optional dependency 'zstandard' is not installed")
def test_29_verify_dictionary_backed_serial_and_parallel(tmp_path: Path) -> None:
    dict_a, dict_a_id, raw = _train_dict(tmp_path, "alpha")
    dict_b, _, _ = _train_dict(tmp_path, "beta")

    src = tmp_path / "events.log"
    src.write_bytes(raw * 3)

    for threads, name in ((1, "serial.zst"), (4, "parallel.zst")):
        comp = compress_file(
            src,
            _plan("zstd", chunk_size=8192, threads=threads, dict_id=str(dict_a_id)),
            destination=tmp_path / name,
            dict_path=dict_a,
        )

        ok = verify_file(comp.manifest_path, dict_path=dict_a)
        assert ok.success is True
        assert ok.dictionary_used is True
        assert ok.checksum_match is True
        assert ok.size_match is True
        assert ok.errors == []

        # Missing dictionary fails cleanly.
        missing = verify_file(comp.manifest_path)
        assert missing.success is False
        assert any("dictionary" in err.lower() for err in missing.errors)

        # Wrong dictionary fails cleanly.
        wrong = verify_file(comp.manifest_path, dict_path=dict_b)
        assert wrong.success is False
        assert any("mismatch" in err.lower() for err in wrong.errors)

    assert list(tmp_path.glob("*.tmp")) == []


# ---------------------------------------------------------------------------
# 21–26: Checksum mismatch, size mismatch, missing output/manifest,
#        invalid manifest, corrupted compressed data
# ---------------------------------------------------------------------------


def test_21_incorrect_checksum(tmp_path: Path) -> None:
    src = tmp_path / "file.txt"
    src.write_bytes(b"checksum test content\n" * 20)
    comp = compress_file(src, _plan("gzip"))

    data = json.loads(comp.manifest_path.read_text(encoding="utf-8"))
    data["original_sha256"] = "a" * 64
    comp.manifest_path.write_text(json.dumps(data), encoding="utf-8")

    result = verify_file(comp.manifest_path)
    assert result.success is False
    assert result.size_match is True
    assert result.checksum_match is False
    assert any("checksum" in err.lower() for err in result.errors)
    assert list(tmp_path.glob("*.tmp")) == []


def test_22_incorrect_original_size(tmp_path: Path) -> None:
    src = tmp_path / "file.txt"
    src.write_bytes(b"size test content\n" * 20)
    comp = compress_file(src, _plan("gzip"))

    data = json.loads(comp.manifest_path.read_text(encoding="utf-8"))
    data["original_size"] += 10
    comp.manifest_path.write_text(json.dumps(data), encoding="utf-8")

    result = verify_file(comp.manifest_path)
    assert result.success is False
    assert result.size_match is False
    assert result.checksum_match is True
    assert any("size" in err.lower() for err in result.errors)
    assert list(tmp_path.glob("*.tmp")) == []


def test_23_missing_compressed_output(tmp_path: Path) -> None:
    src = tmp_path / "file.txt"
    src.write_bytes(b"will delete compressed output")
    comp = compress_file(src, _plan("gzip"))
    comp.output_path.unlink()

    result = verify_file(comp.manifest_path)
    assert result.success is False
    assert any("missing compressed" in err.lower() for err in result.errors)


def test_24_missing_manifest(tmp_path: Path) -> None:
    result = verify_file(tmp_path / "does_not_exist.dfc")
    assert result.success is False
    assert result.codec is None
    assert any("missing manifest" in err.lower() for err in result.errors)


def test_25_invalid_manifest_and_path_traversal(tmp_path: Path) -> None:
    # Malformed JSON
    bad_json = tmp_path / "bad.dfc"
    bad_json.write_text("{not valid json", encoding="utf-8")
    res_json = verify_file(bad_json)
    assert res_json.success is False
    assert any("invalid manifest" in err.lower() for err in res_json.errors)

    # Path traversal attempt in output_filename
    traversal = tmp_path / "traversal.dfc"
    traversal.write_text(
        json.dumps(
            {
                "schema_name": "dfc.manifest",
                "schema_version": "1.0.0",
                "source_filename": "ok.txt",
                "output_filename": "../secret.gz",
                "original_size": 10,
                "compressed_size": 10,
                "codec": "gzip",
                "level": 6,
                "original_sha256": "0" * 64,
            }
        ),
        encoding="utf-8",
    )
    res_trav = verify_file(traversal)
    assert res_trav.success is False
    assert any("invalid manifest" in err.lower() for err in res_trav.errors)

    # Unsupported codec inside manifest
    bad_codec = tmp_path / "bad_codec.dfc"
    target = tmp_path / "file.lz4"
    target.write_bytes(b"data")
    bad_codec.write_text(
        json.dumps(
            {
                "schema_name": "dfc.manifest",
                "schema_version": "1.0.0",
                "source_filename": "ok.txt",
                "output_filename": "file.lz4",
                "original_size": 4,
                "compressed_size": 4,
                "codec": "lz4",
                "level": 1,
                "original_sha256": "0" * 64,
            }
        ),
        encoding="utf-8",
    )
    res_codec = verify_file(bad_codec)
    assert res_codec.success is False
    assert any("unsupported codec" in err.lower() for err in res_codec.errors)


def test_26_corrupted_compressed_data(tmp_path: Path) -> None:
    src = tmp_path / "data.log"
    src.write_bytes(b"important log data\n" * 60)
    comp = compress_file(src, _plan("gzip"))

    # Truncate compressed file to simulate corruption.
    comp.output_path.write_bytes(comp.output_path.read_bytes()[:-5])

    result = verify_file(comp.manifest_path)
    assert result.success is False
    assert result.checksum_match is False
    assert result.compressed_size_match is False
    assert any("compressed-size mismatch" in err.lower() for err in result.errors)
    assert any("corrupted" in err.lower() for err in result.errors)
    assert list(tmp_path.glob("*.tmp")) == []


def test_compressed_size_mismatch_detected(tmp_path: Path) -> None:
    src = tmp_path / "file.txt"
    src.write_bytes(b"compressed size validation content\n" * 20)
    comp = compress_file(src, _plan("gzip"))

    data = json.loads(comp.manifest_path.read_text(encoding="utf-8"))
    data["compressed_size"] += 7
    comp.manifest_path.write_text(json.dumps(data), encoding="utf-8")

    result = verify_file(comp.manifest_path)
    assert result.success is False
    assert result.compressed_size_match is False
    assert result.size_match is True
    assert result.checksum_match is True
    assert result.expected_compressed_size == comp.output_path.stat().st_size + 7
    assert result.actual_compressed_size == comp.output_path.stat().st_size
    assert any("compressed-size mismatch" in err.lower() for err in result.errors)
    assert list(tmp_path.glob("*.tmp")) == []


def test_verification_result_is_json_serializable(tmp_path: Path) -> None:
    src = tmp_path / "ok.txt"
    src.write_bytes(b"hello")
    comp = compress_file(src, _plan("store"))
    result = verify_file(comp.manifest_path)
    parsed = json.loads(json.dumps(result.to_dict()))
    assert parsed["success"] is True
    assert parsed["codec"] == "store"
