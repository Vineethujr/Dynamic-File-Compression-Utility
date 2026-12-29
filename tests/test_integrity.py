"""Focused integrity, tampering, and failure-cleanup tests across DFC."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from dfc import (
    CompressionPlan,
    compress_file,
    compress_folder,
    decompress_file,
    train_dictionary,
    verify_archive,
    verify_file,
)
from dfc.decompressors import DecompressionError
from dfc.dictionary_trainer import DictionaryError

HAS_ZSTD = importlib.util.find_spec("zstandard") is not None
HAS_BROTLI = importlib.util.find_spec("brotli") is not None


def _plan(codec: str, *, dict_id: str | None = None, chunk_size: int = 4096) -> CompressionPlan:
    levels = {"store": 0, "gzip": 6, "bz2": 6, "lzma": 6, "zstd": 3, "brotli": 4}
    return CompressionPlan(
        codec=codec,
        level=levels[codec],
        chunk_size=chunk_size,
        threads=1,
        store=(codec == "store"),
        dict_id=dict_id,
        mode="balanced",
        reason="integrity test",
        confidence=0.95,
    )


def test_store_tampered_byte_caught_by_sha256(tmp_path: Path) -> None:
    src = tmp_path / "raw.bin"
    src.write_bytes(b"ABCDEFGHIJ" * 50)
    comp = compress_file(src, _plan("store"))

    # Flip one byte inside stored file (compressed size stays identical).
    data = bytearray(comp.output_path.read_bytes())
    data[20] ^= 0x01
    comp.output_path.write_bytes(bytes(data))

    res = verify_file(comp.manifest_path)
    assert res.success is False
    assert res.compressed_size_match is True
    assert res.size_match is True
    assert res.checksum_match is False
    assert list(tmp_path.glob("*.tmp")) == []


@pytest.mark.skipif(not HAS_BROTLI, reason="Optional dependency 'brotli' is not installed")
def test_brotli_literal_bit_flip_caught_by_manifest_sha256(tmp_path: Path) -> None:
    import brotli

    # Build a small stream containing literal uncompressed bytes; mutate payload.
    src = tmp_path / "msg.txt"
    src.write_bytes(b"hello brotli integrity check")
    compressed = brotli.compress(src.read_bytes(), quality=0)
    comp = compress_file(src, _plan("brotli"))
    # Mutate compressed payload directly; either decoder rejects or SHA-256 catches it.
    mutated = bytearray(compressed)
    mutated[len(mutated) // 2] ^= 0x01
    comp.output_path.write_bytes(bytes(mutated))

    res = verify_file(comp.manifest_path)
    assert res.success is False
    assert res.checksum_match is False
    assert list(tmp_path.glob("*.tmp")) == []


@pytest.mark.parametrize(
    "codec",
    ["gzip", "bz2", "lzma"] + (["zstd"] if HAS_ZSTD else []) + (["brotli"] if HAS_BROTLI else []),
)
def test_incomplete_stream_rejected_and_temp_cleaned(tmp_path: Path, codec: str) -> None:
    src = tmp_path / "payload.log"
    src.write_bytes(b"2026-12-28 INFO event=integrity\n" * 120)
    comp = compress_file(src, _plan(codec))

    raw = comp.output_path.read_bytes()
    comp.output_path.write_bytes(raw[: len(raw) // 2])

    res = verify_file(comp.manifest_path)
    assert res.success is False
    assert res.compressed_size_match is False
    assert any("compressed-size mismatch" in e.lower() for e in res.errors)
    assert list(tmp_path.glob("*.tmp")) == []

    dest = tmp_path / "should_not_exist.log"
    with pytest.raises(DecompressionError):
        decompress_file(comp.output_path, destination=dest, codec=codec)
    assert not dest.exists()
    assert list(tmp_path.glob("*.tmp")) == []


@pytest.mark.parametrize("tamper_field", ["original_sha256", "original_size", "compressed_size"])
def test_manifest_field_tampering_detected(tmp_path: Path, tamper_field: str) -> None:
    src = tmp_path / "data.txt"
    src.write_bytes(b"tamper detection text\n" * 40)
    comp = compress_file(src, _plan("gzip"))

    mf = json.loads(comp.manifest_path.read_text(encoding="utf-8"))
    if tamper_field == "original_sha256":
        mf[tamper_field] = "0" * 64
    else:
        mf[tamper_field] += 1
    comp.manifest_path.write_text(json.dumps(mf), encoding="utf-8")

    res = verify_file(comp.manifest_path)
    assert res.success is False
    assert len(res.errors) >= 1
    assert list(tmp_path.glob("*.tmp")) == []


def test_missing_manifest_missing_file_and_unsupported_codec(tmp_path: Path) -> None:
    assert verify_file(tmp_path / "no_manifest.dfc").success is False

    src = tmp_path / "item.txt"
    src.write_bytes(b"item data")
    comp = compress_file(src, _plan("gzip"))
    comp.output_path.unlink()
    missing_res = verify_file(comp.manifest_path)
    assert missing_res.success is False
    assert any("missing compressed" in e.lower() for e in missing_res.errors)

    bad_mf = tmp_path / "bad_codec.dfc"
    payload = tmp_path / "bad.foo"
    payload.write_bytes(b"1234")
    bad_mf.write_text(
        json.dumps(
            {
                "schema_name": "dfc.manifest",
                "schema_version": "1.0.0",
                "source_filename": "item.txt",
                "output_filename": "bad.foo",
                "original_size": 4,
                "compressed_size": 4,
                "codec": "unknown_codec",
                "level": 1,
                "original_sha256": "0" * 64,
            }
        ),
        encoding="utf-8",
    )
    bad_res = verify_file(bad_mf)
    assert bad_res.success is False
    assert any("unsupported codec" in e.lower() for e in bad_res.errors)


@pytest.mark.skipif(not HAS_ZSTD, reason="Optional dependency 'zstandard' is not installed")
def test_dictionary_missing_and_wrong_id_on_verify_and_decompress(tmp_path: Path) -> None:
    def make_dict(tag: str) -> tuple[Path, int, bytes]:
        cdir = tmp_path / f"c_{tag}"
        cdir.mkdir()
        paths = []
        for i in range(8):
            p = cdir / f"{tag}_{i}.log"
            p.write_bytes(
                "".join(f"2026-12-28 INFO tag={tag} row={j} status=200\n" for j in range(50)).encode()
            )
            paths.append(p)
        out = tmp_path / f"{tag}.dict"
        td = train_dictionary(paths, dict_size=8192, sample_size=2048, max_samples=120, output_path=out)
        return out, td.dict_id, paths[0].read_bytes()

    dict_a, id_a, raw_a = make_dict("alpha")
    dict_b, _, _ = make_dict("beta")

    src = tmp_path / "alpha.log"
    src.write_bytes(raw_a * 2)
    comp = compress_file(src, _plan("zstd", dict_id=str(id_a)), dict_path=dict_a)

    assert verify_file(comp.manifest_path).success is False
    assert verify_file(comp.manifest_path, dict_path=dict_b).success is False
    assert verify_file(comp.manifest_path, dict_path=dict_a).success is True

    dest = tmp_path / "restored.log"
    with pytest.raises(DictionaryError):
        decompress_file(comp.output_path, destination=dest)
    with pytest.raises(DictionaryError):
        decompress_file(comp.output_path, destination=dest, dict_path=dict_b)
    assert not dest.exists()
    assert list(tmp_path.glob("*.tmp")) == []


@pytest.mark.skipif(not HAS_ZSTD, reason="Optional dependency 'zstandard' is not installed")
def test_archive_manifest_tampering_detected(tmp_path: Path) -> None:
    folder = tmp_path / "bundle"
    folder.mkdir()
    (folder / "f.txt").write_text("archive integrity test\n" * 20, encoding="utf-8")
    res = compress_folder(folder, level=3)

    # Tamper tar_sha256 only.
    data = json.loads(res.manifest_path.read_text(encoding="utf-8"))
    orig_tar = data["tar_sha256"]
    data["tar_sha256"] = "f" * 64
    res.manifest_path.write_text(json.dumps(data), encoding="utf-8")
    v_tar = verify_archive(res.manifest_path)
    assert v_tar.success is False
    assert v_tar.archive_checksum_match is True
    assert v_tar.tar_checksum_match is False

    # Restore tar_sha256, tamper archive_sha256 only.
    data["tar_sha256"] = orig_tar
    data["archive_sha256"] = "e" * 64
    res.manifest_path.write_text(json.dumps(data), encoding="utf-8")
    v_arc = verify_archive(res.manifest_path)
    assert v_arc.success is False
    assert v_arc.archive_checksum_match is False
    assert v_arc.tar_checksum_match is True
