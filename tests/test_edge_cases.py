"""Edge-case tests for empty, tiny, boundary-sized, special-name, and schema-mismatch inputs."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from dfc import (
    CompressionPlan,
    compress_file,
    compress_folder,
    decompress_file,
    detect_file,
    select_strategy,
    verify_file,
)

HAS_ZSTD = importlib.util.find_spec("zstandard") is not None
HAS_BROTLI = importlib.util.find_spec("brotli") is not None


def _all_available_codecs() -> list[str]:
    codecs = ["store", "gzip", "bz2", "lzma"]
    if HAS_ZSTD:
        codecs.append("zstd")
    if HAS_BROTLI:
        codecs.append("brotli")
    return codecs


def test_empty_file_full_pipeline(tmp_path: Path) -> None:
    src = tmp_path / "empty.txt"
    src.write_bytes(b"")

    det = detect_file(src)
    plan = select_strategy(det, mode="auto")
    comp = compress_file(src, plan)
    v_res = verify_file(comp.manifest_path)
    assert v_res.success is True
    assert v_res.original_size == 0
    assert v_res.restored_size == 0

    restored = tmp_path / "restored_empty.txt"
    decompress_file(comp.output_path, destination=restored)
    assert restored.read_bytes() == b""


@pytest.mark.parametrize("codec", _all_available_codecs())
def test_one_byte_file_all_codecs(tmp_path: Path, codec: str) -> None:
    src = tmp_path / "one_byte.bin"
    src.write_bytes(b"Z")
    level = 0 if codec == "store" else 1
    plan = CompressionPlan(
        codec=codec,
        level=level,
        chunk_size=1,
        threads=1,
        store=(codec == "store"),
        dict_id=None,
        mode="fast",
        reason="1-byte edge case",
        confidence=0.9,
    )
    comp = compress_file(src, plan, destination=tmp_path / f"one.{codec}")
    assert verify_file(comp.manifest_path).success is True
    out = tmp_path / f"one_out.{codec}"
    decompress_file(comp.output_path, destination=out)
    assert out.read_bytes() == b"Z"


@pytest.mark.parametrize("size", [255, 256, 257])
def test_chunk_size_boundary_roundtrip(tmp_path: Path, size: int) -> None:
    src = tmp_path / f"boundary_{size}.bin"
    data = bytes(range(256))[:1] * size if size == 1 else (b"ABCDEFGH" * ((size // 8) + 1))[:size]
    src.write_bytes(data)

    plan = CompressionPlan(
        codec="gzip",
        level=6,
        chunk_size=256,
        threads=1,
        store=False,
        dict_id=None,
        mode="balanced",
        reason="boundary test",
        confidence=0.9,
    )
    comp = compress_file(src, plan)
    assert verify_file(comp.manifest_path).success is True
    out = tmp_path / f"boundary_out_{size}.bin"
    decompress_file(comp.output_path, destination=out)
    assert out.read_bytes() == data


def test_filename_with_spaces_and_unicode(tmp_path: Path) -> None:
    src = tmp_path / "my report café 2026.txt"
    payload = "Résumé UTF-8 content with spaces in filename.\n" * 25
    src.write_text(payload, encoding="utf-8")

    det = detect_file(src)
    plan = select_strategy(det, mode="balanced")
    comp = compress_file(src, plan)
    assert verify_file(comp.manifest_path).success is True

    restored = tmp_path / "restored report café 2026.txt"
    decompress_file(comp.output_path, destination=restored)
    assert restored.read_text(encoding="utf-8") == payload


@pytest.mark.skipif(not HAS_ZSTD, reason="Optional dependency 'zstandard' is not installed")
def test_single_file_verifier_rejects_archive_manifest(tmp_path: Path) -> None:
    folder = tmp_path / "dir"
    folder.mkdir()
    (folder / "a.txt").write_text("hello", encoding="utf-8")
    arc = compress_folder(folder, level=3)

    v_res = verify_file(arc.manifest_path)
    assert v_res.success is False
    assert any("invalid manifest" in e.lower() for e in v_res.errors)
