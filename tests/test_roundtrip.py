"""End-to-end lossless round-trip tests across content types, modes, archives, and dicts."""

from __future__ import annotations

import gzip
import importlib.util
import io
import json
import os
import tarfile
from pathlib import Path

import pytest

from dfc import (
    CompressionPlan,
    compress_file,
    compress_folder,
    decompress_file,
    detect_file,
    select_strategy,
    train_dictionary,
    verify_archive,
    verify_file,
)
from dfc.decompressors.zstd_decompressor import ZstdDecompressor

HAS_ZSTD = importlib.util.find_spec("zstandard") is not None
HAS_BROTLI = importlib.util.find_spec("brotli") is not None


def _full_pipeline_roundtrip(
    src: Path,
    tmp_path: Path,
    *,
    mode: str = "auto",
    codec: str | None = None,
    level: int | None = None,
    chunk_size: int | None = None,
    threads: int | None = None,
    dict_path: Path | None = None,
    dict_id: str | None = None,
) -> tuple[bytes, str]:
    original = src.read_bytes()
    detection = detect_file(src)
    plan = select_strategy(
        detection,
        mode=mode,
        codec=codec,
        level=level,
        chunk_size=chunk_size,
        threads=threads,
        dict_id=dict_id,
    )
    comp = compress_file(src, plan, dict_path=dict_path)
    verification = verify_file(comp.manifest_path, dict_path=dict_path)
    assert verification.success is True, verification.errors
    assert verification.checksum_match is True
    assert verification.size_match is True
    assert verification.compressed_size_match is True

    restored = tmp_path / f"restored_{src.name}"
    dec = decompress_file(comp.output_path, destination=restored, dict_path=dict_path)
    assert restored.read_bytes() == original
    assert dec.sha256 == comp.manifest.original_sha256
    assert src.read_bytes() == original
    return original, comp.manifest.codec


@pytest.mark.parametrize("mode", ["auto", "fast", "balanced", "max"])
def test_log_file_roundtrip_across_modes(tmp_path: Path, mode: str) -> None:
    src = tmp_path / f"service_{mode}.log"
    lines = [
        f"2026-12-28T10:00:{i % 60:02d}Z INFO service=dfc worker={i % 4} "
        f"request_id=req-{i:05d} latency_ms={10 + (i % 90)} status=200\n"
        for i in range(400)
    ]
    src.write_bytes("".join(lines).encode("utf-8"))

    _full_pipeline_roundtrip(src, tmp_path, mode=mode)


@pytest.mark.parametrize("mode", ["auto", "fast", "balanced", "max"])
def test_random_binary_roundtrip_across_modes(tmp_path: Path, mode: str) -> None:
    src = tmp_path / f"random_{mode}.bin"
    src.write_bytes(os.urandom(20_000))

    _full_pipeline_roundtrip(src, tmp_path, mode=mode)


@pytest.mark.parametrize(
    ("filename", "payload_fn"),
    [
        ("plain.txt", lambda: ("Lossless text compression validation line.\n" * 150).encode("utf-8")),
        (
            "table.csv",
            lambda: (
                "id,name,region,amount\n"
                + "".join(f"{i},user_{i},ap-south-1,{i * 1.25:.2f}\n" for i in range(250))
            ).encode("utf-8"),
        ),
        (
            "document.json",
            lambda: json.dumps(
                {
                    "service": "dfc",
                    "records": [{"id": i, "ok": True, "label": f"item-{i % 10}"} for i in range(150)],
                },
                indent=2,
            ).encode("utf-8"),
        ),
        (
            "events.ndjson",
            lambda: (
                "".join(
                    json.dumps({"ts": f"2026-12-28T12:00:{i % 60:02d}Z", "seq": i, "ev": "click"}) + "\n"
                    for i in range(300)
                )
            ).encode("utf-8"),
        ),
    ],
)
def test_structured_and_text_roundtrip(tmp_path: Path, filename: str, payload_fn) -> None:
    src = tmp_path / filename
    src.write_bytes(payload_fn())

    _full_pipeline_roundtrip(src, tmp_path, mode="auto")


def test_already_compressed_input_roundtrip_uses_store(tmp_path: Path) -> None:
    src = tmp_path / "already.gz"
    src.write_bytes(gzip.compress(b"repetitive payload\n" * 100))

    _, used_codec = _full_pipeline_roundtrip(src, tmp_path, mode="auto")
    assert used_codec == "store"


def test_large_file_streaming_roundtrip_all_available_codecs(tmp_path: Path) -> None:
    src = tmp_path / "large.log"
    data = b"2026-12-28 INFO service=dfc event=large_stream_check status=ok\n" * 25_000  # ~1.5 MiB
    src.write_bytes(data)

    codecs = ["store", "gzip", "bz2", "lzma"]
    if HAS_ZSTD:
        codecs.append("zstd")
    if HAS_BROTLI:
        codecs.append("brotli")

    for codec in codecs:
        default_level = {"store": 0, "gzip": 1, "bz2": 1, "lzma": 1, "zstd": 1, "brotli": 1}[codec]
        plan = CompressionPlan(
            codec=codec,
            level=default_level,
            chunk_size=64 * 1024,
            threads=1,
            store=(codec == "store"),
            dict_id=None,
            mode="fast",
            reason="roundtrip check",
            confidence=0.95,
        )
        comp = compress_file(src, plan, destination=tmp_path / f"large.{codec}.out")
        assert verify_file(comp.manifest_path).success is True
        restored = tmp_path / f"large.{codec}.restored"
        decompress_file(comp.output_path, destination=restored)
        assert restored.read_bytes() == data


@pytest.mark.skipif(not HAS_ZSTD, reason="Optional dependency 'zstandard' is not installed")
def test_nested_archive_and_many_small_files_roundtrip(tmp_path: Path) -> None:
    root = tmp_path / "archive_root"
    nested = root / "logs" / "2026"
    nested.mkdir(parents=True)
    expected: dict[str, bytes] = {}

    for i in range(60):
        p = nested / f"small_{i:03d}.log"
        content = f"2026-12-28 INFO id={i} msg=hello_archive\n".encode("utf-8") * 5
        p.write_bytes(content)
        expected[f"archive_root/logs/2026/small_{i:03d}.log"] = content

    empty_dir = root / "empty_sub"
    empty_dir.mkdir()

    archive_res = compress_folder(root, level=6)
    v_res = verify_archive(archive_res.manifest_path)
    assert v_res.success is True

    tar_buf = io.BytesIO()
    with archive_res.archive_path.open("rb") as raw_in:
        ZstdDecompressor().decompress_stream(raw_in, tar_buf)

    tar_buf.seek(0)
    recovered_files: dict[str, bytes] = {}
    recovered_dirs: set[str] = set()
    with tarfile.open(mode="r|", fileobj=tar_buf) as tar:
        for member in tar:
            if member.isdir():
                recovered_dirs.add(member.name)
            elif member.isfile():
                fh = tar.extractfile(member)
                assert fh is not None
                recovered_files[member.name] = fh.read()

    assert recovered_files == expected
    assert "archive_root/empty_sub" in recovered_dirs


@pytest.mark.skipif(not HAS_ZSTD, reason="Optional dependency 'zstandard' is not installed")
@pytest.mark.parametrize("threads", [1, 4])
def test_dictionary_backed_full_roundtrip(tmp_path: Path, threads: int) -> None:
    corpus_dir = tmp_path / f"corpus_t{threads}"
    corpus_dir.mkdir()
    files: list[Path] = []
    for f_idx in range(8):
        p = corpus_dir / f"events_{f_idx}.ndjson"
        content = "".join(
            json.dumps(
                {
                    "timestamp": f"2026-12-28T10:{f_idx:02d}:{i % 60:02d}Z",
                    "service": "billing-api",
                    "region": "us-east-1",
                    "event": "invoice_created",
                    "amount_cents": 1000 + i,
                }
            )
            + "\n"
            for i in range(45)
        ).encode("utf-8")
        p.write_bytes(content)
        files.append(p)

    dict_path = tmp_path / f"billing_t{threads}.dict"
    trained = train_dictionary(files, dict_size=8192, sample_size=2048, max_samples=150, output_path=dict_path)

    src = tmp_path / f"target_t{threads}.ndjson"
    src.write_bytes(files[0].read_bytes() * 4)

    _full_pipeline_roundtrip(
        src,
        tmp_path,
        mode="ndjson",
        codec="zstd",
        chunk_size=8192,
        threads=threads,
        dict_path=dict_path,
        dict_id=str(trained.dict_id),
    )
