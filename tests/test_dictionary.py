"""Focused unit and real-Zstandard integration tests for Step 5 dictionary training."""

from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
from unittest import mock

import pytest

from dfc.compressor import compress_file
from dfc.compressors import CodecUnavailableError, CompressionError, ZstdCompressor
from dfc.dictionary_trainer import (
    DictionaryError,
    DictionaryTrainingError,
    TrainedDictionary,
    _collect_bounded_samples,
    load_dictionary,
    train_dictionary,
)
from dfc.strategy import CompressionPlan

HAS_ZSTD = importlib.util.find_spec("zstandard") is not None


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _make_log_files(directory: Path, count: int = 10, lines_per_file: int = 40) -> list[Path]:
    directory.mkdir(parents=True, exist_ok=True)
    files: list[Path] = []
    for f_idx in range(count):
        lines = [
            f"2026-12-28T10:{f_idx:02d}:{i % 60:02d}Z INFO service=dfc-worker-{f_idx} "
            f"event=request_completed route=/api/v1/items/{i} status=200 latency_ms={10 + i}\n"
            for i in range(lines_per_file)
        ]
        path = directory / f"app_{f_idx:02d}.log"
        path.write_bytes("".join(lines).encode("utf-8"))
        files.append(path)
    return files


def _make_ndjson_files(directory: Path, count: int = 8, records_per_file: int = 40) -> list[Path]:
    directory.mkdir(parents=True, exist_ok=True)
    files: list[Path] = []
    for f_idx in range(count):
        lines = [
            json.dumps(
                {
                    "timestamp": f"2026-12-28T12:{f_idx:02d}:{i % 60:02d}Z",
                    "service": "telemetry-ingest",
                    "host": f"node-{f_idx % 4}.internal",
                    "event_type": "metric_sample",
                    "metric": "cpu_utilization_pct",
                    "value": round(12.5 + (i % 50) * 0.7, 2),
                    "region": "ap-south-1",
                }
            )
            + "\n"
            for i in range(records_per_file)
        ]
        path = directory / f"events_{f_idx:02d}.ndjson"
        path.write_bytes("".join(lines).encode("utf-8"))
        files.append(path)
    return files


def _make_zstd_plan(
    *,
    level: int = 3,
    chunk_size: int = 8192,
    threads: int = 1,
    dict_id: str | None = None,
) -> CompressionPlan:
    return CompressionPlan(
        codec="zstd",
        level=level,
        chunk_size=chunk_size,
        threads=threads,
        store=False,
        dict_id=dict_id,
        mode="ndjson",
        reason="step 5 dictionary test plan",
        confidence=0.95,
    )


def _decompress_zstd(data: bytes, *, dict_bytes: bytes | None = None) -> bytes:
    import zstandard

    if dict_bytes is not None:
        zdict = zstandard.ZstdCompressionDict(dict_bytes)
        dctx = zstandard.ZstdDecompressor(dict_data=zdict)
    else:
        dctx = zstandard.ZstdDecompressor()

    with dctx.stream_reader(io.BytesIO(data), read_across_frames=True) as reader:
        return reader.read()


# ---------------------------------------------------------------------------
# 1–3, 10–11: Training from logs, JSON/NDJSON, multiple files, artifact reload
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not HAS_ZSTD, reason="Optional dependency 'zstandard' is not installed")
def test_01_03_10_11_train_from_logs_and_reload_artifact(tmp_path: Path) -> None:
    import zstandard

    files = _make_log_files(tmp_path / "logs", count=10, lines_per_file=50)
    dict_file = tmp_path / "logs.dict"
    originals = {p: p.read_bytes() for p in files}

    trained = train_dictionary(
        files,
        dict_size=8192,
        sample_size=2048,
        max_samples=200,
        output_path=dict_file,
    )

    assert isinstance(trained, TrainedDictionary)
    assert dict_file.exists()
    assert trained.dict_id > 0
    assert trained.metadata.dict_id == trained.dict_id
    assert trained.metadata.dict_size == len(trained.dict_bytes)
    assert trained.metadata.source_file_count == 10
    assert trained.metadata.sample_count >= 10
    assert trained.metadata.sample_size == 2048
    assert trained.metadata.requested_dict_size == 8192
    assert trained.metadata.path == str(dict_file)

    # Confirm ID matches real Zstandard C API (not fabricated).
    native_id = zstandard.ZstdCompressionDict(dict_file.read_bytes()).dict_id()
    assert trained.dict_id == native_id

    # Reload via load_dictionary and confirm metadata & source integrity.
    loaded = load_dictionary(dict_file, expected_dict_id=trained.dict_id)
    assert loaded.dict_id == trained.dict_id
    assert loaded.dict_bytes == dict_file.read_bytes()
    assert all(p.read_bytes() == originals[p] for p in files)

    # Metadata dict export omits raw dictionary bytes.
    meta_dict = trained.to_dict()
    assert "dict_bytes" not in meta_dict
    assert meta_dict["dict_id"] == trained.dict_id


@pytest.mark.skipif(not HAS_ZSTD, reason="Optional dependency 'zstandard' is not installed")
def test_02_train_from_ndjson_glob_pattern(tmp_path: Path) -> None:
    corpus_dir = tmp_path / "ndjson_corpus"
    corpus_dir.mkdir()
    _make_ndjson_files(corpus_dir, count=8, records_per_file=45)

    pattern = str(corpus_dir / "*.ndjson")
    trained = train_dictionary(pattern, dict_size=8192, sample_size=2048, max_samples=150)

    assert trained.dict_id > 0
    assert trained.metadata.source_file_count == 8
    assert trained.metadata.sample_count >= 8


# ---------------------------------------------------------------------------
# 4–7: Empty files, insufficient data, invalid dict size, missing zstandard
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not HAS_ZSTD, reason="Optional dependency 'zstandard' is not installed")
def test_04_empty_files_ignored_and_all_empty_rejected(tmp_path: Path) -> None:
    corpus_dir = tmp_path / "mixed"
    corpus_dir.mkdir()
    files = _make_log_files(corpus_dir, count=8, lines_per_file=40)
    empty = corpus_dir / "empty.log"
    empty.write_bytes(b"")

    trained = train_dictionary(files + [empty], dict_size=8192, sample_size=1024, max_samples=120)
    assert trained.metadata.source_file_count == 8
    assert trained.dict_id > 0

    with pytest.raises(DictionaryTrainingError, match="empty"):
        train_dictionary([empty], dict_size=4096, sample_size=512, max_samples=50)


@pytest.mark.skipif(not HAS_ZSTD, reason="Optional dependency 'zstandard' is not installed")
def test_05_insufficient_training_data(tmp_path: Path) -> None:
    tiny = tmp_path / "tiny.log"
    tiny.write_bytes(b"hello world\n")

    with pytest.raises(DictionaryTrainingError, match="Insufficient training data"):
        train_dictionary([tiny], dict_size=8192, sample_size=1024, max_samples=100)


def test_06_invalid_parameters() -> None:
    with pytest.raises(ValueError, match="dict_size"):
        train_dictionary(["dummy.log"], dict_size=0)
    with pytest.raises(ValueError, match="dict_size"):
        train_dictionary(["dummy.log"], dict_size=64)
    with pytest.raises(ValueError, match="sample_size"):
        train_dictionary(["dummy.log"], sample_size=0)
    with pytest.raises(ValueError, match="max_samples"):
        train_dictionary(["dummy.log"], max_samples=False)  # type: ignore[arg-type]


def test_07_missing_zstandard_dependency(tmp_path: Path) -> None:
    src = tmp_path / "a.log"
    src.write_bytes(b"log line\n" * 100)

    with mock.patch(
        "dfc.dictionary_trainer._import_zstandard",
        side_effect=CodecUnavailableError("zstandard not installed"),
    ):
        with pytest.raises(CodecUnavailableError, match="zstandard"):
            train_dictionary([src], dict_size=4096)

    with mock.patch.object(ZstdCompressor, "is_available", return_value=False):
        with pytest.raises(CodecUnavailableError, match="not available"):
            compress_file(src, _make_zstd_plan(), dict_path=tmp_path / "x.dict")


# ---------------------------------------------------------------------------
# 8–9: Bounded sampling of large files & deterministic sample selection
# ---------------------------------------------------------------------------


def test_08_bounded_sampling_of_large_file(tmp_path: Path) -> None:
    big = tmp_path / "big.log"
    big.write_bytes((b"2026-12-28 INFO event=tick status=ok payload=abcdef\n" * 10000))
    read_sizes: list[int] = []
    real_open = Path.open

    def tracking_open(self: Path, mode: str = "r", *args, **kwargs):
        handle = real_open(self, mode, *args, **kwargs)
        if self == big and "b" in mode:
            real_read = handle.read

            def bounded_read(size: int = -1) -> bytes:
                read_sizes.append(size)
                return real_read(size)

            handle.read = bounded_read  # type: ignore[method-assign]
        return handle

    with mock.patch.object(Path, "open", tracking_open):
        samples, count = _collect_bounded_samples([big], sample_size=1024, max_samples=12)

    assert count == 1
    assert len(samples) == 12
    assert all(0 < size <= 1024 for size in read_sizes)
    assert all(len(s) <= 1024 for s in samples)


def test_09_deterministic_sample_selection(tmp_path: Path) -> None:
    files = _make_log_files(tmp_path, count=6, lines_per_file=80)
    s1, c1 = _collect_bounded_samples(files, sample_size=512, max_samples=30)
    s2, c2 = _collect_bounded_samples(list(reversed(files)), sample_size=512, max_samples=30)

    # _collect_bounded_samples expects sorted list; train_dictionary sorts inputs.
    s2_sorted, c2_sorted = _collect_bounded_samples(sorted(files), sample_size=512, max_samples=30)
    assert c1 == c2 == c2_sorted
    assert s1 == s2_sorted

    if HAS_ZSTD:
        d1 = train_dictionary(files, dict_size=8192, sample_size=1024, max_samples=100)
        d2 = train_dictionary(
            list(reversed(files)),
            dict_size=8192,
            sample_size=1024,
            max_samples=100,
        )
        assert d1.dict_bytes == d2.dict_bytes
        assert d1.dict_id == d2.dict_id


# ---------------------------------------------------------------------------
# 12–13, 16: Real serial & parallel dict compression + manifest metadata
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not HAS_ZSTD, reason="Optional dependency 'zstandard' is not installed")
def test_12_16_serial_dict_compression_roundtrip_and_manifest(tmp_path: Path) -> None:
    import zstandard

    corpus = _make_ndjson_files(tmp_path / "corpus", count=10, records_per_file=40)
    dict_path = tmp_path / "events.dict"
    trained = train_dictionary(corpus, dict_size=8192, sample_size=2048, max_samples=200, output_path=dict_path)

    target = tmp_path / "new_events.ndjson"
    raw = corpus[0].read_bytes() * 2
    target.write_bytes(raw)

    plan = _make_zstd_plan(level=3, chunk_size=4096, threads=1, dict_id=str(trained.dict_id))
    res = compress_file(target, plan, dict_path=dict_path)
    compressed = res.output_path.read_bytes()

    # Frame header itself must carry the real Zstandard dictionary ID.
    frame_params = zstandard.get_frame_parameters(compressed)
    assert frame_params.dict_id == trained.dict_id

    # Decompression WITH dictionary recovers exact input.
    assert _decompress_zstd(compressed, dict_bytes=trained.dict_bytes) == raw

    # Decompression WITHOUT dictionary MUST fail (proves dictionary was actually used).
    with pytest.raises(zstandard.ZstdError, match="Dictionary mismatch"):
        _decompress_zstd(compressed)

    # Manifest records metadata cleanly without embedding raw dictionary bytes.
    manifest = json.loads(res.manifest_path.read_text(encoding="utf-8"))
    assert manifest["dict_id"] == str(trained.dict_id)
    assert manifest["dict_filename"] == "events.dict"
    assert manifest["dict_size"] == len(trained.dict_bytes)
    assert manifest["dict_applied"] is True
    assert manifest["original_sha256"] == _sha256(raw)
    assert "dict_bytes" not in manifest


@pytest.mark.skipif(not HAS_ZSTD, reason="Optional dependency 'zstandard' is not installed")
def test_13_parallel_dict_compression_all_frames_use_dictionary(tmp_path: Path) -> None:
    import zstandard

    corpus = _make_log_files(tmp_path / "corpus", count=10, lines_per_file=50)
    dict_path = tmp_path / "logs.dict"
    trained = train_dictionary(corpus, dict_size=8192, sample_size=2048, max_samples=200, output_path=dict_path)

    target = tmp_path / "big_events.log"
    raw = b"".join(p.read_bytes() for p in corpus) * 3
    target.write_bytes(raw)

    plan = _make_zstd_plan(level=3, chunk_size=16 * 1024, threads=4, dict_id=str(trained.dict_id))
    res = compress_file(target, plan, dict_path=dict_path)
    compressed = res.output_path.read_bytes()

    assert res.stats.parallel_used is True
    assert res.stats.workers_used >= 2
    assert res.stats.framing == "zstd_concatenated_frames"
    assert res.manifest.dict_applied is True
    assert res.manifest.dict_id == str(trained.dict_id)

    # Walk every concatenated frame offset and confirm each frame references dict_id.
    magic = b"\x28\xb5\x2f\xfd"
    offsets = []
    pos = 0
    while True:
        idx = compressed.find(magic, pos)
        if idx == -1:
            break
        offsets.append(idx)
        pos = idx + 4
    assert len(offsets) == res.stats.chunk_count >= 2
    for offset in offsets:
        params = zstandard.get_frame_parameters(compressed[offset:])
        assert params.dict_id == trained.dict_id

    # Round-trip with dictionary succeeds; without dictionary fails.
    assert _decompress_zstd(compressed, dict_bytes=trained.dict_bytes) == raw
    with pytest.raises(zstandard.ZstdError, match="Dictionary mismatch"):
        _decompress_zstd(compressed)


# ---------------------------------------------------------------------------
# 14–15, 17–18: Invalid dict, ID mismatch, cleanup, unchanged non-dict mode
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not HAS_ZSTD, reason="Optional dependency 'zstandard' is not installed")
def test_14_17_invalid_or_missing_dictionary_fails_cleanly(tmp_path: Path) -> None:
    src = tmp_path / "sample.log"
    src.write_bytes(b"log entry line\n" * 50)
    dest = tmp_path / "sample.log.zst"

    # Missing dictionary file.
    with pytest.raises(FileNotFoundError):
        compress_file(src, _make_zstd_plan(), destination=dest, dict_path=tmp_path / "missing.dict")
    assert not dest.exists()
    assert not Path(f"{dest}.dfc").exists()
    assert list(tmp_path.glob("*.tmp")) == []

    # Empty dictionary file.
    empty_dict = tmp_path / "empty.dict"
    empty_dict.write_bytes(b"")
    with pytest.raises(DictionaryError, match="empty"):
        compress_file(src, _make_zstd_plan(), destination=dest, dict_path=empty_dict)
    assert not dest.exists()

    # Garbage bytes (not a trained Zstd dictionary; dict_id == 0).
    bad_dict = tmp_path / "garbage.dict"
    bad_dict.write_bytes(b"not a real zstd dictionary payload" * 10)
    with pytest.raises(DictionaryError, match="not a valid trained Zstandard dictionary"):
        compress_file(src, _make_zstd_plan(), destination=dest, dict_path=bad_dict)
    assert not dest.exists()
    assert not Path(f"{dest}.dfc").exists()
    assert list(tmp_path.glob("*.tmp")) == []


@pytest.mark.skipif(not HAS_ZSTD, reason="Optional dependency 'zstandard' is not installed")
def test_15_dictionary_id_mismatch_rejected(tmp_path: Path) -> None:
    corpus = _make_log_files(tmp_path / "corpus", count=8, lines_per_file=40)
    dict_path = tmp_path / "logs.dict"
    trained = train_dictionary(corpus, dict_size=8192, sample_size=2048, max_samples=150, output_path=dict_path)

    wrong_id = str(trained.dict_id + 1)
    target = tmp_path / "data.log"
    target.write_bytes(corpus[0].read_bytes())
    dest = tmp_path / "data.log.zst"

    with pytest.raises(DictionaryError, match="Dictionary ID mismatch"):
        compress_file(target, _make_zstd_plan(dict_id=wrong_id), destination=dest, dict_path=dict_path)
    assert not dest.exists()
    assert not Path(f"{dest}.dfc").exists()
    assert list(tmp_path.glob("*.tmp")) == []


@pytest.mark.skipif(not HAS_ZSTD, reason="Optional dependency 'zstandard' is not installed")
def test_18_non_dict_zstd_and_other_codecs_unchanged(tmp_path: Path) -> None:
    src = tmp_path / "plain.txt"
    data = b"plain text without dictionary\n" * 60
    src.write_bytes(data)

    res = compress_file(src, _make_zstd_plan(level=3, chunk_size=512, threads=1))
    assert res.manifest.dict_id is None
    assert res.manifest.dict_filename is None
    assert res.manifest.dict_size is None
    assert res.manifest.dict_applied is False
    assert _decompress_zstd(res.output_path.read_bytes()) == data

    # Explicitly passing dict_path to non-zstd codec fails loudly.
    dict_dummy = tmp_path / "dummy.dict"
    dict_dummy.write_bytes(b"placeholder")
    gzip_plan = CompressionPlan("gzip", 6, 4096, 1, False, None, "balanced", "test", 0.9)
    with pytest.raises(CompressionError, match="only supported for 'zstd'"):
        compress_file(src, gzip_plan, dict_path=dict_dummy)


@pytest.mark.skipif(not HAS_ZSTD, reason="Optional dependency 'zstandard' is not installed")
def test_dictionary_training_refuses_to_overwrite_source_or_existing_output(tmp_path: Path) -> None:
    files = _make_log_files(tmp_path / "corpus", count=6, lines_per_file=40)
    with pytest.raises(ValueError, match="source"):
        train_dictionary(files, dict_size=8192, sample_size=1024, max_samples=100, output_path=files[0])

    out = tmp_path / "out.dict"
    train_dictionary(files, dict_size=8192, sample_size=1024, max_samples=100, output_path=out)
    with pytest.raises(FileExistsError):
        train_dictionary(files, dict_size=8192, sample_size=1024, max_samples=100, output_path=out)
