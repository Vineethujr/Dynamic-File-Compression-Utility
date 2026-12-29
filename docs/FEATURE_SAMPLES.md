# DFC Feature Samples & Usage Guide

Concise, copy-pasteable sample documentation for every implemented feature of the **Dynamic File Compression Utility (DFC)**.

All Python examples use the real public APIs exported from [`dfc`](../dfc/__init__.py). Proposed roadmap features (cloud streaming, encryption, deduplication, etc.) are intentionally excluded — see [PRODUCTION_ROADMAP.md](PRODUCTION_ROADMAP.md).

---

## Table of Contents

1. [Content Detection & Sampling](#1-content-detection--sampling)
2. [Strategy Selection](#2-strategy-selection)
3. [Streaming & Parallel File Compression](#3-streaming--parallel-file-compression)
4. [Manifest Reading & Schema Sample](#4-manifest-reading--schema-sample)
5. [Integrity Verification](#5-integrity-verification)
6. [Safe Decompression / Restoration](#6-safe-decompression--restoration)
7. [Zstandard Dictionary Training & Usage](#7-zstandard-dictionary-training--usage)
8. [Streaming Folder Archive (`.tar.zst`)](#8-streaming-folder-archive-tarzst)
9. [Command-Line Interface (CLI)](#9-command-line-interface-cli)
10. [Streamlit Web Dashboard](#10-streamlit-web-dashboard)
11. [Benchmarks & Synthetic Datasets](#11-benchmarks--synthetic-datasets)

---

## 1. Content Detection & Sampling

Inspects a file using magic-byte signatures, supplementary MIME hints, bounded head/middle/tail sampling, Shannon entropy (0–8 bits/byte), UTF-8/line-ending analysis, and CSV/TSV/JSON/NDJSON/log heuristics — without loading large files into memory.

```python
from dfc import detect_file
from dfc.detection.sampler import SamplingConfig

# Default bounded sampling (up to 96 KiB total: 32 KiB head / middle / tail)
result = detect_file("sample.log")
print(result.to_dict())

# Custom sampling window
cfg = SamplingConfig(
    head_size=16 * 1024,
    middle_size=16 * 1024,
    tail_size=16 * 1024,
    max_total_bytes=48 * 1024,
)
result = detect_file("large.csv", config=cfg)
print(
    result.detected_type,       # e.g. "csv", "json", "ndjson", "log", "jpeg", "binary"
    result.content_category,    # e.g. "structured_text", "text", "already_compressed"
    result.entropy,             # float in [0.0, 8.0]
    result.delimiter,           # e.g. ",", "\t", ";", "|", or None
    result.already_compressed,  # True only on compressed magic signature
    result.confidence,          # float in [0.0, 1.0]
)
```

---

## 2. Strategy Selection

Converts a `DetectionResult` plus user preferences into a validated `CompressionPlan`. Supports six modes: `auto`, `fast`, `balanced`, `max`, `archive`, and `ndjson`.

```python
from dfc import detect_file, select_strategy

detection = detect_file("events.ndjson")

# Adaptive mode (recommended default)
auto_plan = select_strategy(detection, mode="auto")
print(auto_plan.to_dict())

# Explicit overrides (user settings take priority over heuristics)
custom_plan = select_strategy(
    detection,
    mode="balanced",
    codec="zstd",
    level=6,
    chunk_size=1024 * 1024,
    threads=4,
)

# Already-compressed files default to "store" unless force_recompress=True
media_plan = select_strategy(detect_file("photo.jpg"), mode="auto")
print(media_plan.codec, media_plan.store)  # "store", True
```

Supported codecs and valid level ranges:

| Codec | Level Range | Optional? | Dictionary? | Parallel? |
| --- | --- | --- | --- | --- |
| `store` | `0..0` | No (built-in) | No | No |
| `gzip` | `0..9` | No (built-in) | No | No (serial) |
| `bz2` | `1..9` | No (built-in) | No | No (serial) |
| `lzma` | `0..9` | No (built-in) | No | No (serial) |
| `zstd` | `1..22` | Yes (`zstandard`) | Yes | Yes (RFC 8878 frames) |
| `brotli` | `0..11` | Yes (`brotli`) | No | No (serial) |

---

## 3. Streaming & Parallel File Compression

Executes a `CompressionPlan` with bounded-memory streaming, atomic sibling temporary-file writes, overwrite protection, and automatic `.dfc` sidecar manifest creation. Original files are never modified.

```python
from dfc import CompressionPlan, compress_file, detect_file, select_strategy

# Standard auto pipeline
detection = detect_file("app.log")
plan = select_strategy(detection, mode="auto")
res = compress_file("app.log", plan)

print("Output:", res.output_path)
print("Manifest:", res.manifest_path)
print("Codec / Level:", res.manifest.codec, res.manifest.level)
print("Original / Compressed:", res.stats.original_size, res.stats.compressed_size)
print("Parallel used:", res.manifest.parallel_used)

# Parallel Zstandard (order-preserving RFC 8878 concatenated independent frames)
parallel_plan = CompressionPlan(
    codec="zstd",
    level=3,
    chunk_size=1024 * 1024,
    threads=4,
    store=False,
    dict_id=None,
    mode="fast",
    reason="parallel multi-frame example",
    confidence=1.0,
)
p_res = compress_file(
    "large.log",
    parallel_plan,
    destination="large.log.zst",
    overwrite=False,          # Default: refuses to overwrite existing files
    max_pending_chunks=8,     # Bounds in-flight memory
)
```

---

## 4. Manifest Reading & Schema Sample

DFC writes a versioned sidecar `.dfc` JSON manifest alongside every compressed or stored file.

```python
from dfc import load_manifest

manifest = load_manifest("app.log.zst.dfc")
print(manifest.codec, manifest.original_size, manifest.original_sha256)
```

Example `.dfc` manifest (`schema_name: "dfc.manifest"`, illustrative sample values):

```json
{
  "schema_name": "dfc.manifest",
  "schema_version": "1.0.0",
  "source_filename": "app.log",
  "output_filename": "app.log.zst",
  "original_size": 102400,
  "compressed_size": 8420,
  "compression_ratio": 12.1615,
  "codec": "zstd",
  "level": 6,
  "mode": "auto",
  "store": false,
  "chunk_size": 4194304,
  "chunk_count": 1,
  "workers": 1,
  "original_sha256": "<64-char-hex-sha256>",
  "dict_id": null,
  "started_at": "2026-12-28T15:00:00Z",
  "finished_at": "2026-12-28T15:00:00Z",
  "duration_ms": 14.2,
  "parallel_used": false,
  "framing": "zstd_stream",
  "dict_filename": null,
  "dict_size": null,
  "dict_applied": false
}
```

> **Note:** `CompressionManifest.compression_ratio` stores `original_size / compressed_size`. The CLI, Streamlit dashboard, and benchmark suite report `compressed_size / original_size` (lower is better).

---

## 5. Integrity Verification

Streams the compressed/stored payload into a temporary file (always deleted before returning) and checks `compressed_size`, `original_size`, `original_sha256`, and dictionary ID against the `.dfc` manifest.

```python
from dfc import verify_file

vr = verify_file("app.log.zst.dfc")
print("Success:", vr.success)
print("Compressed size match:", vr.compressed_size_match)
print("Restored size match:", vr.size_match)
print("SHA-256 match:", vr.checksum_match)
print("Dictionary used:", vr.dictionary_used)

if not vr.success:
    print("Errors:", vr.errors)
```

---

## 6. Safe Decompression / Restoration

Restores compressed or stored outputs atomically without overwriting existing destination files unless `overwrite=True`. Automatically reads the sidecar `<source>.dfc` manifest when present (or falls back to extension / explicit `codec`).

```python
from dfc import decompress_file

out = decompress_file(
    "app.log.zst",
    destination="restored_app.log",
    overwrite=False,
)
print("Restored:", out.output_path, out.restored_size, out.sha256)
```

---

## 7. Zstandard Dictionary Training & Usage

Trains an optional `.dict` file from repetitive text corpora (logs, JSON, NDJSON, CSV) using bounded deterministic sampling, embedding the real dictionary ID returned by Zstandard.

```python
from dfc import (
    compress_file,
    decompress_file,
    detect_file,
    select_strategy,
    train_dictionary,
    verify_file,
)

# 1. Train dictionary from a glob pattern or explicit list of paths
trained = train_dictionary(
    "samples/*.ndjson",
    dict_size=16 * 1024,
    sample_size=4096,
    max_samples=1000,
    output_path="events.dict",
    overwrite=False,
)
print("Actual Zstd dict_id:", trained.dict_id)
print("Metadata:", trained.to_dict())

# 2. Compress with the trained dictionary (serial or parallel)
det = detect_file("target.ndjson")
plan = select_strategy(
    det,
    mode="ndjson",
    codec="zstd",
    threads=2,
    dict_id=str(trained.dict_id),
)
comp = compress_file("target.ndjson", plan, dict_path="events.dict")

# 3. Verify & decompress (dict_path is required and ID-validated)
assert verify_file(comp.manifest_path, dict_path="events.dict").success
decompress_file(
    comp.output_path,
    destination="restored_target.ndjson",
    dict_path="events.dict",
)
```

---

## 8. Streaming Folder Archive (`.tar.zst`)

Streams a directory directly through `tarfile` (`PAX_FORMAT`, `mode="w|"`) into Zstandard without creating an intermediate uncompressed TAR file. Traversal uses `followlinks=False` (symlinks are skipped and counted). `verify_archive()` verifies `compressed_size`, `archive_sha256`, and `tar_sha256` without extraction.

```python
from dfc import compress_folder, verify_archive

archive_res = compress_folder(
    "my_logs_folder",
    dst="my_logs_folder.tar.zst",
    level=8,
    overwrite=False,
)
print("Files:", archive_res.metadata.file_count)
print("Dirs:", archive_res.metadata.directory_count)
print("Symlinks skipped:", archive_res.metadata.symlinks_skipped)
print("Manifest:", archive_res.manifest_path)

# Read-only streaming verification (no unsafe extraction)
v_res = verify_archive(archive_res.manifest_path)
print("Archive verified:", v_res.success, v_res.archive_checksum_match, v_res.tar_checksum_match)
```

---

## 9. Command-Line Interface (CLI)

Available via `python -m dfc`, `python -m dfc.cli`, or bare `dfc` (after `pip install -e .`):

```bash
# 1. Compress a single file
python -m dfc compress app.log --mode auto

# 2. Compress with explicit overrides and optional dictionary
python -m dfc compress events.ndjson --codec zstd --level 6 --threads 4 --dict events.dict --output events.ndjson.zst

# 3. Compress a directory recursively into a separate output directory
python -m dfc compress my_folder --recursive --mode balanced --output-dir compressed_out

# 4. Verify integrity against a .dfc manifest
python -m dfc verify app.log.zst.dfc

# 5. Decompress / restore (add --overwrite to replace an existing destination)
python -m dfc decompress app.log.zst --output restored.log

# 6. Train a Zstandard dictionary
python -m dfc train-dict --glob "samples/*.log" --size 16384 --output corpus.dict

# 7. Archive a folder as .tar.zst
python -m dfc compress-folder my_folder --level 8 --output backup.tar.zst
```

Exit codes: `0` success · `1` operation failure · `2` invalid arguments/usage · `3` verification failure.

---

## 10. Streamlit Web Dashboard

Launch the web UI with one command (after `pip install -r requirements.txt`):

```bash
python run.py
```

Page-by-page sample workflow:

1. **Overview** — Check installed codecs (`gzip`, `bz2`, `lzma`, `zstd`, `brotli`, `store`) and pipeline architecture.
2. **Compress File** — Upload `app.log` → pick `auto` (or override codec/level/Zstd threads/optional `.dict`) → click **Compress File** → download both `app.log.zst` and `app.log.zst.dfc`.
3. **Decompress & Verify** —
   - *Verify Integrity*: upload `app.log.zst` + `app.log.zst.dfc` (+ `.dict` if needed) → click **Verify Integrity**.
   - *Decompress / Restore*: upload `app.log.zst` + `app.log.zst.dfc` → keep **Verify manifest integrity before restoring** checked → click **Decompress File** → download restored file.
4. **Dictionary Training** — Upload multiple `.log`/`.ndjson`/`.csv` files → set dict/sample sizes → click **Train Dictionary** → download `corpus.dict`.
5. **Folder Archive** — Upload multiple files → optionally edit relative subfolder paths (e.g. `logs/2026/app.log`) → click **Create .tar.zst Archive** → download `.tar.zst` and `.tar.zst.dfc`.
6. **Statistics & Benchmarks** — View live session charts/history or pick a saved JSON report from `benchmarks/results/`.

---

## 11. Benchmarks & Synthetic Datasets

Standalone reproducible benchmarking (outside `pytest`):

```bash
# Generate synthetic datasets (logs, csv, json, ndjson, random_binary, repeated_text, many_small, large_file)
python benchmarks/generate_datasets.py ./tmp_datasets --base-size-kb 512 --large-size-kb 4096 --small-count 200 --seed 42

# Run codec & archive-vs-individual benchmarks (writes JSON + CSV to benchmarks/results/)
python benchmarks/benchmark_dfc.py --codecs store,gzip,bz2,lzma,zstd,brotli --warmup 1 --repeats 3

# Faster subset run
python benchmarks/benchmark_dfc.py --datasets logs,random_binary --levels "gzip:1,6;zstd:3,6" --base-size-kb 128 --small-count 50 --warmup 1 --repeats 2
```

See [benchmarks/README.md](../benchmarks/README.md) for metric formulas and `tracemalloc` notes.
