# DFC Benchmarks

Standalone, reproducible benchmark suite for the Dynamic File Compression Utility (DFC). Benchmarks are separate from `pytest` and require no third-party benchmark dependencies.

## 1. Generate Datasets

```bash
python benchmarks/generate_datasets.py ./tmp_datasets --base-size-kb 512 --large-size-kb 4096 --small-count 200 --seed 42
```

Generated datasets:
- `logs.log`: repetitive structured log lines
- `data.csv`: tabular CSV records
- `document.json`: nested JSON document
- `records.ndjson`: newline-delimited JSON records
- `random.bin`: low-compressibility seeded random bytes
- `repeated.txt`: high-compressibility repeated text
- `many_small/`: directory of small log files for archive vs. individual comparison
- `large.log`: larger file for streaming throughput measurement

## 2. Run Benchmarks

Default run (creates reproducible datasets in a temporary directory and saves JSON + CSV under `benchmarks/results/`):

```bash
python benchmarks/benchmark_dfc.py
```

Select specific codecs, levels, datasets, warm-up runs, and repetitions:

```bash
python benchmarks/benchmark_dfc.py \
  --codecs store,gzip,bz2,lzma,zstd,brotli \
  --levels "gzip:1,6,9;zstd:1,3,6,12;brotli:1,4,9" \
  --datasets logs,ndjson,random_binary,large_file \
  --base-size-kb 512 \
  --large-size-kb 4096 \
  --small-count 200 \
  --warmup 1 \
  --repeats 3
```

Unavailable optional codecs (`zstd`, `brotli`) are reported and skipped instead of failing the run.

## 3. Interpreting Metrics

- **Compression ratio:** `compressed_size / original_size` (lower is better; `0.000` for empty files).
- **Throughput (MB/s):** `(original_size / 1 MiB) / median_elapsed_seconds`, timed with `time.perf_counter()`.
- **Memory:** `python_peak_alloc_*_kb` comes from stdlib `tracemalloc` and measures **Python-tracked allocations only** — it excludes native C library buffers inside `zlib`, `libbz2`, `liblzma`, `libzstd`, and `libbrotli` (so it is not total process RSS).
- **Archive vs. individual:** Compares compressing every file in `many_small/` separately (including per-file framing overhead) against streaming the identical files through `Folder -> TAR -> Zstandard (.tar.zst)`.

## 4. Why Results Vary Across Machines

Throughput and timings depend on CPU architecture, clock scaling, cache sizes, storage latency, OS/filesystem overhead (including `fsync`), Python build flags, and installed C codec library versions. Always compare runs recorded on the same machine and inspect the `environment` block saved in each JSON report.
