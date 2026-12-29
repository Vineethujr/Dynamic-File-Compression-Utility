# Dynamic File Compression Utility (DFC)

A modular, cross-platform, content-aware lossless compression utility built in Python — featuring a streaming compression engine, SHA-256 manifest verification, optional Zstandard dictionary training, TAR+Zstandard archiving, a CLI, and a Streamlit web dashboard.

---

## Project Overview

Traditional compression tools force users to guess which codec and compression level suit each file, often wasting CPU time on already-compressed media or leaving storage savings on the table for structured text.

**DFC** solves this with a bounded-memory pipeline:

1. **Inspects** incoming files using magic-byte signatures, supplementary MIME hints, bounded head/middle/tail sampling, Shannon byte entropy, and text/delimiter analysis.
2. **Selects** an appropriate codec, compression level, chunk size, thread count, or `store` passthrough based on content characteristics and user mode (`auto`, `fast`, `balanced`, `max`, plus API modes `archive` and `ndjson`).
3. **Compresses** via streaming adapters without loading entire large files into memory.
4. **Records** a versioned `.dfc` JSON manifest with SHA-256 checksums and execution metadata.
5. **Verifies** restored size, compressed size, SHA-256 integrity, and dictionary ID before accepting outputs.

---

## Features

All features below are implemented and covered by automated tests:

- **Automatic Compression Strategy Selection:** Detects content type, entropy, and already-compressed formats; applies conservative fallbacks when detection confidence is low.
- **Multiple Compression Codecs:** `gzip`, `bz2`, `lzma`/`xz`, `zstd` (optional), `brotli` (optional), and `store` (uncompressed copy passthrough).
- **Streaming Compression & Decompression:** Bounded-memory `BinaryIO` processing with atomic temporary-file writes, best-effort `fsync`, overwrite protection, and rollback on manifest failures.
- **Parallel Zstandard Compression:** Order-preserving bounded FIFO `ThreadPoolExecutor` emitting RFC 8878 concatenated independent frames, with explicit truncation detection on decode.
- **Optional Zstandard Dictionary Training:** Deterministic bounded corpus sampling using `zstandard.train_dictionary`, real dictionary ID validation, and serial/parallel dictionary-backed compression.
- **Integrity Verification:** Manifest-based validation (`verify_file()` and `verify_archive()`) checking compressed size, restored size, SHA-256 checksums, and dictionary IDs, with safe basename and parent-confinement checks.
- **Folder / Archive Compression:** Streaming `Folder -> TAR (PAX) -> Zstandard (.tar.zst)` archiving with `followlinks=False` symlink skipping and dedicated `dfc.archive` metadata (no unsafe extraction).
- **Streamlit Web Dashboard:** Interactive 6-page UI for compressing, verifying, decompressing, training dictionaries, building folder archives, and inspecting session metrics & saved benchmarks.
- **CLI Support:** Cross-platform `argparse` CLI runnable via `python -m dfc`, `python -m dfc.cli`, or `dfc` (after `pip install -e .`).
- **Compression Statistics:** Live session KPIs and charts in Streamlit plus standalone reproducible JSON/CSV benchmark reporting.

---

## Technologies Used

- **Language:** Python 3.10+
- **Standard Library:** `gzip`, `bz2`, `lzma`, `tarfile`, `hashlib`, `mimetypes`, `argparse`, `concurrent.futures`, `tempfile`, `pathlib`, `json`, `csv`, `tracemalloc`
- **Optional Codecs:** [`zstandard`](https://pypi.org/project/zstandard/) (`>=0.22.0`), [`brotli`](https://pypi.org/project/brotli/) (`>=1.1.0`)
- **Web Interface:** [`streamlit`](https://pypi.org/project/streamlit/) (`>=1.35.0`) (with `pandas` included transitively)
- **Testing:** [`pytest`](https://pypi.org/project/pytest/) (`>=8.0.0`)

---

## Installation

### Prerequisites
- Python **3.10 or newer**
- `pip`

### 1. Clone / Open the Repository

```bash
git clone <your-repository-url>
cd Dynamic-File-Compression-Utility
```

### 2. Create a Virtual Environment & Install Dependencies (One-Time Setup)

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**Linux / macOS:**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**Optional: Editable Package Install (enables bare `dfc` command):**
```bash
pip install -e ".[all,dev]"
```

> Core codecs (`gzip`, `bz2`, `lzma`, `store`) require only the Python standard library. Installing `zstandard` and `brotli` enables full codec, dictionary, and `.tar.zst` archive support.

---

## Run the Project

After completing the one-time installation above, launch the Streamlit web dashboard with a single command:

```bash
python run.py
```

`run.py` checks that Streamlit is available in your active Python interpreter (without modifying your environment or auto-installing packages) and launches `app.py` in your default browser.

---

## Application Usage (Streamlit Dashboard)

Use the sidebar to navigate between six pages:

- **Overview:** Architecture summary, live codec availability, and session operation count.
- **Compress File:** Upload a file, choose a mode (`auto`, `fast`, `balanced`, `max`), optionally override codec, compression level, parallel Zstd threads, or `.dict` file, view compression metrics (`Original`, `Compressed`, `Ratio (C/O)`, `Space Saved`, `Time`), and download **both** the compressed file and its `.dfc` manifest.
- **Decompress & Verify:**
  - *Verify Integrity*: upload the compressed/stored file and `.dfc` manifest (+ optional `.dict`) to validate compressed size, restored size, SHA-256, and dictionary ID.
  - *Decompress / Restore*: upload the compressed file (and recommended `.dfc` manifest). When a manifest is supplied, integrity verification runs by default before releasing the restored file download.
- **Dictionary Training:** Upload repetitive text corpus files, configure dictionary/sample sizes, train a `.dict` file with its real Zstandard dictionary ID, and download it.
- **Folder Archive:** Upload multiple files (with optional editable relative subfolder paths; traversal segments like `..` are rejected) to create and automatically verify a `.tar.zst` archive and download both the archive and manifest.
- **Statistics & Benchmarks:** Review live session operation charts/tables or browse real saved reports under `benchmarks/results/`.

---

## CLI Usage

Invoke the CLI with `python -m dfc`, `python -m dfc.cli`, or `dfc` (when installed via `pip install -e .`):

```bash
# Compress a single file
python -m dfc compress path/to/file.log --mode auto

# Compress a directory recursively
python -m dfc compress path/to/folder --recursive --mode balanced

# Decompress a compressed or stored file
python -m dfc decompress path/to/file.log.zst --output restored.log

# Verify integrity against a .dfc manifest
python -m dfc verify path/to/file.log.zst.dfc

# Train an optional Zstandard dictionary from a corpus
python -m dfc train-dict --glob "samples/*.log" --size 16384 --output corpus.dict

# Create a streaming TAR + Zstandard archive
python -m dfc compress-folder path/to/folder --level 8 --output backup.tar.zst
```

Exit codes: `0` success · `1` operation failure · `2` invalid arguments/usage · `3` verification failure.

---

## Run Tests

```bash
python -m pytest -v
```

The test suite covers detection, strategy selection, streaming codecs, parallel Zstandard framing, dictionary training, decompression, verification, CLI behavior, TAR+Zstandard archiving, round-trip integrity, edge cases, and Streamlit service/UI rendering.

---

## Project Architecture

```text
Input -> Detector -> Strategy -> Compressor -> Manifest (.dfc)
                                                    |
                             Decompressor / Verifier <+
                                       ^
             CLI (dfc/cli.py)  &  Streamlit UI (app.py -> ui_services.py)
```

```text
Dynamic-File-Compression-Utility/
├── dfc/                         # Core compression package
│   ├── __init__.py              # Public Python API (__version__ = 0.1.0)
│   ├── __main__.py              # Enables `python -m dfc`
│   ├── detector.py              # + detection/ (magic, MIME, sampler, entropy, text)
│   ├── strategy.py              # + strategies/ (mode, codec, level, execution plan)
│   ├── compressor.py            # + compressors/ (codecs, store, parallel Zstd)
│   ├── decompressor.py          # + decompressors/ (codecs, store)
│   ├── verifier.py              # Streaming manifest integrity verifier
│   ├── manifest.py              # Versioned .dfc JSON manifest & traversal guards
│   ├── output_manager.py        # Safe path resolution & atomic temp-file writes
│   ├── dictionary_trainer.py    # Optional Zstandard dictionary training & loader
│   ├── archive.py               # Streaming TAR + Zstandard archiving & verification
│   └── cli.py                   # Cross-platform CLI
├── tests/                       # Automated pytest suite (12 modules)
├── benchmarks/                  # Synthetic dataset generator, runner & saved results
│   ├── README.md
│   └── results/
├── docs/
│   ├── FEATURE_SAMPLES.md       # Copy-paste API & CLI usage examples
│   ├── PRODUCTION_ROADMAP.md    # Step 10 extensions & safety roadmap
│   └── screenshots/             # Streamlit UI screenshots
├── sample_files/                # Ready-to-upload sample files + README
├── .github/
│   ├── workflows/ci.yml         # Cross-platform pytest CI workflow
│   └── PULL_REQUEST_TEMPLATE.md
├── app.py                       # Streamlit web dashboard
├── run.py                       # One-command Streamlit launcher
├── ui_services.py               # Scoped temp-dir service layer for Streamlit
├── requirements.txt             # Dependencies for full local setup
├── pyproject.toml               # PEP 621 packaging metadata & `dfc` script
├── .gitignore                   # Excludes caches, venvs, secrets & temp artifacts
└── README.md
```

---

## Screenshots

Captured from the running Streamlit dashboard ([all screenshots](docs/screenshots/)):

| Overview | Compress File |
| --- | --- |
| ![Overview Dashboard](docs/screenshots/01_Overview.png) | ![Compress File](docs/screenshots/02_Compress_1.png) |
| **Verify Integrity** | **Integrity Failure Detected** |
| ![Verify Integrity](docs/screenshots/05_Verify_Integrety.png) | ![Integrity Failed](docs/screenshots/07_Integrity_Failed.png) |
| **Dictionary Training** | **Folder Archive (`.tar.zst`)** |
| ![Dictionary Training](docs/screenshots/09_Dict_Training.png) | ![Folder Archive](docs/screenshots/10_Archive.png) |
| **Session Statistics** | **Saved Benchmarks** |
| ![Session Statistics](docs/screenshots/11_Stats.png) | ![Benchmarks](docs/screenshots/12_BenchMark.png) |

Ready-to-upload demo files are in [`sample_files/`](sample_files/README.md), and copy-paste Python/CLI examples are in [docs/FEATURE_SAMPLES.md](docs/FEATURE_SAMPLES.md).

---

## Benchmarks

Benchmarks are standalone (separate from `pytest`) and use deterministic seeded synthetic datasets (`logs`, `csv`, `json`, `ndjson`, `random_binary`, `repeated_text`, `many_small`, `large_file`).

```bash
python benchmarks/generate_datasets.py ./tmp_datasets --base-size-kb 512 --large-size-kb 4096 --small-count 200 --seed 42
python benchmarks/benchmark_dfc.py --warmup 1 --repeats 3
```

Methodology and metric definitions (`compression_ratio = compressed_size / original_size`, throughput in MB/s via `time.perf_counter()`, `tracemalloc` Python-only memory note) are documented in [benchmarks/README.md](benchmarks/README.md). Sample recorded outputs from local runs are available in [`benchmarks/results/`](benchmarks/results/).

---

## Known Limitations

- **Ratio convention difference:** `.dfc` manifests store `original_size / compressed_size`, while the CLI, Streamlit UI, and benchmarks report `compressed_size / original_size` (lower is better).
- **Archive extraction:** Not implemented yet; only read-only `verify_archive()` is provided to avoid unsafe TAR extraction.
- **CLI extras:** `verify_archive()` is available in the Python API (`dfc.verify_archive`), with no `verify-archive` CLI subcommand yet; `dfc compress --mode` exposes `auto`, `fast`, `balanced`, `max`.
- **Decompression limits:** Output-size/expansion-ratio bomb caps and manifest JSON size caps are deferred roadmap items.

---

## Future Improvements (Proposed — Not Yet Implemented)

See [docs/PRODUCTION_ROADMAP.md](docs/PRODUCTION_ROADMAP.md) for the prioritized design roadmap:

- **Parallel Frames:** Zstandard skippable-frame seek tables, random-access reads, and parallel decompression.
- **Cloud Streaming:** Optional S3 / Google Cloud Storage adapters with ranged reads, multipart uploads, retries, and resumable transfers.
- **Encryption:** Compress-then-encrypt chunked AES-256-GCM with KMS envelope encryption and key rotation.
- **Deduplication:** Content-defined chunking (Rabin fingerprints) with a SHA-256 content-addressed store.
- **Telemetry:** Opt-in operational metrics with privacy redaction.
- **Safety Hardening:** Decompression resource limits, safe archive extraction, verify-before-delete, stricter archive manifest validation, and crash-recovery tools.

---

## License

No license has been selected or applied yet. Before publishing publicly, choose an appropriate open-source license (such as MIT, Apache-2.0, or GPL-3.0) and add a `LICENSE` file.
