# DFC Production-Readiness Roadmap

**Status:** Step 10 — Design & Safety Planning Only (no new features implemented)  
**Scope:** Extension architecture, operational readiness, and safety gap analysis for the Dynamic File Compression Utility (DFC).  
**Baseline:** Steps 1–9 complete (`242 passed`, `0 failed`, `0 skipped`).

## Status Labels

Every capability in this document is explicitly classified as:

- **`IMPLEMENTED`** — Present in the current codebase and covered by automated tests.
- **`PARTIALLY IMPLEMENTED`** — Core building blocks exist, but production-grade behavior or coverage is incomplete.
- **`PROPOSED`** — Not implemented; documented for future phases.

---

## 1. Parallel Frames

### Current State

| Capability | Status | Current Implementation |
| --- | --- | --- |
| Bounded order-preserving parallel compression (Zstandard) | `IMPLEMENTED` | [parallel.py](../dfc/compressors/parallel.py) uses `ThreadPoolExecutor` with a FIFO `deque` bounded by `max_pending_chunks` (default `max(1, threads * 2)`), emitting concatenated RFC 8878 independent frames (`zstd_concatenated_frames`). |
| Empty-file and single-chunk fast paths | `IMPLEMENTED` | Single-chunk or `threads == 1` bypasses thread-pool overhead; empty inputs emit a valid empty frame via `empty_frame_fn`. |
| Per-worker dictionary isolation | `IMPLEMENTED` | [zstd_compressor.py](../dfc/compressors/zstd_compressor.py) builds a fresh `ZstdCompressor` and `ZstdCompressionDict` wrapper per chunk call so workers never share mutable C state. |
| Strict multi-frame Zstandard decompression | `IMPLEMENTED` | [zstd_decompressor.py](../dfc/decompressors/zstd_decompressor.py) uses `decompressobj()` in an explicit frame loop (checking `saw_input` and `in_frame`) to avoid silent truncation seen in `stream_reader(..., read_across_frames=True)`. |
| Parallel framing for gzip / bz2 / lzma / brotli | `PROPOSED` (currently serial) | Intentionally kept serial to avoid unsafe ad-hoc stream concatenation. |
| Frame index / seek table (random access) | `PROPOSED` | Not present; concatenated frames must currently be scanned sequentially from byte 0. |
| Parallel decompression | `PROPOSED` | Decompression runs single-threaded on the input stream. |
| Adaptive chunk sizing & optimized frame merging | `PROPOSED` | Chunk size is static per `CompressionPlan`. |

### Proposed Upgrades (Architecture-Compatible)

1. **Zstandard Skippable-Frame Seek Table (`PROPOSED`):** Append an RFC 8878 skippable frame (magic `0x184D2A50`–`0x184D2A5F`) containing `(compressed_offset, uncompressed_offset)` entries, and record `seek_table_present: bool` in a minor `.dfc` schema bump (`1.1.0`). Standard Zstd decoders automatically ignore skippable frames, preserving backward compatibility.
2. **Parallel Decompression & Range Access (`PROPOSED`):** Once a seek table exists, independent frame ranges can be decoded concurrently using a bounded FIFO writer mirroring `compress_parallel_frames`.
3. **Reusable `ZstdCompressionDict` / Thread-Local Contexts (`PROPOSED`):** Reuse immutable thread-local `ZstdCompressor` contexts per worker thread instead of reallocating dictionary wrappers on every chunk, reducing overhead on small chunk sizes.
4. **Adaptive Chunk Sizing & Merging (`PROPOSED`):** Extend `Strategy` (`execution_planner.py`) to size chunks based on file size, CPU count, and compression ratio targets; optionally merge undersized trailing chunks into the preceding frame to avoid tiny-frame overhead.
5. **Process-Pool Option (`PROPOSED`):** Evaluate `ProcessPoolExecutor` only if CPU-bound non-GIL-releasing codecs are ever added; Zstandard's C extension generally scales with threads.

---

## 2. Cloud Streaming

### Current State

| Capability | Status | Notes |
| --- | --- | --- |
| Local filesystem streaming (`BinaryIO`) | `IMPLEMENTED` | Compressors, decompressors, and archivers operate on bounded-memory `BinaryIO` streams. |
| Amazon S3 / Google Cloud Storage adapters | `PROPOSED` | No cloud SDK dependencies or remote URI handlers exist. |
| Multipart uploads, ranged reads, retry policies, resumable transfers | `PROPOSED` | Local atomic `os.replace` only. |

### Proposed Design (Architecture-Compatible)

Introduce an optional storage-transport abstraction (e.g., `dfc/storage/` with `StorageReader` / `StorageWriter` protocols) leaving `Detector`, `Strategy`, `Compressor`, `Decompressor`, and `Verifier` operating on stream interfaces.

- **Optional Dependencies:** Keep `boto3` (S3) and `google-cloud-storage` (GCS) strictly optional extras; missing cloud SDKs must never break local DFC usage.
- **Ranged Reads:** Support HTTP `Range` requests (e.g., `get_object(Range=...)` / GCS `download_as_bytes(start=..., end=...)`) so:
  - `Detector` can perform bounded head/middle/tail sampling without downloading entire objects.
  - Future seek-table-indexed Zstandard archives can fetch only requested frames.
- **Streaming Writes & Multipart Uploads:** Stream compressed chunks directly into fixed-size multipart upload parts (e.g., 8–64 MiB buffers for S3 multipart limits; 10,000-part max requires scaling part size dynamically for multi-TB files) with zero full-file buffering on disk or RAM. Commit the sidecar `.dfc` manifest only after the payload upload completes and returns an ETag/generation ID.
- **Retries & Idempotency:** Apply exponential backoff with full jitter for transient HTTP `429`/`5xx`/socket errors. Bind retries to part numbers or generation preconditions (`If-Match` / `if_generation_match`) to prevent clobbering concurrent writes.
- **Interrupted Transfers:** Persist multipart `upload_id` and completed part ETags to enable resume after crashes, or explicitly invoke abort-multipart-upload / GCS cleanup lifecycle rules so orphaned parts do not accumulate billing charges.
- **Verification Integration:** Verify object checksums (SHA-256 metadata / streaming re-read) and record remote URI, bucket, key, ETag/generation, and version ID in an extended manifest version without storing credentials.

---

## 3. Encryption

### Current State

| Capability | Status | Notes |
| --- | --- | --- |
| Authenticated encryption (AES-GCM) | `PROPOSED` | DFC performs lossless compression and SHA-256 integrity checking only; no cryptographic confidentiality exists. |
| Envelope encryption / KMS integration | `PROPOSED` | Not implemented. |
| Key rotation and encrypted manifest support | `PROPOSED` | Not implemented. |

### Proposed Design (Architecture-Compatible)

Layer encryption strictly as a **compress-then-encrypt** pipeline stage (and **decrypt-then-decompress** on restore):

```text
Input -> Compressor -> AEAD Encryptor -> Output
Output -> AEAD Decryptor -> Decompressor -> Restored File
```

Encrypting before compression destroys redundancy and breaks codec efficiency.

- **Cipher & Framing:** Use **AES-256-GCM** (via optional `cryptography` package) over chunked records (e.g., 64 KiB–1 MiB frames) so memory stays bounded and truncation/reordering is caught immediately before releasing plaintext. Authenticate chunk index, total/final-chunk flag, format version, and manifest identifier as **Additional Authenticated Data (AAD)**.
- **Envelope Encryption & KMS:** Generate a unique random **Data Encryption Key (DEK)** per file/archive. Wrap the DEK using a **Key Encryption Key (KEK)** managed by an external KMS (AWS KMS, Google Cloud KMS, or HashiCorp Vault). Store only the wrapped DEK, `kms_key_id`/`key_version`, and cipher metadata in the `.dfc` manifest — never plaintext keys.
- **Nonce Management:** Generate a unique 96-bit nonce per encrypted object/stream (CSPRNG base nonce or KMS-scoped key + deterministic monotonic counter per chunk). Never reuse a `(DEK, nonce)` pair; enforce strict chunk-count limits per DEK (well below $2^{32}$ chunks).
- **Authentication Failures:** Fail closed immediately on any GCM tag mismatch, truncated final chunk, or out-of-order chunk. Remove temporary output files and never expose unauthenticated plaintext to the caller or decompressor.
- **Key Rotation:** Support transparent KEK rotation by re-wrapping stored DEKs without re-compressing or re-encrypting large payloads. Version `key_id` / `key_version` in the manifest so older objects remain decryptable while new objects use the active KEK.

---

## 4. Deduplication

### Current State

| Capability | Status | Notes |
| --- | --- | --- |
| Whole-file / intra-file compression | `IMPLEMENTED` | Existing codecs deduplicate redundancy within a single stream (or within a single TAR+Zstd archive). |
| Dictionary compression across similar text files (Step 5 — **not** block deduplication) | `IMPLEMENTED` (compression only) | [dictionary_trainer.py](../dfc/dictionary_trainer.py) trains Zstd dictionaries to improve compression of similar text files. This is statistical compression modeling, **not** storage-level content deduplication (it does not eliminate identical byte blocks or store shared chunks). |
| Content-defined chunking (CDC) / cross-file block deduplication | `PROPOSED` | Not implemented. |

### Proposed Design

1. **Content-Defined Chunking (Rabin Fingerprints):** Roll a Rabin fingerprint window across input streams to place chunk boundaries where `(fingerprint & mask) == 0`, bounded by `[min_chunk, max_chunk]` (e.g., 4 KiB / 16 KiB target / 64 KiB max). This avoids the boundary-shift problem of fixed-size chunking when bytes are inserted or deleted near the start of a file.
2. **Chunk Identification & Storage:** Hash each chunk with **SHA-256** (content address). Store unique chunks (optionally individually Zstd-compressed) in a sharded content-addressed store (CAS) keyed by digest, and write a lightweight **recipe manifest** listing ordered `(chunk_sha256, raw_size)` entries plus overall `original_sha256` and `original_size`.
3. **Reuse & Reconstruction:** Before writing a chunk, check whether its SHA-256 digest already exists in the CAS index. Reconstruction streams chunks in recipe order, decompresses each if compressed, verifies each chunk digest and the final stream SHA-256, and commits atomically.
4. **Integrity & Collision Considerations:**
   - SHA-256 provides strong collision resistance ($2^{128}$ birthday bound), and per-chunk plus whole-file digest verification detects bit rot or corrupted store entries.
   - Optional byte-for-byte comparison on write can defend against theoretical collisions if required by high-assurance compliance policies.
   - **Garbage collection:** Track chunk references atomically (reference counts or mark-and-sweep across committed manifests) so deleting one file never removes a chunk still referenced by another.
   - **Encryption interaction:** Standard per-file random DEKs defeat cross-file deduplication; if both are required, either compress+deduplicate within a tenant trust boundary before encrypting each unique chunk, or evaluate keyed convergent encryption carefully (disclosing confirmation-of-a-file leakage risks).

---

## 5. Telemetry

### Current State (Offline Benchmark & Manifest Reporting — Not Live Telemetry)

| Capability | Status | Current Implementation |
| --- | --- | --- |
| Benchmark JSON / CSV reporting | `IMPLEMENTED` | [benchmark_dfc.py](../benchmarks/benchmark_dfc.py) writes timestamped JSON + CSV under `benchmarks/results/` with environment metadata, median/mean timings, throughput (MB/s), ratio (`compressed_size / original_size`), `tracemalloc` peak Python allocations (explicitly excluding native C RSS), and archive-vs-individual comparisons. |
| Per-operation timing & metadata in manifests | `IMPLEMENTED` | `CompressionManifest` records `started_at`, `finished_at`, `duration_ms`, `codec`, `level`, `mode`, `original_size`, `compressed_size`, `compression_ratio`, `parallel_used`, `workers`, and `dict_applied`. |
| Standardized ratio definition across modules | `PARTIALLY IMPLEMENTED` | **Discrepancy noted:** [manifest.py](../dfc/manifest.py#L114-L117) computes `original_size / compressed_size`, whereas [benchmark_dfc.py](../benchmarks/benchmark_dfc.py#L46-L49) computes `compressed_size / original_size`. Standardize explicitly (e.g., rename/document `space_saving_ratio` vs `expansion_factor`) in telemetry events and future schema revisions. |
| Live operational telemetry (metrics / structured logs / tracing) | `PROPOSED` | No OpenTelemetry, Prometheus, or structured event sink exists. |

### Proposed Operational Telemetry

- **Opt-In Hook Interface:** Add a lightweight `TelemetrySink` callback/protocol (no-op by default) invoked by `Compressor`, `Decompressor`, `Verifier`, `Archive`, and `CLI` so telemetry stays zero-overhead when disabled and adds no mandatory dependencies.
- **Metrics to Emit:**
  - `dfc_bytes_processed_total{op, codec}`
  - `dfc_operation_duration_seconds{op, codec, level, mode, parallel}`
  - `dfc_compression_ratio` (explicitly standardized as `compressed_size / original_size`)
  - `dfc_codec_selected_total{codec, mode, content_category, confidence_bucket}`
  - `dfc_failures_total{op, codec, error_class}` (e.g., `codec_unavailable`, `checksum_mismatch`, `dict_mismatch`, `io_error`)
  - `dfc_dictionary_applied_total{applied}`
- **Privacy & Sensitive-Data Handling:**
  - Never emit raw file contents, dictionary bytes, encryption keys, credentials, or exception messages containing data snippets.
  - Redact or hash full filesystem paths and filenames by default (`path_sha256` prefix or omit entirely) when exporting outside the local host.
  - Keep telemetry strictly opt-in with documented retention and explicit disable controls (e.g., `--no-telemetry` / env flag).

---

## 6. Safety

### Existing Protections

| Protection | Status | Current Implementation |
| --- | --- | --- |
| Original source preservation | `IMPLEMENTED` | No DFC operation deletes or modifies source files; `_paths_refer_to_same_file()` blocks source overwrites. |
| Overwrite protection | `IMPLEMENTED` | Refuses existing destinations/manifests unless `overwrite=True` / `--overwrite`. |
| Atomic sibling temp writes & overwrite rollback | `IMPLEMENTED` | [output_manager.py](../dfc/output_manager.py), [compressor.py](../dfc/compressor.py), and [archive.py](../dfc/archive.py) write to `.tmp` siblings, call best-effort `fsync` (`OSError` currently ignored), swap via `os.replace`, clean temps on failure, and back up/restore existing payloads if manifest replacement fails. |
| Manifest & archive verification | `IMPLEMENTED` | [verifier.py](../dfc/verifier.py) checks `compressed_size`, `original_size`, `original_sha256`, and dict ID via streaming temp restoration (always unlinked). [archive.py](../dfc/archive.py) checks `compressed_size`, `archive_sha256`, and `tar_sha256` in constant memory without extraction. |
| Path traversal & manifest basename checks | `IMPLEMENTED` | `safe_manifest_filename()` rejects separators, null bytes, drive prefixes, absolute paths, `.`/`..`; `verify_file()`, `verify_archive()`, and `decompress_file()` check resolved-parent confinement and never load dictionary paths from untrusted manifests. |
| Archive symlink safety & exclusion | `IMPLEMENTED` | `compress_folder()` uses `followlinks=False`, skips file/directory symlinks (`symlinks_skipped`), and excludes `.dfc`, `.tmp`, and output/manifest paths from self-inclusion. |
| Explicit truncation detection (Zstd) | `IMPLEMENTED` | `ZstdDecompressor` detects incomplete/truncated frames and empty streams explicitly. |
| Verify-before-delete workflow | `PROPOSED` | Not implemented because DFC never deletes sources. |
| Archive extraction safety | `PROPOSED` | Extraction itself is not implemented; only read-only `verify_archive()` exists. |
| Decompression resource limits (bomb protection) | `PROPOSED` | No maximum output bytes or expansion-ratio cap during decompression/verification. |
| Hardened manifest parsing bounds | `PARTIALLY IMPLEMENTED` | `manifest.py` validates types strictly (rejects bool-as-int, negative counts, bad hex) but has no file-size cap before `read_text()`; `archive._load_archive_metadata()` uses looser `int()` coercion rather than strict type/non-negative checks. |
| Crash consistency across payload + manifest pair | `PARTIALLY IMPLEMENTED` | Handles Python/OS exceptions via backup rollback, but a hard `SIGKILL`/power loss between the two `os.replace()` calls (or ignored `fsync` `OSError`) can leave payload/manifest out of sync or leave orphan `.tmp` files. |

### Remaining Gaps & Recommended Mitigations

1. **Verify-Before-Source-Deletion (`PROPOSED`):** If a future `--delete-source` option is ever requested, mandate an explicit post-compression `verify_file()` / `verify_archive()` pass, confirm source file inode/size/mtime remained unchanged during compression, and default to moving sources to a quarantine/trash location before hard deletion.
2. **Archive Extraction Path Traversal (`PROPOSED`):** When archive extraction is introduced, require Python 3.12+ `tarfile` `data` filter (or equivalent explicit validator on 3.10–3.11) that blocks absolute paths, `..` traversal ("Zip Slip"), symlinks/hardlinks escaping the target root, FIFOs, and device nodes; sanitize file permissions and enforce max file count and total extracted bytes.
3. **Decompression Resource Limits (`PROPOSED`):** Add configurable `max_output_bytes` and `max_expansion_ratio` guards to `BaseDecompressor` / `Decompressor` / `verify_file()` / `verify_archive()` to defend against decompression bombs (e.g., multi-GB zero runs expanding from a few KB). Also enforce a sane Zstd frame memory/window limit (`max_window_size`) where the binding exposes it.
4. **Malformed Inputs (`PARTIALLY IMPLEMENTED`):**
   - Cap maximum `.dfc` manifest JSON read size (e.g., 1 MiB) before parsing to prevent memory exhaustion.
   - Align `archive._load_archive_metadata()` with `manifest.py`'s strict integer/hex/non-negative validation helpers (reject booleans, negative counts, invalid SHA-256 digests, and invalid `codec` strings).
   - Add fuzz/property-based tests (`hypothesis`) against `load_manifest()`, `_load_archive_metadata()`, and all decompressors.
5. **Interrupted Operations (`PARTIALLY IMPLEMENTED`):**
   - Log or surface `fsync` failures when running in strict durability mode instead of silently ignoring `OSError` in `fsync_handle()`.
   - Add an explicit recovery/doctor command to detect and clean stale `.tmp` sibling files and flag mismatched payload/manifest pairs left by hard crashes.
   - Consider embedding or journaling a compact commit marker (or single-file self-contained container format in a future v2 schema) where atomic single-file commit guarantees are required.

---

## 7. Suggested Implementation Priority & Dependencies

| Priority | Workstream | Why / Ordering | Key Dependencies |
| --- | --- | --- | --- |
| **P0 — Immediate Hardening** | Safety: decompression resource limits, manifest size cap, strict `archive._load_archive_metadata()` validation, ratio-definition alignment | Low-effort fixes that close DoS/malformed-input gaps and eliminate metric ambiguity before any external deployment. | None (stdlib only). |
| **P1 — Core Reliability** | Safety: safe archive extraction + optional verify-before-delete + stale `.tmp` recovery; Telemetry: opt-in `TelemetrySink` | Unlocks safe end-to-end backup/restore workflows and production observability without changing storage formats. | P0 hardening; optional OpenTelemetry SDK for external export. |
| **P2 — Scale & Access** | Parallel Frames: Zstd skippable-frame seek table, parallel decompression, thread-local dict reuse | Enables random access and faster multi-core restores while keeping standard RFC 8878 decoders compatible. | Minor `.dfc` schema bump (`1.1.0`). |
| **P3 — Security** | Encryption: chunked AES-256-GCM + envelope encryption + KMS + key rotation | Required before storing sensitive backups on untrusted local or cloud storage. | Optional `cryptography` (+ cloud KMS SDKs); schema bump for crypto metadata. |
| **P4 — Cloud Storage** | Cloud Streaming: S3 / GCS adapters, ranged reads, multipart uploads, retry/resume | Builds directly on ranged reads (seek table) and encryption-before-upload. | Optional `boto3` / `google-cloud-storage`; P2/P3 recommended first. |
| **P5 — Storage Efficiency** | Deduplication: Rabin CDC + CAS store + ref-counted GC | Highest architectural complexity (new store lifecycle, GC, encryption trade-offs); best pursued once P0–P4 stabilize. | Content-addressed storage backend; clear interaction policy with P3 encryption. |

---

## 8. Compatibility Notes

- All proposed extensions preserve the existing pipeline: **Input Manager → Detector → Strategy → Compressor → Verifier → Manifest/Metadata → CLI/API**.
- All new external libraries (`cryptography`, `boto3`, `google-cloud-storage`, OpenTelemetry exporters) remain strictly **optional** extras.
- Future manifest additions should increment the `.dfc` minor schema version (`1.x`) for backward-compatible fields, reserving major version (`2.0`) for breaking format changes.
- **No code changes, new features, or Step 11 work were performed in Step 10.**
