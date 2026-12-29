"""UI service layer bridging Streamlit uploads/downloads to DFC's existing APIs.

All disk I/O runs inside scoped ``tempfile.TemporaryDirectory`` sandboxes that are
automatically removed before returning. Temporary filesystem paths are scrubbed from
error messages so sensitive host paths are never exposed in the web interface.
"""

from __future__ import annotations

import json
import tempfile
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any

from dfc import (
    ArchiveMetadata,
    ArchiveVerificationResult,
    DetectionResult,
    DictionaryMetadata,
    VerificationResult,
    compress_file,
    compress_folder,
    decompress_file,
    detect_file,
    load_dictionary,
    select_strategy,
    train_dictionary,
    verify_archive,
    verify_file,
)
from dfc.strategies.codec_selector import CODEC_SPECS, detect_available_codecs


@dataclass(frozen=True, slots=True)
class UICompressionOutput:
    """In-memory artifacts and metrics returned from a compression run."""

    source_filename: str
    output_filename: str
    manifest_filename: str
    output_bytes: bytes
    manifest_bytes: bytes
    manifest_dict: dict[str, Any]
    detection: DetectionResult
    codec: str
    level: int
    mode: str
    original_size: int
    compressed_size: int
    compression_ratio: float
    space_saved_pct: float
    elapsed_s: float
    parallel_used: bool
    workers: int
    dictionary_applied: bool


@dataclass(frozen=True, slots=True)
class UIDecompressionOutput:
    """In-memory artifact and metrics returned from a decompression run."""

    source_filename: str
    output_filename: str
    restored_bytes: bytes
    codec: str
    source_size: int
    restored_size: int
    sha256: str
    dictionary_used: bool
    dict_id: str | None
    elapsed_s: float


@dataclass(frozen=True, slots=True)
class UIVerificationOutput:
    """Verification outcome and elapsed timing."""

    result: VerificationResult
    elapsed_s: float


@dataclass(frozen=True, slots=True)
class UIDictionaryOutput:
    """In-memory trained dictionary artifact and metadata."""

    output_filename: str
    dict_bytes: bytes
    dict_id: int
    metadata: DictionaryMetadata
    elapsed_s: float


@dataclass(frozen=True, slots=True)
class UIArchiveOutput:
    """In-memory TAR+Zstandard archive, manifest, verification, and timing."""

    folder_name: str
    archive_filename: str
    manifest_filename: str
    archive_bytes: bytes
    manifest_bytes: bytes
    metadata: ArchiveMetadata
    verification: ArchiveVerificationResult
    original_bytes: int
    compressed_bytes: int
    compression_ratio: float
    space_saved_pct: float
    elapsed_s: float


def format_bytes(size: int) -> str:
    """Format a byte count for concise human display."""
    if size < 1024:
        return f"{size} B"
    value = float(size)
    for unit in ("KB", "MB", "GB", "TB"):
        value /= 1024.0
        if value < 1024.0 or unit == "TB":
            if value >= 100:
                return f"{value:.0f} {unit}"
            return f"{value:.2f} {unit}"
    return f"{size} B"


def compute_ratio(original_size: int, compressed_size: int) -> float:
    """Return ``compressed_size / original_size`` (0.0 for empty input; lower is better)."""
    if original_size <= 0:
        return 0.0
    return compressed_size / original_size


def compute_space_saved_pct(original_size: int, compressed_size: int) -> float:
    """Return percentage of space saved relative to original size (0.0 for empty input)."""
    if original_size <= 0:
        return 0.0
    return ((original_size - compressed_size) / original_size) * 100.0


def safe_basename(raw_name: str, fallback: str = "uploaded.bin") -> str:
    """Validate and extract a safe single filename without traversal or separators."""
    candidate = (raw_name or "").strip()
    if not candidate:
        return fallback
    if "\x00" in candidate:
        raise ValueError("Filename contains an invalid null byte.")
    # Reject Windows/POSIX path separators and traversal segments.
    if "/" in candidate or "\\" in candidate:
        raise ValueError("Filename must not contain path separators.")
    if PurePosixPath(candidate).is_absolute() or PureWindowsPath(candidate).is_absolute():
        raise ValueError("Filename must not be an absolute path.")
    if PureWindowsPath(candidate).drive or ":" in candidate:
        raise ValueError("Filename must not contain a drive prefix or colon.")
    if candidate in (".", ".."):
        raise ValueError("Filename must not be '.' or '..'.")
    return candidate


def safe_relative_path(raw_path: str) -> PurePosixPath:
    """Validate a relative path for multi-file archive uploads (prevents traversal)."""
    normalized = (raw_path or "").strip().replace("\\", "/")
    if not normalized:
        raise ValueError("Relative path must not be empty.")
    if "\x00" in normalized:
        raise ValueError("Relative path contains an invalid null byte.")
    if PurePosixPath(normalized).is_absolute() or PureWindowsPath(raw_path).is_absolute():
        raise ValueError(f"Absolute path is not allowed: {raw_path!r}")
    if PureWindowsPath(raw_path).drive or ":" in normalized:
        raise ValueError(f"Drive prefix or colon is not allowed: {raw_path!r}")

    parts = [part for part in normalized.split("/") if part]
    if not parts:
        raise ValueError(f"Invalid relative path: {raw_path!r}")
    for part in parts:
        if part in (".", ".."):
            raise ValueError(f"Path traversal segment is not allowed: {raw_path!r}")
    return PurePosixPath(*parts)


def sanitize_error_message(message: str, temp_root: Path) -> str:
    """Scrub temporary sandbox directory paths from user-facing error strings."""
    cleaned = message
    variants = {
        str(temp_root),
        str(temp_root.resolve(strict=False)),
        str(temp_root).replace("\\", "/"),
        str(temp_root.resolve(strict=False)).replace("\\", "/"),
    }
    for variant in sorted(variants, key=len, reverse=True):
        if variant:
            cleaned = cleaned.replace(variant, "<workspace>")
    return cleaned


def get_codec_info() -> dict[str, dict[str, Any]]:
    """Return codec specs paired with live availability in the current environment."""
    available = detect_available_codecs()
    return {
        name: {
            "available": name in available,
            "min_level": spec.min_level,
            "max_level": spec.max_level,
            "default_level": spec.default_level,
            "optional": spec.optional,
            "supports_dict": spec.supports_dict,
        }
        for name, spec in CODEC_SPECS.items()
    }


def _write_temp_file(directory: Path, filename: str, data: bytes) -> Path:
    safe_name = safe_basename(filename)
    path = directory / safe_name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def _extract_manifest_output_name(manifest_bytes: bytes) -> str | None:
    try:
        parsed = json.loads(manifest_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None
    if not isinstance(parsed, dict):
        return None
    out_name = parsed.get("output_filename")
    if not isinstance(out_name, str):
        return None
    try:
        return safe_basename(out_name)
    except ValueError:
        return None


def run_compression(
    filename: str,
    data: bytes,
    *,
    mode: str = "auto",
    codec: str | None = None,
    level: int | None = None,
    threads: int | None = None,
    chunk_size: int | None = None,
    dict_bytes: bytes | None = None,
    dict_filename: str | None = None,
) -> UICompressionOutput:
    """Detect, select strategy, and compress uploaded bytes via DFC APIs."""
    with tempfile.TemporaryDirectory(prefix="dfc-ui-comp-") as tmp:
        tmp_dir = Path(tmp)
        try:
            src_path = _write_temp_file(tmp_dir, filename, data)
            detection = detect_file(src_path)

            dict_path: Path | None = None
            resolved_dict_id: str | None = None
            if dict_bytes is not None:
                dict_path = _write_temp_file(
                    tmp_dir,
                    dict_filename or "dictionary.dict",
                    dict_bytes,
                )
                loaded_dict = load_dictionary(dict_path)
                resolved_dict_id = str(loaded_dict.dict_id)

            plan = select_strategy(
                detection,
                mode=mode,
                codec=codec,
                level=level,
                threads=threads,
                chunk_size=chunk_size,
                dict_id=resolved_dict_id,
            )

            out_dir = tmp_dir / "out"
            out_dir.mkdir(parents=True, exist_ok=True)
            t0 = time.perf_counter()
            res = compress_file(
                src_path,
                plan,
                output_dir=out_dir,
                dict_path=dict_path,
            )
            elapsed_s = time.perf_counter() - t0

            out_bytes = res.output_path.read_bytes()
            mf_bytes = res.manifest_path.read_bytes()
            mf_dict = res.manifest.to_dict()
            orig_size = res.stats.original_size
            comp_size = res.stats.compressed_size

            return UICompressionOutput(
                source_filename=src_path.name,
                output_filename=res.output_path.name,
                manifest_filename=res.manifest_path.name,
                output_bytes=out_bytes,
                manifest_bytes=mf_bytes,
                manifest_dict=mf_dict,
                detection=detection,
                codec=res.manifest.codec,
                level=res.manifest.level,
                mode=res.manifest.mode,
                original_size=orig_size,
                compressed_size=comp_size,
                compression_ratio=compute_ratio(orig_size, comp_size),
                space_saved_pct=compute_space_saved_pct(orig_size, comp_size),
                elapsed_s=elapsed_s,
                parallel_used=res.manifest.parallel_used,
                workers=res.manifest.workers,
                dictionary_applied=res.manifest.dict_applied,
            )
        except Exception as exc:
            raise type(exc)(sanitize_error_message(str(exc), tmp_dir)) from exc


def run_verification(
    compressed_filename: str,
    compressed_bytes: bytes,
    manifest_filename: str,
    manifest_bytes: bytes,
    *,
    dict_bytes: bytes | None = None,
    dict_filename: str | None = None,
) -> UIVerificationOutput:
    """Verify uploaded compressed payload and ``.dfc`` manifest via ``verify_file``."""
    with tempfile.TemporaryDirectory(prefix="dfc-ui-ver-") as tmp:
        tmp_dir = Path(tmp)
        try:
            comp_path = _write_temp_file(tmp_dir, compressed_filename, compressed_bytes)
            mf_path = _write_temp_file(tmp_dir, manifest_filename, manifest_bytes)
            dict_path: Path | None = None
            if dict_bytes is not None:
                dict_path = _write_temp_file(
                    tmp_dir,
                    dict_filename or "dictionary.dict",
                    dict_bytes,
                )

            t0 = time.perf_counter()
            result = verify_file(mf_path, compressed_path=comp_path, dict_path=dict_path)
            elapsed_s = time.perf_counter() - t0

            sanitized_errors = [sanitize_error_message(err, tmp_dir) for err in result.errors]
            cleaned = VerificationResult(
                success=result.success,
                codec=result.codec,
                original_size=result.original_size,
                restored_size=result.restored_size,
                expected_sha256=result.expected_sha256,
                actual_sha256=result.actual_sha256,
                checksum_match=result.checksum_match,
                size_match=result.size_match,
                dictionary_used=result.dictionary_used,
                errors=sanitized_errors,
                expected_compressed_size=result.expected_compressed_size,
                actual_compressed_size=result.actual_compressed_size,
                compressed_size_match=result.compressed_size_match,
            )
            return UIVerificationOutput(result=cleaned, elapsed_s=elapsed_s)
        except Exception as exc:
            raise type(exc)(sanitize_error_message(str(exc), tmp_dir)) from exc


def run_decompression(
    compressed_filename: str,
    compressed_bytes: bytes,
    *,
    manifest_bytes: bytes | None = None,
    manifest_filename: str | None = None,
    codec: str | None = None,
    dict_bytes: bytes | None = None,
    dict_filename: str | None = None,
    verify_first: bool = True,
) -> UIDecompressionOutput:
    """Optionally verify and decompress uploaded bytes via DFC APIs."""
    with tempfile.TemporaryDirectory(prefix="dfc-ui-dec-") as tmp:
        tmp_dir = Path(tmp)
        try:
            comp_name = safe_basename(compressed_filename)
            if manifest_bytes is not None:
                # Preserve sidecar naming (<compressed>.dfc) so decompress_file loads it directly.
                mf_name = f"{comp_name}.dfc"
                comp_path = _write_temp_file(tmp_dir, comp_name, compressed_bytes)
                mf_path = _write_temp_file(tmp_dir, mf_name, manifest_bytes)
            else:
                comp_path = _write_temp_file(tmp_dir, comp_name, compressed_bytes)
                mf_path = None

            dict_path: Path | None = None
            if dict_bytes is not None:
                dict_path = _write_temp_file(
                    tmp_dir,
                    dict_filename or "dictionary.dict",
                    dict_bytes,
                )

            if verify_first and mf_path is not None:
                vr = verify_file(mf_path, compressed_path=comp_path, dict_path=dict_path)
                if not vr.success:
                    joined = "; ".join(sanitize_error_message(e, tmp_dir) for e in vr.errors)
                    raise ValueError(f"Integrity verification failed before decompression: {joined}")

            restored_dir = tmp_dir / "restored"
            restored_dir.mkdir(parents=True, exist_ok=True)
            default_out = restored_dir / (
                Path(comp_name).stem if Path(comp_name).stem else f"{comp_name}.restored"
            )
            if manifest_bytes is not None:
                # Prefer manifest's validated source_filename when available.
                try:
                    mf_json = json.loads(manifest_bytes.decode("utf-8"))
                    src_name = mf_json.get("source_filename")
                    if isinstance(src_name, str):
                        default_out = restored_dir / safe_basename(src_name)
                except (UnicodeDecodeError, json.JSONDecodeError, ValueError):
                    pass

            t0 = time.perf_counter()
            res = decompress_file(
                comp_path,
                destination=default_out,
                codec=codec,
                dict_path=dict_path,
                overwrite=True,
            )
            elapsed_s = time.perf_counter() - t0
            restored_bytes = res.output_path.read_bytes()

            return UIDecompressionOutput(
                source_filename=comp_name,
                output_filename=res.output_path.name,
                restored_bytes=restored_bytes,
                codec=res.codec,
                source_size=res.source_size,
                restored_size=res.restored_size,
                sha256=res.sha256,
                dictionary_used=res.dictionary_used,
                dict_id=res.dict_id,
                elapsed_s=elapsed_s,
            )
        except Exception as exc:
            raise type(exc)(sanitize_error_message(str(exc), tmp_dir)) from exc


def run_dictionary_training(
    files: Sequence[tuple[str, bytes]],
    *,
    dict_size: int = 112 * 1024,
    sample_size: int = 4096,
    max_samples: int = 1000,
    output_filename: str = "dfc_corpus.dict",
) -> UIDictionaryOutput:
    """Train a Zstandard dictionary from uploaded corpus files via ``train_dictionary``."""
    if not files:
        raise ValueError("Upload at least one corpus file to train a dictionary.")

    out_name = safe_basename(output_filename, fallback="dfc_corpus.dict")
    if not out_name.lower().endswith(".dict"):
        out_name = f"{out_name}.dict"

    with tempfile.TemporaryDirectory(prefix="dfc-ui-dict-") as tmp:
        tmp_dir = Path(tmp)
        try:
            corpus_dir = tmp_dir / "corpus"
            corpus_dir.mkdir(parents=True, exist_ok=True)
            paths: list[Path] = []
            seen: set[str] = set()
            for idx, (raw_name, raw_bytes) in enumerate(files):
                name = safe_basename(raw_name, fallback=f"sample_{idx}.txt")
                # Deduplicate colliding basenames deterministically.
                if name in seen:
                    stem = Path(name).stem
                    suffix = Path(name).suffix
                    name = f"{stem}_{idx}{suffix}"
                seen.add(name)
                paths.append(_write_temp_file(corpus_dir, name, raw_bytes))

            out_path = tmp_dir / out_name
            t0 = time.perf_counter()
            trained = train_dictionary(
                paths,
                dict_size=dict_size,
                sample_size=sample_size,
                max_samples=max_samples,
                output_path=out_path,
                overwrite=True,
            )
            elapsed_s = time.perf_counter() - t0
            safe_meta = DictionaryMetadata(
                path=out_name,
                dict_size=trained.metadata.dict_size,
                dict_id=trained.metadata.dict_id,
                source_file_count=trained.metadata.source_file_count,
                sample_count=trained.metadata.sample_count,
                sample_size=trained.metadata.sample_size,
                requested_dict_size=trained.metadata.requested_dict_size,
                max_samples=trained.metadata.max_samples,
            )
            return UIDictionaryOutput(
                output_filename=out_name,
                dict_bytes=out_path.read_bytes(),
                dict_id=trained.dict_id,
                metadata=safe_meta,
                elapsed_s=elapsed_s,
            )
        except Exception as exc:
            raise type(exc)(sanitize_error_message(str(exc), tmp_dir)) from exc


def run_folder_archive(
    files: Sequence[tuple[str, bytes]],
    *,
    folder_name: str = "archive_bundle",
    level: int = 8,
) -> UIArchiveOutput:
    """Pack uploaded files into a streaming ``.tar.zst`` archive and verify it."""
    if not files:
        raise ValueError("Upload at least one file to create an archive.")

    clean_folder = safe_basename(folder_name, fallback="archive_bundle")
    with tempfile.TemporaryDirectory(prefix="dfc-ui-arc-") as tmp:
        tmp_dir = Path(tmp)
        try:
            root_dir = tmp_dir / clean_folder
            root_dir.mkdir(parents=True, exist_ok=True)
            total_input_bytes = 0
            for raw_rel_path, raw_bytes in files:
                rel = safe_relative_path(raw_rel_path)
                dest = root_dir.joinpath(*rel.parts)
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(raw_bytes)
                total_input_bytes += len(raw_bytes)

            archive_path = tmp_dir / f"{clean_folder}.tar.zst"
            t0 = time.perf_counter()
            res = compress_folder(root_dir, dst=archive_path, level=level, overwrite=True)
            verification = verify_archive(res.manifest_path, archive_path=res.archive_path)
            elapsed_s = time.perf_counter() - t0

            sanitized_v = ArchiveVerificationResult(
                success=verification.success,
                archive_filename=verification.archive_filename,
                expected_compressed_size=verification.expected_compressed_size,
                actual_compressed_size=verification.actual_compressed_size,
                compressed_size_match=verification.compressed_size_match,
                archive_checksum_match=verification.archive_checksum_match,
                tar_checksum_match=verification.tar_checksum_match,
                errors=[sanitize_error_message(e, tmp_dir) for e in verification.errors],
            )
            orig_bytes = res.metadata.uncompressed_file_bytes or total_input_bytes
            comp_bytes = res.metadata.compressed_size

            return UIArchiveOutput(
                folder_name=clean_folder,
                archive_filename=res.archive_path.name,
                manifest_filename=res.manifest_path.name,
                archive_bytes=res.archive_path.read_bytes(),
                manifest_bytes=res.manifest_path.read_bytes(),
                metadata=res.metadata,
                verification=sanitized_v,
                original_bytes=orig_bytes,
                compressed_bytes=comp_bytes,
                compression_ratio=compute_ratio(orig_bytes, comp_bytes),
                space_saved_pct=compute_space_saved_pct(orig_bytes, comp_bytes),
                elapsed_s=elapsed_s,
            )
        except Exception as exc:
            raise type(exc)(sanitize_error_message(str(exc), tmp_dir)) from exc


def list_saved_benchmark_reports(results_dir: Path | None = None) -> list[Path]:
    """List existing JSON benchmark reports under ``benchmarks/results/``."""
    target = results_dir or (Path(__file__).resolve().parent / "benchmarks" / "results")
    if not target.exists() or not target.is_dir():
        return []
    return sorted(target.glob("benchmark_*.json"), reverse=True)


def load_benchmark_report(report_path: Path) -> dict[str, Any]:
    """Load a real saved JSON benchmark report from disk."""
    return json.loads(report_path.read_text(encoding="utf-8"))
