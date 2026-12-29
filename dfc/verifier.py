"""Manifest-based integrity verification for DFC compressed and stored outputs."""

from __future__ import annotations

import os
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from dfc.decompressors import (
    DEFAULT_DECOMPRESS_CHUNK_SIZE,
    CodecUnavailableError,
    DecompressionError,
    get_decompressor,
)
from dfc.dictionary_trainer import DictionaryError, load_dictionary
from dfc.manifest import CompressionManifest, ManifestValidationError, load_manifest
from dfc.output_manager import safe_unlink


@dataclass(frozen=True, slots=True)
class VerificationResult:
    """Structured outcome returned by :func:`verify_file`."""

    success: bool
    codec: str | None
    original_size: int | None
    restored_size: int | None
    expected_sha256: str | None
    actual_sha256: str | None
    checksum_match: bool
    size_match: bool
    dictionary_used: bool
    errors: list[str] = field(default_factory=list)
    expected_compressed_size: int | None = None
    actual_compressed_size: int | None = None
    compressed_size_match: bool = False

    def to_dict(self) -> dict[str, Any]:
        """Convert the verification result to a JSON-serializable dictionary."""
        return asdict(self)


def _create_verification_temp(directory: Path) -> Path:
    """Allocate a temporary restored file inside ``directory``."""
    fd, raw_name = tempfile.mkstemp(prefix=".dfc-verify-", suffix=".tmp", dir=str(directory))
    os.close(fd)
    return Path(raw_name)


def verify_file(
    manifest_path: str | os.PathLike[str],
    compressed_path: str | os.PathLike[str] | None = None,
    dict_path: str | os.PathLike[str] | None = None,
    *,
    chunk_size: int = DEFAULT_DECOMPRESS_CHUNK_SIZE,
) -> VerificationResult:
    """Verify a DFC output file against its ``.dfc`` manifest by streaming restoration.

    Validates the compressed file size against ``manifest.compressed_size`` as well as
    restored byte length and incremental SHA-256 against ``original_size`` and
    ``original_sha256``. Always removes the temporary restored file before returning.
    """
    mf_path = Path(manifest_path)

    # 1. Load and validate manifest.
    manifest: CompressionManifest
    try:
        manifest = load_manifest(mf_path)
    except FileNotFoundError:
        return VerificationResult(
            success=False,
            codec=None,
            original_size=None,
            restored_size=None,
            expected_sha256=None,
            actual_sha256=None,
            checksum_match=False,
            size_match=False,
            dictionary_used=False,
            errors=[f"Missing manifest file: {mf_path.name}"],
        )
    except (IsADirectoryError, ManifestValidationError, OSError) as exc:
        return VerificationResult(
            success=False,
            codec=None,
            original_size=None,
            restored_size=None,
            expected_sha256=None,
            actual_sha256=None,
            checksum_match=False,
            size_match=False,
            dictionary_used=False,
            errors=[f"Invalid manifest: {exc}"],
        )

    codec = manifest.codec
    expected_size = manifest.original_size
    expected_compressed_size = manifest.compressed_size
    expected_sha256 = manifest.original_sha256
    needs_dict = bool(manifest.dict_applied or (codec == "zstd" and manifest.dict_id is not None))

    def _fail(
        message: str,
        *,
        dictionary_used: bool = False,
        actual_compressed_size: int | None = None,
        compressed_size_match: bool = False,
        extra_errors: list[str] | None = None,
    ) -> VerificationResult:
        errs = list(extra_errors) if extra_errors else []
        errs.append(message)
        return VerificationResult(
            success=False,
            codec=codec,
            original_size=expected_size,
            restored_size=None,
            expected_sha256=expected_sha256,
            actual_sha256=None,
            checksum_match=False,
            size_match=False,
            dictionary_used=dictionary_used,
            errors=errs,
            expected_compressed_size=expected_compressed_size,
            actual_compressed_size=actual_compressed_size,
            compressed_size_match=compressed_size_match,
        )

    # 2. Identify compressed/stored payload path safely.
    if compressed_path is not None:
        target_path = Path(compressed_path)
    else:
        mf_dir = mf_path.parent.resolve(strict=False)
        target_path = mf_path.parent / manifest.output_filename
        resolved_target = target_path.resolve(strict=False)
        if resolved_target.parent != mf_dir:
            return _fail(
                "Invalid manifest: resolved output path escapes manifest directory"
            )

    if not target_path.exists():
        return _fail(f"Missing compressed output file: {target_path.name}")
    if target_path.is_dir():
        return _fail(f"Compressed output path is a directory: {target_path.name}")

    # 2b. Validate actual compressed file size against manifest.compressed_size.
    try:
        actual_compressed_size = target_path.stat().st_size
    except OSError as exc:
        return _fail(f"I/O error inspecting compressed file size: {exc}")

    compressed_size_match = actual_compressed_size == expected_compressed_size
    pre_errors: list[str] = []
    if not compressed_size_match:
        pre_errors.append(
            f"Compressed-size mismatch: expected {expected_compressed_size} bytes, "
            f"got {actual_compressed_size} bytes"
        )

    # 3. Resolve codec adapter.
    try:
        adapter = get_decompressor(codec)
    except ValueError as exc:
        return _fail(
            f"Unsupported codec '{codec}': {exc}",
            actual_compressed_size=actual_compressed_size,
            compressed_size_match=compressed_size_match,
            extra_errors=pre_errors,
        )

    if not adapter.is_available():
        return _fail(
            f"Codec backend '{codec}' is not installed or unavailable",
            actual_compressed_size=actual_compressed_size,
            compressed_size_match=compressed_size_match,
            extra_errors=pre_errors,
        )

    # 4. Validate dictionary requirement when dictionary-backed compression was used.
    #    Dictionary paths are only ever taken from explicit user input, never from manifest.
    dict_used = False
    if needs_dict:
        if codec != "zstd":
            return _fail(
                f"Manifest declares dictionary usage for unsupported codec '{codec}'",
                actual_compressed_size=actual_compressed_size,
                compressed_size_match=compressed_size_match,
                extra_errors=pre_errors,
            )
        if dict_path is None:
            return _fail(
                f"Missing required dictionary for dict_id={manifest.dict_id!r} "
                f"(filename={manifest.dict_filename!r})",
                actual_compressed_size=actual_compressed_size,
                compressed_size_match=compressed_size_match,
                extra_errors=pre_errors,
            )
        try:
            load_dictionary(dict_path, expected_dict_id=manifest.dict_id)
        except FileNotFoundError:
            return _fail(
                f"Missing dictionary file: {Path(dict_path).name}",
                actual_compressed_size=actual_compressed_size,
                compressed_size_match=compressed_size_match,
                extra_errors=pre_errors,
            )
        except CodecUnavailableError as exc:
            return _fail(
                f"Codec backend '{codec}' is unavailable: {exc}",
                actual_compressed_size=actual_compressed_size,
                compressed_size_match=compressed_size_match,
                extra_errors=pre_errors,
            )
        except (DictionaryError, IsADirectoryError, OSError) as exc:
            return _fail(
                f"Invalid or mismatched dictionary: {exc}",
                actual_compressed_size=actual_compressed_size,
                compressed_size_match=compressed_size_match,
                extra_errors=pre_errors,
            )
        dict_used = True

    # 5–10. Stream-decompress into temp file, compute SHA-256, verify, always clean up.
    tmp_path: Path | None = None
    try:
        tmp_path = _create_verification_temp(mf_path.parent)
        with target_path.open("rb") as src_handle, tmp_path.open("wb") as dst_handle:
            stats = adapter.decompress_stream(
                src_handle,
                dst_handle,
                chunk_size=chunk_size,
                dict_path=dict_path if dict_used else None,
                expected_dict_id=manifest.dict_id if dict_used else None,
            )
    except CodecUnavailableError as exc:
        return _fail(
            f"Codec backend '{codec}' is unavailable: {exc}",
            dictionary_used=dict_used,
            actual_compressed_size=actual_compressed_size,
            compressed_size_match=compressed_size_match,
            extra_errors=pre_errors,
        )
    except (DictionaryError, DecompressionError) as exc:
        return _fail(
            f"Corrupted compressed data or decoder error: {exc}",
            dictionary_used=dict_used,
            actual_compressed_size=actual_compressed_size,
            compressed_size_match=compressed_size_match,
            extra_errors=pre_errors,
        )
    except OSError as exc:
        return _fail(
            f"I/O error during verification: {exc}",
            dictionary_used=dict_used,
            actual_compressed_size=actual_compressed_size,
            compressed_size_match=compressed_size_match,
            extra_errors=pre_errors,
        )
    finally:
        safe_unlink(tmp_path)

    restored_size = stats.restored_size
    actual_sha256 = stats.sha256
    size_match = restored_size == expected_size
    checksum_match = actual_sha256 == expected_sha256

    errors = list(pre_errors)
    if not size_match:
        errors.append(
            f"Original-size mismatch: expected {expected_size} bytes, got {restored_size} bytes"
        )
    if not checksum_match:
        errors.append(
            f"Checksum mismatch: expected {expected_sha256}, got {actual_sha256}"
        )

    return VerificationResult(
        success=(compressed_size_match and size_match and checksum_match),
        codec=codec,
        original_size=expected_size,
        restored_size=restored_size,
        expected_sha256=expected_sha256,
        actual_sha256=actual_sha256,
        checksum_match=checksum_match,
        size_match=size_match,
        dictionary_used=stats.dictionary_used,
        errors=errors,
        expected_compressed_size=expected_compressed_size,
        actual_compressed_size=actual_compressed_size,
        compressed_size_match=compressed_size_match,
    )
