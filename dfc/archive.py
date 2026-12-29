"""Streaming folder-to-archive compression (Folder -> TAR stream -> Zstandard -> .tar.zst)."""

from __future__ import annotations

import hashlib
import json
import os
import tarfile
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, BinaryIO

from dfc.compressors.base import CodecUnavailableError, CompressionError
from dfc.decompressors.zstd_decompressor import ZstdDecompressor
from dfc.manifest import ManifestValidationError, safe_manifest_filename
from dfc.output_manager import (
    _paths_refer_to_same_file,
    atomic_output_pair,
    create_temp_path,
    fsync_handle,
    safe_unlink,
)
from dfc.strategies.level_selector import validate_level

ARCHIVE_SCHEMA_NAME = "dfc.archive"
ARCHIVE_SCHEMA_VERSION = "1.0.0"
ARCHIVE_TYPE = "tar.zst"
DEFAULT_ARCHIVE_LEVEL = 8


class ArchiveError(CompressionError):
    """Raised when streaming archive creation or validation fails."""


def _utc_timestamp_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _import_zstandard():
    try:
        import zstandard
    except ImportError as exc:
        raise CodecUnavailableError(
            "Optional codec 'zstd' is required for archive compression. "
            "Install with: pip install zstandard"
        ) from exc
    return zstandard


class _HashingWriter:
    """Streaming write wrapper computing incremental SHA-256 and exact byte count."""

    def __init__(self, target: BinaryIO) -> None:
        self._target = target
        self._hasher = hashlib.sha256()
        self.bytes_written = 0

    def write(self, data: bytes | bytearray | memoryview) -> int:
        view = memoryview(data)
        self._hasher.update(view)
        written = self._target.write(data)
        count = len(view) if written is None else written
        self.bytes_written += count
        return count

    def flush(self) -> None:
        self._target.flush()

    def hexdigest(self) -> str:
        return self._hasher.hexdigest()


class _HashingNullSink:
    """Constant-memory write sink that computes incremental SHA-256 without disk I/O."""

    def __init__(self) -> None:
        self._hasher = hashlib.sha256()
        self.bytes_written = 0

    def write(self, data: bytes | bytearray | memoryview) -> int:
        view = memoryview(data)
        self._hasher.update(view)
        self.bytes_written += len(view)
        return len(view)

    def flush(self) -> None:
        pass

    def hexdigest(self) -> str:
        return self._hasher.hexdigest()


class _HashingFileReader:
    """Read wrapper that hashes compressed bytes incrementally during archive verification."""

    def __init__(self, source: BinaryIO) -> None:
        self._source = source
        self._hasher = hashlib.sha256()
        self.bytes_read = 0

    def read(self, size: int = -1) -> bytes:
        chunk = self._source.read(size)
        if chunk:
            self._hasher.update(chunk)
            self.bytes_read += len(chunk)
        return chunk

    def hexdigest(self) -> str:
        return self._hasher.hexdigest()


@dataclass(frozen=True, slots=True)
class ArchiveMetadata:
    """Dedicated archive metadata record (distinct from single-file manifests)."""

    schema_name: str
    schema_version: str
    archive_type: str
    source_dir_name: str
    archive_filename: str
    codec: str
    level: int
    file_count: int
    directory_count: int
    uncompressed_file_bytes: int
    compressed_size: int
    archive_sha256: str
    tar_sha256: str
    created_at: str
    duration_ms: float
    symlinks_skipped: int = 0

    def to_dict(self) -> dict[str, Any]:
        """Serialize archive metadata to a JSON-compatible dictionary."""
        return asdict(self)

    def to_json(self, *, indent: int = 2) -> str:
        """Render archive metadata as deterministic UTF-8 JSON text."""
        return json.dumps(self.to_dict(), indent=indent, sort_keys=False) + "\n"


@dataclass(frozen=True, slots=True)
class ArchiveResult:
    """Result returned after streaming a folder into a ``.tar.zst`` archive."""

    source_dir: Path
    archive_path: Path
    manifest_path: Path
    metadata: ArchiveMetadata


@dataclass(frozen=True, slots=True)
class ArchiveVerificationResult:
    """Structured result returned by :func:`verify_archive` (read-only, no extraction)."""

    success: bool
    archive_filename: str | None
    expected_compressed_size: int | None
    actual_compressed_size: int | None
    compressed_size_match: bool
    archive_checksum_match: bool
    tar_checksum_match: bool
    errors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _should_skip_file(
    candidate: Path,
    excluded_resolved: frozenset[Path],
) -> bool:
    """Exclude destination/manifest/temp files and generated DFC metadata files."""
    try:
        resolved = candidate.resolve(strict=False)
    except OSError:
        return True

    if resolved in excluded_resolved:
        return True

    name_lower = candidate.name.lower()
    if name_lower.endswith(".dfc") or name_lower.endswith(".tmp"):
        return True
    return False


def _make_dir_tarinfo(path: Path, arcname: str) -> tarfile.TarInfo:
    """Construct a directory TarInfo entry without following symlinks."""
    st = os.lstat(path)
    info = tarfile.TarInfo(name=arcname)
    info.type = tarfile.DIRTYPE
    info.mode = st.st_mode & 0o7777
    info.mtime = int(st.st_mtime)
    info.size = 0
    return info


def _make_file_tarinfo(path: Path, arcname: str) -> tarfile.TarInfo:
    """Construct a regular-file TarInfo entry without following symlinks."""
    st = os.lstat(path)
    info = tarfile.TarInfo(name=arcname)
    info.type = tarfile.REGTYPE
    info.mode = st.st_mode & 0o7777
    info.mtime = int(st.st_mtime)
    info.size = st.st_size
    return info


def _resolve_archive_paths(
    folder: str | os.PathLike[str],
    dst: str | os.PathLike[str] | None,
    manifest_path: str | os.PathLike[str] | None,
    *,
    overwrite: bool,
) -> tuple[Path, Path, Path]:
    source_dir = Path(folder)
    if not source_dir.exists():
        raise FileNotFoundError(f"Source directory does not exist: {source_dir}")
    if not source_dir.is_dir():
        raise NotADirectoryError(f"Source path is not a directory: {source_dir}")

    if dst is not None:
        archive_path = Path(dst)
    else:
        archive_path = source_dir.parent / f"{source_dir.name}.tar.zst"

    mf_path = Path(manifest_path) if manifest_path is not None else Path(f"{archive_path}.dfc")

    if _paths_refer_to_same_file(source_dir, archive_path):
        raise ValueError(f"Archive destination must not equal source directory: {archive_path}")
    if _paths_refer_to_same_file(source_dir, mf_path):
        raise ValueError(f"Manifest path must not equal source directory: {mf_path}")
    if _paths_refer_to_same_file(archive_path, mf_path):
        raise ValueError(f"Manifest path must differ from archive destination: {mf_path}")

    if archive_path.exists() and archive_path.is_dir():
        raise IsADirectoryError(f"Archive destination is a directory: {archive_path}")
    if mf_path.exists() and mf_path.is_dir():
        raise IsADirectoryError(f"Manifest path is a directory: {mf_path}")

    if not overwrite:
        if archive_path.exists():
            raise FileExistsError(
                f"Archive already exists: {archive_path} (pass overwrite=True to replace)"
            )
        if mf_path.exists():
            raise FileExistsError(
                f"Archive manifest already exists: {mf_path} (pass overwrite=True to replace)"
            )

    return source_dir, archive_path, mf_path


def compress_folder(
    folder: str | os.PathLike[str],
    dst: str | os.PathLike[str] | None = None,
    level: int = DEFAULT_ARCHIVE_LEVEL,
    overwrite: bool = False,
    *,
    manifest_path: str | os.PathLike[str] | None = None,
) -> ArchiveResult:
    """Stream ``folder`` directly through a TAR stream into Zstandard (``.tar.zst``).

    Symlink policy:
        Directory traversal runs with ``followlinks=False``. Both file and directory
        symlinks are skipped (and counted in ``metadata.symlinks_skipped``) so links
        pointing outside ``folder`` are never followed or embedded.

    Exclusion policy:
        Generated ``.dfc`` manifests, ``.tmp`` temporary files, and the archive /
        manifest destination paths themselves are excluded to prevent self-inclusion.

    No intermediate uncompressed TAR file is created and file contents are streamed
    via ``tarfile.open(mode="w|", fileobj=...)`` in bounded memory.
    """
    validate_level("zstd", level)
    zstandard = _import_zstandard()

    source_dir, archive_path, mf_path = _resolve_archive_paths(
        folder,
        dst,
        manifest_path,
        overwrite=overwrite,
    )

    root_name = source_dir.name or "archive"
    output_existed = archive_path.exists()
    created_at = _utc_timestamp_iso()
    perf_start = time.perf_counter()

    file_count = 0
    directory_count = 0
    uncompressed_file_bytes = 0
    symlinks_skipped = 0

    with atomic_output_pair(archive_path, mf_path) as (payload_tmp, manifest_tmp):
        excluded = frozenset(
            {
                archive_path.resolve(strict=False),
                mf_path.resolve(strict=False),
                payload_tmp.resolve(strict=False),
                manifest_tmp.resolve(strict=False),
            }
        )

        try:
            with payload_tmp.open("wb") as raw_out:
                archive_sink = _HashingWriter(raw_out)
                cctx = zstandard.ZstdCompressor(level=level)
                with cctx.stream_writer(archive_sink, closefd=False) as zstd_out:
                    tar_sink = _HashingWriter(zstd_out)
                    with tarfile.open(
                        mode="w|",
                        fileobj=tar_sink,
                        format=tarfile.PAX_FORMAT,
                    ) as tar:
                        # Always emit the root directory entry so empty folders stay valid.
                        tar.addfile(_make_dir_tarinfo(source_dir, root_name))

                        for current_root, dirnames, filenames in os.walk(
                            source_dir,
                            topdown=True,
                            followlinks=False,
                        ):
                            current_path = Path(current_root)
                            # Deterministic traversal order & skip symlinked directories.
                            kept_dirs: list[str] = []
                            for dirname in sorted(dirnames):
                                sub_path = current_path / dirname
                                if sub_path.is_symlink():
                                    symlinks_skipped += 1
                                    continue
                                kept_dirs.append(dirname)
                                rel = sub_path.relative_to(source_dir).as_posix()
                                tar.addfile(_make_dir_tarinfo(sub_path, f"{root_name}/{rel}"))
                                directory_count += 1
                            dirnames[:] = kept_dirs

                            for filename in sorted(filenames):
                                file_path = current_path / filename
                                if file_path.is_symlink():
                                    symlinks_skipped += 1
                                    continue
                                if _should_skip_file(file_path, excluded):
                                    continue
                                if not file_path.is_file():
                                    continue
                                rel = file_path.relative_to(source_dir).as_posix()
                                info = _make_file_tarinfo(file_path, f"{root_name}/{rel}")
                                with file_path.open("rb") as src_file:
                                    tar.addfile(info, src_file)
                                file_count += 1
                                uncompressed_file_bytes += info.size

                fsync_handle(raw_out)
        except ArchiveError:
            raise
        except Exception as exc:
            raise ArchiveError(f"Failed to create archive '{archive_path.name}': {exc}") from exc

        duration_ms = (time.perf_counter() - perf_start) * 1000.0
        metadata = ArchiveMetadata(
            schema_name=ARCHIVE_SCHEMA_NAME,
            schema_version=ARCHIVE_SCHEMA_VERSION,
            archive_type=ARCHIVE_TYPE,
            source_dir_name=root_name,
            archive_filename=archive_path.name,
            codec="zstd",
            level=level,
            file_count=file_count,
            directory_count=directory_count,
            uncompressed_file_bytes=uncompressed_file_bytes,
            compressed_size=archive_sink.bytes_written,
            archive_sha256=archive_sink.hexdigest(),
            tar_sha256=tar_sink.hexdigest(),
            created_at=created_at,
            duration_ms=round(duration_ms, 3),
            symlinks_skipped=symlinks_skipped,
        )

        with manifest_tmp.open("wb") as mf_handle:
            mf_handle.write(metadata.to_json().encode("utf-8"))
            fsync_handle(mf_handle)

        # Preserve prior archive on overwrite if manifest replacement fails.
        backup_path: Path | None = None
        if output_existed:
            backup_path = create_temp_path(archive_path)
            try:
                os.replace(archive_path, backup_path)
            except BaseException:
                safe_unlink(backup_path)
                raise

        try:
            os.replace(payload_tmp, archive_path)
        except BaseException:
            if backup_path is not None:
                os.replace(backup_path, archive_path)
            raise

        try:
            os.replace(manifest_tmp, mf_path)
        except BaseException:
            if backup_path is not None:
                os.replace(backup_path, archive_path)
            else:
                safe_unlink(archive_path)
            raise
        else:
            safe_unlink(backup_path)

    return ArchiveResult(
        source_dir=source_dir,
        archive_path=archive_path,
        manifest_path=mf_path,
        metadata=metadata,
    )


def _load_archive_metadata(manifest_path: Path) -> ArchiveMetadata:
    if not manifest_path.exists():
        raise FileNotFoundError(f"Archive manifest does not exist: {manifest_path}")
    if manifest_path.is_dir():
        raise IsADirectoryError(f"Archive manifest path is a directory: {manifest_path}")

    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ManifestValidationError(f"Invalid archive manifest JSON: {exc}") from exc

    if not isinstance(data, dict):
        raise ManifestValidationError("Archive manifest root must be a JSON object")
    if data.get("schema_name") != ARCHIVE_SCHEMA_NAME:
        raise ManifestValidationError(
            f"Unsupported archive schema_name: {data.get('schema_name')!r}"
        )
    if str(data.get("schema_version", "")).split(".", 1)[0] != ARCHIVE_SCHEMA_VERSION.split(".", 1)[0]:
        raise ManifestValidationError(
            f"Incompatible archive schema_version: {data.get('schema_version')!r}"
        )

    required = (
        "archive_type",
        "source_dir_name",
        "archive_filename",
        "codec",
        "level",
        "file_count",
        "directory_count",
        "uncompressed_file_bytes",
        "compressed_size",
        "archive_sha256",
        "tar_sha256",
        "created_at",
    )
    missing = [key for key in required if key not in data]
    if missing:
        raise ManifestValidationError(
            f"Archive manifest missing required field(s): {', '.join(missing)}"
        )

    archive_filename = safe_manifest_filename(data["archive_filename"], "archive_filename")
    source_dir_name = safe_manifest_filename(data["source_dir_name"], "source_dir_name")

    return ArchiveMetadata(
        schema_name=data["schema_name"],
        schema_version=str(data["schema_version"]),
        archive_type=str(data["archive_type"]),
        source_dir_name=source_dir_name,
        archive_filename=archive_filename,
        codec=str(data["codec"]),
        level=int(data["level"]),
        file_count=int(data["file_count"]),
        directory_count=int(data["directory_count"]),
        uncompressed_file_bytes=int(data["uncompressed_file_bytes"]),
        compressed_size=int(data["compressed_size"]),
        archive_sha256=str(data["archive_sha256"]).lower(),
        tar_sha256=str(data["tar_sha256"]).lower(),
        created_at=str(data["created_at"]),
        duration_ms=float(data.get("duration_ms", 0.0)),
        symlinks_skipped=int(data.get("symlinks_skipped", 0)),
    )


def verify_archive(
    manifest_path: str | os.PathLike[str],
    archive_path: str | os.PathLike[str] | None = None,
) -> ArchiveVerificationResult:
    """Verify a ``.tar.zst`` archive against its ``dfc.archive`` manifest without extracting.

    Streams the compressed archive through the existing :class:`ZstdDecompressor`
    in constant memory to verify compressed size, ``archive_sha256``, and ``tar_sha256``.
    """
    mf_path = Path(manifest_path)
    try:
        meta = _load_archive_metadata(mf_path)
    except FileNotFoundError:
        return ArchiveVerificationResult(
            success=False,
            archive_filename=None,
            expected_compressed_size=None,
            actual_compressed_size=None,
            compressed_size_match=False,
            archive_checksum_match=False,
            tar_checksum_match=False,
            errors=[f"Missing archive manifest: {mf_path.name}"],
        )
    except (IsADirectoryError, ManifestValidationError, ValueError, OSError) as exc:
        return ArchiveVerificationResult(
            success=False,
            archive_filename=None,
            expected_compressed_size=None,
            actual_compressed_size=None,
            compressed_size_match=False,
            archive_checksum_match=False,
            tar_checksum_match=False,
            errors=[f"Invalid archive manifest: {exc}"],
        )

    if archive_path is not None:
        target = Path(archive_path)
    else:
        target = mf_path.parent / meta.archive_filename
        if target.resolve(strict=False).parent != mf_path.parent.resolve(strict=False):
            return ArchiveVerificationResult(
                success=False,
                archive_filename=meta.archive_filename,
                expected_compressed_size=meta.compressed_size,
                actual_compressed_size=None,
                compressed_size_match=False,
                archive_checksum_match=False,
                tar_checksum_match=False,
                errors=["Archive filename resolves outside manifest directory"],
            )

    if not target.exists() or target.is_dir():
        return ArchiveVerificationResult(
            success=False,
            archive_filename=meta.archive_filename,
            expected_compressed_size=meta.compressed_size,
            actual_compressed_size=None,
            compressed_size_match=False,
            archive_checksum_match=False,
            tar_checksum_match=False,
            errors=[f"Missing archive file: {target.name}"],
        )

    actual_size = target.stat().st_size
    size_match = actual_size == meta.compressed_size
    errors: list[str] = []
    if not size_match:
        errors.append(
            f"Compressed-size mismatch: expected {meta.compressed_size} bytes, got {actual_size} bytes"
        )

    tar_sink = _HashingNullSink()
    try:
        with target.open("rb") as raw_in:
            reader = _HashingFileReader(raw_in)
            ZstdDecompressor().decompress_stream(reader, tar_sink)  # type: ignore[arg-type]
    except Exception as exc:
        errors.append(f"Archive decompression failed: {exc}")
        return ArchiveVerificationResult(
            success=False,
            archive_filename=meta.archive_filename,
            expected_compressed_size=meta.compressed_size,
            actual_compressed_size=actual_size,
            compressed_size_match=size_match,
            archive_checksum_match=False,
            tar_checksum_match=False,
            errors=errors,
        )

    archive_match = reader.hexdigest() == meta.archive_sha256
    tar_match = tar_sink.hexdigest() == meta.tar_sha256
    if not archive_match:
        errors.append("Archive SHA-256 mismatch")
    if not tar_match:
        errors.append("Uncompressed TAR stream SHA-256 mismatch")

    return ArchiveVerificationResult(
        success=(size_match and archive_match and tar_match),
        archive_filename=meta.archive_filename,
        expected_compressed_size=meta.compressed_size,
        actual_compressed_size=actual_size,
        compressed_size_match=size_match,
        archive_checksum_match=archive_match,
        tar_checksum_match=tar_match,
        errors=errors,
    )
