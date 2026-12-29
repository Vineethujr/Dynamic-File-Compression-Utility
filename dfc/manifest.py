"""Versioned ``.dfc`` JSON manifest creation and atomic serialization."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any

from dfc.compressors.base import StreamStats
from dfc.output_manager import atomic_write_bytes, fsync_handle
from dfc.strategy import CompressionPlan

MANIFEST_SCHEMA_NAME = "dfc.manifest"
MANIFEST_SCHEMA_VERSION = "1.0.0"

_REQUIRED_MANIFEST_FIELDS: tuple[str, ...] = (
    "schema_name",
    "schema_version",
    "source_filename",
    "output_filename",
    "original_size",
    "compressed_size",
    "codec",
    "level",
    "original_sha256",
)


class ManifestValidationError(ValueError):
    """Raised when a ``.dfc`` manifest cannot be parsed or fails safety validation."""


def safe_manifest_filename(value: Any, field_name: str) -> str:
    """Validate that a manifest filename field is a safe single basename (no traversal)."""
    if not isinstance(value, str) or not value or not value.strip():
        raise ManifestValidationError(f"Manifest field '{field_name}' must be a non-empty string")
    if "\x00" in value:
        raise ManifestValidationError(f"Manifest field '{field_name}' contains a null byte")
    if "/" in value or "\\" in value:
        raise ManifestValidationError(
            f"Manifest field '{field_name}' must be a basename without path separators"
        )
    if PurePosixPath(value).is_absolute() or PureWindowsPath(value).is_absolute():
        raise ManifestValidationError(
            f"Manifest field '{field_name}' must not be an absolute path"
        )
    if PureWindowsPath(value).drive or ":" in value:
        raise ManifestValidationError(
            f"Manifest field '{field_name}' must not contain a drive prefix"
        )
    if value in (".", ".."):
        raise ManifestValidationError(
            f"Manifest field '{field_name}' contains unsafe traversal segment"
        )
    return value


def utc_timestamp_iso() -> str:
    """Return an ISO-8601 UTC timestamp string."""
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


@dataclass(frozen=True, slots=True)
class CompressionManifest:
    """Structured ``.dfc`` sidecar manifest recorded for each completed output."""

    schema_name: str
    schema_version: str
    source_filename: str
    output_filename: str
    original_size: int
    compressed_size: int
    compression_ratio: float
    codec: str
    level: int
    mode: str
    store: bool
    chunk_size: int
    chunk_count: int
    workers: int
    original_sha256: str
    dict_id: str | None
    started_at: str
    finished_at: str
    duration_ms: float
    parallel_used: bool
    framing: str
    dict_filename: str | None = None
    dict_size: int | None = None
    dict_applied: bool = False

    def to_dict(self) -> dict[str, Any]:
        """Convert the manifest to a JSON-serializable dictionary."""
        return asdict(self)

    def to_json(self, *, indent: int = 2) -> str:
        """Render the manifest as deterministic UTF-8 JSON text."""
        return json.dumps(self.to_dict(), indent=indent, sort_keys=False) + "\n"


def build_manifest(
    *,
    source_path: Path,
    output_path: Path,
    plan: CompressionPlan,
    stats: StreamStats,
    started_at: str,
    finished_at: str,
    duration_ms: float,
) -> CompressionManifest:
    """Construct a :class:`CompressionManifest` from execution results."""
    if stats.compressed_size > 0:
        ratio = round(stats.original_size / stats.compressed_size, 4)
    else:
        ratio = 0.0

    return CompressionManifest(
        schema_name=MANIFEST_SCHEMA_NAME,
        schema_version=MANIFEST_SCHEMA_VERSION,
        source_filename=source_path.name,
        output_filename=output_path.name,
        original_size=stats.original_size,
        compressed_size=stats.compressed_size,
        compression_ratio=ratio,
        codec=plan.codec,
        level=plan.level,
        mode=plan.mode,
        store=plan.store,
        chunk_size=plan.chunk_size,
        chunk_count=stats.chunk_count,
        workers=stats.workers_used,
        original_sha256=stats.sha256,
        dict_id=stats.dict_id if stats.dict_applied else plan.dict_id,
        started_at=started_at,
        finished_at=finished_at,
        duration_ms=round(duration_ms, 3),
        parallel_used=stats.parallel_used,
        framing=stats.framing,
        dict_filename=stats.dict_filename if stats.dict_applied else None,
        dict_size=stats.dict_size if stats.dict_applied else None,
        dict_applied=stats.dict_applied,
    )


def write_manifest_to_temp(manifest: CompressionManifest, temp_path: Path) -> None:
    """Write ``manifest`` JSON into an already-allocated temporary file and fsync it."""
    payload = manifest.to_json().encode("utf-8")
    with temp_path.open("wb") as handle:
        handle.write(payload)
        fsync_handle(handle)


def write_manifest_atomic(manifest: CompressionManifest, manifest_path: Path) -> None:
    """Atomically write ``manifest`` JSON to ``manifest_path`` via temp-file replacement."""
    atomic_write_bytes(manifest_path, manifest.to_json().encode("utf-8"))


def _require_non_negative_int(data: dict[str, Any], field_name: str) -> int:
    value = data.get(field_name)
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ManifestValidationError(
            f"Manifest field '{field_name}' must be a non-negative integer"
        )
    return value


def _require_sha256_hex(data: dict[str, Any], field_name: str) -> str:
    value = data.get(field_name)
    if not isinstance(value, str) or len(value) != 64:
        raise ManifestValidationError(
            f"Manifest field '{field_name}' must be a 64-character SHA-256 hex digest"
        )
    lower = value.lower()
    if any(ch not in "0123456789abcdef" for ch in lower):
        raise ManifestValidationError(
            f"Manifest field '{field_name}' must contain only hexadecimal characters"
        )
    return lower


def load_manifest(manifest_path: str | Path) -> CompressionManifest:
    """Load, parse, and validate an existing ``.dfc`` JSON manifest safely.

    Raises:
        FileNotFoundError: If ``manifest_path`` does not exist.
        IsADirectoryError: If ``manifest_path`` points to a directory.
        ManifestValidationError: If JSON is malformed, required fields are missing
            or invalid, schema major version is incompatible, or filenames contain
            unsafe path traversal sequences.
    """
    path = Path(manifest_path)
    if not path.exists():
        raise FileNotFoundError(f"Manifest file does not exist: {path}")
    if path.is_dir():
        raise IsADirectoryError(f"Manifest path is a directory, expected a file: {path}")

    try:
        raw_text = path.read_text(encoding="utf-8")
        data = json.loads(raw_text)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ManifestValidationError(f"Invalid manifest JSON in '{path.name}': {exc}") from exc

    if not isinstance(data, dict):
        raise ManifestValidationError(f"Manifest root in '{path.name}' must be a JSON object")

    missing = [key for key in _REQUIRED_MANIFEST_FIELDS if key not in data]
    if missing:
        raise ManifestValidationError(
            f"Manifest '{path.name}' is missing required field(s): {', '.join(missing)}"
        )

    schema_name = data["schema_name"]
    if schema_name != MANIFEST_SCHEMA_NAME:
        raise ManifestValidationError(
            f"Unsupported manifest schema_name: {schema_name!r}"
        )

    schema_version = data["schema_version"]
    if not isinstance(schema_version, str) or not schema_version.strip():
        raise ManifestValidationError("Manifest field 'schema_version' must be a non-empty string")
    if schema_version.split(".", 1)[0] != MANIFEST_SCHEMA_VERSION.split(".", 1)[0]:
        raise ManifestValidationError(
            f"Incompatible manifest schema_version: {schema_version!r} "
            f"(supported major version {MANIFEST_SCHEMA_VERSION.split('.', 1)[0]})"
        )

    source_filename = safe_manifest_filename(data["source_filename"], "source_filename")
    output_filename = safe_manifest_filename(data["output_filename"], "output_filename")
    original_size = _require_non_negative_int(data, "original_size")
    compressed_size = _require_non_negative_int(data, "compressed_size")
    original_sha256 = _require_sha256_hex(data, "original_sha256")

    codec = data["codec"]
    if not isinstance(codec, str) or not codec.strip():
        raise ManifestValidationError("Manifest field 'codec' must be a non-empty string")
    codec = codec.strip().lower()

    level = data["level"]
    if isinstance(level, bool) or not isinstance(level, int):
        raise ManifestValidationError("Manifest field 'level' must be an integer")

    dict_id_raw = data.get("dict_id")
    if dict_id_raw is not None and not isinstance(dict_id_raw, str):
        raise ManifestValidationError("Manifest field 'dict_id' must be a string or null")
    dict_id = dict_id_raw.strip() if isinstance(dict_id_raw, str) and dict_id_raw.strip() else None

    dict_filename_raw = data.get("dict_filename")
    dict_filename = (
        safe_manifest_filename(dict_filename_raw, "dict_filename")
        if dict_filename_raw is not None
        else None
    )

    dict_size_raw = data.get("dict_size")
    if dict_size_raw is not None and (
        isinstance(dict_size_raw, bool) or not isinstance(dict_size_raw, int) or dict_size_raw < 0
    ):
        raise ManifestValidationError(
            "Manifest field 'dict_size' must be a non-negative integer or null"
        )

    dict_applied_raw = data.get("dict_applied", False)
    if not isinstance(dict_applied_raw, bool):
        raise ManifestValidationError("Manifest field 'dict_applied' must be a boolean")

    store_raw = data.get("store", codec == "store")
    if not isinstance(store_raw, bool):
        raise ManifestValidationError("Manifest field 'store' must be a boolean")

    ratio_raw = data.get("compression_ratio", 0.0)
    if isinstance(ratio_raw, bool) or not isinstance(ratio_raw, (int, float)):
        raise ManifestValidationError("Manifest field 'compression_ratio' must be numeric")

    duration_raw = data.get("duration_ms", 0.0)
    if isinstance(duration_raw, bool) or not isinstance(duration_raw, (int, float)):
        raise ManifestValidationError("Manifest field 'duration_ms' must be numeric")

    parallel_raw = data.get("parallel_used", False)
    if not isinstance(parallel_raw, bool):
        raise ManifestValidationError("Manifest field 'parallel_used' must be a boolean")

    chunk_size_raw = data.get("chunk_size", 0)
    if isinstance(chunk_size_raw, bool) or not isinstance(chunk_size_raw, int) or chunk_size_raw < 0:
        raise ManifestValidationError("Manifest field 'chunk_size' must be a non-negative integer")

    chunk_count_raw = data.get("chunk_count", 0)
    if isinstance(chunk_count_raw, bool) or not isinstance(chunk_count_raw, int) or chunk_count_raw < 0:
        raise ManifestValidationError("Manifest field 'chunk_count' must be a non-negative integer")

    workers_raw = data.get("workers", 1)
    if isinstance(workers_raw, bool) or not isinstance(workers_raw, int) or workers_raw < 1:
        raise ManifestValidationError("Manifest field 'workers' must be a positive integer")

    return CompressionManifest(
        schema_name=schema_name,
        schema_version=schema_version,
        source_filename=source_filename,
        output_filename=output_filename,
        original_size=original_size,
        compressed_size=compressed_size,
        compression_ratio=float(ratio_raw),
        codec=codec,
        level=level,
        mode=str(data.get("mode", "unknown")),
        store=store_raw,
        chunk_size=chunk_size_raw,
        chunk_count=chunk_count_raw,
        workers=workers_raw,
        original_sha256=original_sha256,
        dict_id=dict_id,
        started_at=str(data.get("started_at", "")),
        finished_at=str(data.get("finished_at", "")),
        duration_ms=float(duration_raw),
        parallel_used=parallel_raw,
        framing=str(data.get("framing", "")),
        dict_filename=dict_filename,
        dict_size=dict_size_raw,
        dict_applied=dict_applied_raw,
    )
