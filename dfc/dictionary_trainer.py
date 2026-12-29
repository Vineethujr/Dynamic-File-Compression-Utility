"""Optional Zstandard dictionary training and validated dictionary loading."""

from __future__ import annotations

import glob
import os
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from dfc.compressors.base import CodecUnavailableError, CompressionError
from dfc.output_manager import atomic_write_bytes

MIN_DICT_SIZE = 256
MIN_SAMPLE_SIZE = 64
MIN_TRAINING_SAMPLES = 5
MIN_TRAINING_BYTES = 512

_GLOB_CHARS = frozenset("*?[")


class DictionaryError(CompressionError):
    """Raised when loading, validating, or matching a Zstandard dictionary fails."""


class DictionaryTrainingError(DictionaryError):
    """Raised when Zstandard dictionary training fails due to invalid or insufficient data."""


@dataclass(frozen=True, slots=True)
class DictionaryMetadata:
    """Metadata describing a trained Zstandard dictionary artifact."""

    path: str | None
    dict_size: int
    dict_id: int
    source_file_count: int
    sample_count: int
    sample_size: int
    requested_dict_size: int
    max_samples: int


@dataclass(frozen=True, slots=True)
class TrainedDictionary:
    """Trained dictionary bytes, actual Zstandard dictionary ID, and metadata."""

    dict_bytes: bytes
    dict_id: int
    metadata: DictionaryMetadata

    def to_dict(self) -> dict[str, Any]:
        """Serialize dictionary metadata (without raw dictionary bytes)."""
        return asdict(self.metadata)


@dataclass(frozen=True, slots=True)
class LoadedDictionary:
    """Validated dictionary loaded from a ``.dict`` artifact file."""

    path: Path
    dict_bytes: bytes
    dict_id: int
    dict_size: int


def _import_zstandard():
    try:
        import zstandard
    except ImportError as exc:
        raise CodecUnavailableError(
            "Optional dependency 'zstandard' is required for dictionary training and "
            "dictionary-backed compression. Install with: pip install zstandard"
        ) from exc
    return zstandard


def _validate_positive_int(name: str, value: int, *, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(
            f"{name} must be an integer >= {minimum}, got {value!r}"
        )
    return value


def _contains_glob(raw: str) -> bool:
    return any(ch in _GLOB_CHARS for ch in raw)


def _resolve_input_paths(
    paths: str | os.PathLike[str] | Iterable[str | os.PathLike[str]],
) -> list[Path]:
    """Expand explicit file paths or glob patterns into a sorted, deduplicated list."""
    raw_items: list[str | os.PathLike[str]]
    if isinstance(paths, (str, os.PathLike)):
        raw_items = [paths]
    else:
        raw_items = list(paths)

    if not raw_items:
        raise DictionaryTrainingError("No input paths provided for dictionary training")

    resolved_map: dict[Path, Path] = {}
    for item in raw_items:
        raw = os.fspath(item)
        if not raw or not raw.strip():
            raise ValueError("Input path must not be empty")

        if _contains_glob(raw):
            matches = sorted(glob.glob(raw, recursive=True))
            if not matches:
                raise DictionaryTrainingError(
                    f"Path pattern matched no files: {raw!r}"
                )
            for match in matches:
                candidate = Path(match)
                if candidate.is_file():
                    resolved_map[candidate.resolve(strict=True)] = candidate
        else:
            candidate = Path(raw)
            if not candidate.exists():
                raise FileNotFoundError(f"Training file does not exist: {candidate}")
            if candidate.is_dir():
                raise IsADirectoryError(
                    f"Training path is a directory, expected a file or glob pattern: {candidate}"
                )
            resolved_map[candidate.resolve(strict=True)] = candidate

    ordered = [resolved_map[key] for key in sorted(resolved_map.keys(), key=lambda p: str(p))]
    if not ordered:
        raise DictionaryTrainingError("No regular files found for dictionary training")
    return ordered


def _compute_sample_offsets(file_size: int, sample_size: int, quota: int) -> list[int]:
    """Compute deterministic, evenly spaced sample offsets inside a single file."""
    if quota <= 0 or file_size <= 0:
        return []
    if file_size <= sample_size:
        return [0]

    max_start = file_size - sample_size
    max_non_overlapping = max(1, file_size // sample_size)
    count = min(quota, max_non_overlapping)
    if count == 1:
        return [0]

    return [int(round(i * max_start / (count - 1))) for i in range(count)]


def _collect_bounded_samples(
    files: list[Path],
    *,
    sample_size: int,
    max_samples: int,
) -> tuple[list[bytes], int]:
    """Sample bounded-size chunks deterministically across non-empty files.

    Never reads an entire large file into memory.
    """
    non_empty: list[tuple[Path, int]] = []
    for path in files:
        size = path.stat().st_size
        if size > 0:
            non_empty.append((path, size))

    if not non_empty:
        raise DictionaryTrainingError(
            "All candidate training files are empty; provide non-empty corpus files"
        )

    # Calculate per-file capacities and distribute max_samples evenly.
    capacities = [max(1, size // sample_size) for _, size in non_empty]
    quotas = [0] * len(non_empty)
    remaining = max_samples

    while remaining > 0:
        progressed = False
        for idx, cap in enumerate(capacities):
            if remaining <= 0:
                break
            if quotas[idx] < cap:
                quotas[idx] += 1
                remaining -= 1
                progressed = True
        if not progressed:
            break

    samples: list[bytes] = []
    files_sampled = 0

    for (path, size), quota in zip(non_empty, quotas):
        if quota <= 0:
            continue
        offsets = _compute_sample_offsets(size, sample_size, quota)
        file_contributed = False
        with path.open("rb") as handle:
            for offset in offsets:
                handle.seek(offset, os.SEEK_SET)
                chunk = handle.read(sample_size)
                if not chunk or not chunk.strip():
                    continue
                samples.append(chunk)
                file_contributed = True
        if file_contributed:
            files_sampled += 1

    return samples, files_sampled


def train_dictionary(
    paths: str | os.PathLike[str] | Iterable[str | os.PathLike[str]],
    dict_size: int = 112 * 1024,
    sample_size: int = 4096,
    max_samples: int = 1000,
    output_path: str | os.PathLike[str] | None = None,
    *,
    overwrite: bool = False,
) -> TrainedDictionary:
    """Train a Zstandard compression dictionary using bounded, deterministic sampling.

    Args:
        paths: Explicit file path(s) or glob pattern(s) identifying text corpus files.
        dict_size: Target dictionary size in bytes (default ``112 KiB``).
        sample_size: Maximum bytes read per individual sample (default ``4096``).
        max_samples: Maximum total samples collected across the corpus (default ``1000``).
        output_path: Optional ``.dict`` file destination written atomically.
        overwrite: If ``False`` (default), refuse to overwrite an existing ``output_path``.

    Returns:
        :class:`TrainedDictionary` containing dictionary bytes, actual Zstandard
        dictionary ID, and training metadata.

    Raises:
        CodecUnavailableError: If ``zstandard`` is not installed.
        ValueError: If numeric configuration parameters are invalid.
        FileNotFoundError: If an explicit input file does not exist.
        FileExistsError: If ``output_path`` exists and ``overwrite=False``.
        DictionaryTrainingError: If sampling or dictionary training yields insufficient
            or invalid data.
    """
    _validate_positive_int("dict_size", dict_size, minimum=MIN_DICT_SIZE)
    _validate_positive_int("sample_size", sample_size, minimum=MIN_SAMPLE_SIZE)
    _validate_positive_int("max_samples", max_samples, minimum=1)

    zstandard = _import_zstandard()
    files = _resolve_input_paths(paths)

    out_path: Path | None = None
    if output_path is not None:
        out_path = Path(output_path)
        out_resolved = out_path.resolve(strict=False)
        for src in files:
            if src.resolve(strict=True) == out_resolved:
                raise ValueError(f"Refusing to overwrite training source file: {out_path}")
        if out_path.exists() and out_path.is_dir():
            raise IsADirectoryError(f"Dictionary output path is a directory: {out_path}")
        if out_path.exists() and not overwrite:
            raise FileExistsError(
                f"Dictionary output already exists: {out_path} (pass overwrite=True to replace)"
            )

    samples, files_sampled = _collect_bounded_samples(
        files,
        sample_size=sample_size,
        max_samples=max_samples,
    )
    total_sampled_bytes = sum(len(s) for s in samples)

    if len(samples) < MIN_TRAINING_SAMPLES or total_sampled_bytes < MIN_TRAINING_BYTES:
        raise DictionaryTrainingError(
            f"Insufficient training data: collected {len(samples)} sample(s) "
            f"({total_sampled_bytes} bytes) from {files_sampled} file(s); need at least "
            f"{MIN_TRAINING_SAMPLES} samples and {MIN_TRAINING_BYTES} bytes. "
            "Provide more corpus data or smaller sample_size."
        )

    try:
        trained = zstandard.train_dictionary(dict_size, samples)
    except Exception as exc:
        raise DictionaryTrainingError(
            f"Zstandard dictionary training failed (samples={len(samples)}, "
            f"total_bytes={total_sampled_bytes}, dict_size={dict_size}): {exc}. "
            "Provide more diverse training data or reduce dict_size."
        ) from exc

    dict_bytes = trained.as_bytes()
    actual_dict_id = int(trained.dict_id())
    if not dict_bytes or actual_dict_id <= 0:
        raise DictionaryTrainingError(
            "Zstandard returned an empty or invalid dictionary (dict_id <= 0); "
            "provide more representative training data."
        )

    if out_path is not None:
        atomic_write_bytes(out_path, dict_bytes)

    metadata = DictionaryMetadata(
        path=str(out_path) if out_path is not None else None,
        dict_size=len(dict_bytes),
        dict_id=actual_dict_id,
        source_file_count=files_sampled,
        sample_count=len(samples),
        sample_size=sample_size,
        requested_dict_size=dict_size,
        max_samples=max_samples,
    )
    return TrainedDictionary(
        dict_bytes=dict_bytes,
        dict_id=actual_dict_id,
        metadata=metadata,
    )


def load_dictionary(
    dict_path: str | os.PathLike[str],
    *,
    expected_dict_id: str | int | None = None,
) -> LoadedDictionary:
    """Load and validate a trained Zstandard ``.dict`` file.

    Args:
        dict_path: Path to the ``.dict`` artifact.
        expected_dict_id: Optional expected Zstandard dictionary ID (int or numeric str).

    Raises:
        CodecUnavailableError: If ``zstandard`` is not installed.
        FileNotFoundError: If ``dict_path`` does not exist.
        DictionaryError: If the file is empty, corrupted, not a trained Zstandard
            dictionary, or its actual ID does not match ``expected_dict_id``.
    """
    zstandard = _import_zstandard()
    path = Path(dict_path)
    if not path.exists():
        raise FileNotFoundError(f"Dictionary file does not exist: {path}")
    if path.is_dir():
        raise IsADirectoryError(f"Dictionary path is a directory, expected a file: {path}")

    raw_bytes = path.read_bytes()
    if not raw_bytes:
        raise DictionaryError(f"Dictionary file is empty: {path}")

    try:
        zdict = zstandard.ZstdCompressionDict(raw_bytes)
        actual_id = int(zdict.dict_id())
    except Exception as exc:
        raise DictionaryError(f"Invalid Zstandard dictionary '{path}': {exc}") from exc

    if actual_id <= 0:
        raise DictionaryError(
            f"File '{path}' is not a valid trained Zstandard dictionary (dict_id={actual_id})"
        )

    if expected_dict_id is not None:
        expected_str = str(expected_dict_id).strip()
        if expected_str != str(actual_id):
            raise DictionaryError(
                f"Dictionary ID mismatch for '{path}': expected '{expected_str}', "
                f"but dictionary contains actual Zstandard ID '{actual_id}'"
            )

    return LoadedDictionary(
        path=path,
        dict_bytes=raw_bytes,
        dict_id=actual_id,
        dict_size=len(raw_bytes),
    )
