"""Chunk-size and worker-thread execution planning (no actual compression or framing)."""

from __future__ import annotations

import os
from dataclasses import dataclass

from dfc.strategies.codec_selector import CODEC_SPECS
from dfc.strategies.mode_selector import ModeProfile


@dataclass(frozen=True, slots=True)
class ExecutionPlan:
    """Proposed chunk-size and concurrency settings for downstream execution.

    Note:
        This is a planning recommendation only. Parallel chunk execution requires
        explicit framing in the Compressor layer because arbitrary compressed
        chunks cannot be safely concatenated for all codecs.
    """

    chunk_size: int
    threads: int
    note: str


def _validate_positive_int(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return value


def plan_execution(
    codec: str,
    file_size: int,
    mode_profile: ModeProfile,
    *,
    default_chunk_size: int,
    fast_chunk_size: int,
    max_chunk_size: int,
    archive_chunk_size: int,
    ndjson_chunk_size: int,
    small_file_threshold: int,
    parallel_min_file_size: int,
    max_default_threads: int,
    explicit_chunk_size: int | None = None,
    explicit_threads: int | None = None,
    cpu_count: int | None = None,
) -> ExecutionPlan:
    """Compute recommended chunk size and thread count without running compression."""
    notes: list[str] = []

    if explicit_chunk_size is not None:
        chunk_size = _validate_positive_int("chunk_size", explicit_chunk_size)
        notes.append(f"user chunk_size={chunk_size}")
    else:
        if mode_profile.mode == "fast":
            base_chunk = fast_chunk_size
        elif mode_profile.mode == "max":
            base_chunk = max_chunk_size
        elif mode_profile.mode == "archive":
            base_chunk = archive_chunk_size
        elif mode_profile.mode == "ndjson":
            base_chunk = ndjson_chunk_size
        else:
            base_chunk = default_chunk_size

        if file_size <= small_file_threshold:
            chunk_size = min(base_chunk, small_file_threshold)
        else:
            chunk_size = base_chunk
        notes.append(f"planned chunk_size={chunk_size}")

    spec = CODEC_SPECS[codec]
    detected_cpus = max(1, (cpu_count if cpu_count is not None else (os.cpu_count() or 1)))

    if explicit_threads is not None:
        threads = _validate_positive_int("threads", explicit_threads)
        notes.append(f"user threads={threads}")
        if codec == "store" and threads > 1:
            notes.append("store is passthrough; Compressor may run sequentially")
    else:
        if codec == "store" or file_size < parallel_min_file_size:
            threads = 1
            notes.append("single-threaded execution recommended")
        else:
            cap = min(max_default_threads, detected_cpus)
            if spec.high_memory:
                cap = min(cap, 2)
                notes.append("threads capped at 2 for high-memory codec")
            threads = max(1, cap)
            notes.append(f"proposed threads={threads} (requires framed chunking)")

    if mode_profile.archive_oriented:
        notes.append("configured for TAR-based archive stream")

    return ExecutionPlan(chunk_size=chunk_size, threads=threads, note="; ".join(notes))
