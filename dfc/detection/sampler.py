"""Bounded-memory file sampler reading non-overlapping head, middle, and tail windows."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

DEFAULT_HEAD_SIZE = 32 * 1024
DEFAULT_MIDDLE_SIZE = 32 * 1024
DEFAULT_TAIL_SIZE = 32 * 1024
DEFAULT_MAX_TOTAL_BYTES = 96 * 1024


@dataclass(frozen=True, slots=True)
class SamplingConfig:
    """Configuration controlling bounded sampling windows.

    Attributes:
        head_size: Maximum bytes to read from the beginning of the file.
        middle_size: Maximum bytes to read from the middle of the file.
        tail_size: Maximum bytes to read from the end of the file.
        max_total_bytes: Hard upper bound on total bytes loaded into memory.
    """

    head_size: int = DEFAULT_HEAD_SIZE
    middle_size: int = DEFAULT_MIDDLE_SIZE
    tail_size: int = DEFAULT_TAIL_SIZE
    max_total_bytes: int = DEFAULT_MAX_TOTAL_BYTES

    def __post_init__(self) -> None:
        for name in ("head_size", "middle_size", "tail_size", "max_total_bytes"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer, got {value!r}")


@dataclass(frozen=True, slots=True)
class FileSample:
    """Bounded sample collected from a file without reading it entirely into memory.

    Attributes:
        file_size: File size in bytes observed at inspection start.
        head: Bytes sampled from the beginning of the file.
        middle: Bytes sampled from the interior of the file.
        tail: Bytes sampled from the end of the file.
        bytes_sampled: Total number of bytes read across all windows.
        windows_read: Names of non-empty windows actually read.
        truncated: Whether only a subset of the file was sampled.
        modified_during_read: Whether the file changed or was replaced during sampling.
        warnings: Diagnostic messages recorded during sampling.
    """

    file_size: int
    head: bytes
    middle: bytes
    tail: bytes
    bytes_sampled: int
    windows_read: tuple[str, ...]
    truncated: bool
    modified_during_read: bool
    warnings: tuple[str, ...] = ()

    @property
    def combined(self) -> bytes:
        """Concatenate sampled windows in file order (bounded by ``max_total_bytes``)."""
        return self.head + self.middle + self.tail

    @property
    def is_empty(self) -> bool:
        """Return ``True`` when the file had zero bytes at inspection time."""
        return self.file_size == 0


def _read_exact_window(handle, offset: int, size: int) -> bytes:
    """Seek to ``offset`` and read up to ``size`` bytes without loading extra data."""
    if size <= 0:
        return b""
    handle.seek(offset, os.SEEK_SET)
    chunks: list[bytes] = []
    remaining = size
    while remaining > 0:
        chunk = handle.read(remaining)
        if not chunk:
            break
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def _stat_changed(before: os.stat_result, after: os.stat_result) -> bool:
    """Detect whether size, inode, or modification time changed between two stats."""
    return (
        before.st_size != after.st_size
        or before.st_mtime_ns != after.st_mtime_ns
        or (before.st_ino != 0 and after.st_ino != 0 and before.st_ino != after.st_ino)
    )


def _allocate_window_budgets(cfg: SamplingConfig, file_size: int) -> tuple[int, int, int]:
    """Compute head, middle, and tail target sizes respecting ``max_total_bytes``."""
    requested = [cfg.head_size, cfg.middle_size, cfg.tail_size]
    total_requested = sum(requested)
    cap = min(cfg.max_total_bytes, file_size)

    if total_requested == 0 or cap == 0:
        return (0, 0, 0)
    if total_requested <= cap:
        return (cfg.head_size, cfg.middle_size, cfg.tail_size)

    # Proportionally scale active windows so all enabled windows stay represented.
    allocated = [int(size * cap / total_requested) for size in requested]
    remainder = cap - sum(allocated)
    for idx in range(3):
        if remainder <= 0:
            break
        if allocated[idx] < requested[idx]:
            allocated[idx] += 1
            remainder -= 1
    return (allocated[0], allocated[1], allocated[2])


def sample_file(
    path: str | os.PathLike[str],
    config: SamplingConfig | None = None,
) -> FileSample:
    """Sample non-overlapping beginning, middle, and end windows from ``path``.

    Guarantees bounded memory usage regardless of file size. Small files that fit
    within ``max_total_bytes`` are read once sequentially into ``head`` so bytes are
    never counted twice by downstream entropy or text analyzers.

    Args:
        path: Path to the file to inspect.
        config: Optional :class:`SamplingConfig`; uses safe defaults if omitted.

    Returns:
        A :class:`FileSample` containing the sampled windows and metadata.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        IsADirectoryError: If ``path`` points to a directory.
        PermissionError: If ``path`` cannot be read due to permissions.
        OSError: For other filesystem errors encountered while opening or reading.
    """
    cfg = config or SamplingConfig()
    target = Path(path)

    with target.open("rb") as handle:
        stat_before = os.fstat(handle.fileno())
        file_size = stat_before.st_size

        warnings: list[str] = []
        windows_read: list[str] = []
        head = b""
        middle = b""
        tail = b""
        modified = False

        if file_size > 0 and cfg.max_total_bytes > 0:
            # Small-file fast path: read once sequentially if entire file fits budget.
            if file_size <= cfg.max_total_bytes:
                head = _read_exact_window(handle, 0, file_size)
                if head:
                    windows_read.append("head")
                if len(head) < file_size:
                    modified = True
                    warnings.append("file_shrank_during_sampling")
            else:
                head_cap, mid_cap, tail_cap = _allocate_window_budgets(cfg, file_size)

                # Head window
                head_len = min(head_cap, file_size)
                if head_len > 0:
                    head = _read_exact_window(handle, 0, head_len)
                    if head:
                        windows_read.append("head")
                    if len(head) < head_len:
                        modified = True
                        warnings.append("head_read_shorter_than_expected")
                head_end = len(head)

                # Tail window (non-overlapping with head)
                tail_start = file_size
                tail_len = min(tail_cap, max(0, file_size - head_end))
                if tail_len > 0:
                    tail_start = file_size - tail_len
                    tail = _read_exact_window(handle, tail_start, tail_len)
                    if tail:
                        windows_read.append("tail")
                    if len(tail) < tail_len:
                        modified = True
                        warnings.append("tail_read_shorter_than_expected")

                # Middle window (strictly between head_end and tail_start)
                available_mid = max(0, tail_start - head_end)
                mid_len = min(mid_cap, available_mid)
                if mid_len > 0:
                    mid_start = head_end + (available_mid - mid_len) // 2
                    middle = _read_exact_window(handle, mid_start, mid_len)
                    if middle:
                        windows_read.append("middle")
                    if len(middle) < mid_len:
                        modified = True
                        warnings.append("middle_read_shorter_than_expected")

        stat_after = os.fstat(handle.fileno())
        if _stat_changed(stat_before, stat_after):
            modified = True
            warnings.append("file_modified_during_inspection")

        try:
            path_stat_after = os.stat(target)
        except OSError:
            modified = True
            warnings.append("file_unlinked_or_inaccessible_after_inspection")
        else:
            if _stat_changed(stat_after, path_stat_after):
                modified = True
                warnings.append("file_replaced_during_inspection")

    bytes_sampled = len(head) + len(middle) + len(tail)
    return FileSample(
        file_size=file_size,
        head=head,
        middle=middle,
        tail=tail,
        bytes_sampled=bytes_sampled,
        windows_read=tuple(windows_read),
        truncated=bytes_sampled < max(file_size, stat_after.st_size),
        modified_during_read=modified,
        warnings=tuple(warnings),
    )
