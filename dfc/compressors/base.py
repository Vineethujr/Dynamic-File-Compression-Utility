"""Common streaming compressor interface, statistics contract, and shared helpers."""

from __future__ import annotations

import hashlib
from abc import ABC, abstractmethod
from collections.abc import Iterator
from dataclasses import dataclass
from typing import BinaryIO

from dfc.strategies.level_selector import validate_level


class CompressionError(RuntimeError):
    """Raised when streaming compression fails or encounters invalid parameters."""


class CodecUnavailableError(CompressionError):
    """Raised when an optional or platform-missing codec backend cannot be imported."""


@dataclass(frozen=True, slots=True)
class StreamStats:
    """Execution statistics returned by every streaming compressor adapter."""

    original_size: int
    compressed_size: int
    chunk_count: int
    sha256: str
    parallel_used: bool
    workers_used: int
    framing: str
    dict_id: str | None = None
    dict_filename: str | None = None
    dict_size: int | None = None
    dict_applied: bool = False


def validate_chunk_size(chunk_size: int) -> int:
    """Validate that ``chunk_size`` is a positive integer (excluding booleans)."""
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size <= 0:
        raise ValueError(f"chunk_size must be a positive integer, got {chunk_size!r}")
    return chunk_size


def iter_bounded_chunks(source: BinaryIO, chunk_size: int) -> Iterator[bytes]:
    """Yield successive chunks of at most ``chunk_size`` bytes from ``source``."""
    size = validate_chunk_size(chunk_size)
    while True:
        chunk = source.read(size)
        if not chunk:
            break
        yield chunk


def new_sha256() -> hashlib._Hash:
    """Create a fresh incremental SHA-256 hasher."""
    return hashlib.sha256()


class BaseCompressor(ABC):
    """Abstract streaming interface implemented by every DFC codec adapter."""

    codec_name: str
    default_extension: str
    framing_name: str
    supports_parallel: bool = False

    def validate_params(self, *, level: int, chunk_size: int, dict_id: str | None) -> None:
        """Validate level, chunk size, and dictionary constraints before opening streams."""
        validate_level(self.codec_name, level)
        validate_chunk_size(chunk_size)
        if dict_id is not None:
            raise CompressionError(
                f"Dictionary compression is not supported in Step 4 for codec '{self.codec_name}' "
                f"(received dict_id={dict_id!r})"
            )

    @abstractmethod
    def is_available(self) -> bool:
        """Return ``True`` if the underlying codec backend can be loaded."""

    @abstractmethod
    def compress_stream(
        self,
        source: BinaryIO,
        dest: BinaryIO,
        *,
        level: int,
        chunk_size: int,
        dict_id: str | None = None,
    ) -> StreamStats:
        """Compress ``source`` into ``dest`` using bounded-memory streaming reads."""
