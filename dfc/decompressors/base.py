"""Common streaming decompressor interface, statistics contract, and exceptions."""

from __future__ import annotations

import hashlib
import os
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import BinaryIO

from dfc.compressors.base import CodecUnavailableError, CompressionError, validate_chunk_size

DEFAULT_DECOMPRESS_CHUNK_SIZE = 64 * 1024


class DecompressionError(CompressionError):
    """Raised when streaming decompression fails due to corrupt, truncated, or invalid input."""


@dataclass(frozen=True, slots=True)
class DecompressionStats:
    """Execution statistics returned by every streaming decompressor adapter."""

    source_size: int
    restored_size: int
    sha256: str
    codec: str
    dictionary_used: bool = False
    dict_id: str | None = None


def new_sha256() -> hashlib._Hash:
    """Create a fresh incremental SHA-256 hasher."""
    return hashlib.sha256()


class BaseDecompressor(ABC):
    """Abstract streaming interface implemented by every DFC decompressor adapter."""

    codec_name: str
    extensions: tuple[str, ...]

    @abstractmethod
    def is_available(self) -> bool:
        """Return ``True`` if the underlying decoder backend can be loaded."""

    @abstractmethod
    def decompress_stream(
        self,
        source: BinaryIO,
        dest: BinaryIO,
        *,
        chunk_size: int = DEFAULT_DECOMPRESS_CHUNK_SIZE,
        dict_path: str | os.PathLike[str] | None = None,
        expected_dict_id: str | None = None,
    ) -> DecompressionStats:
        """Decompress ``source`` into ``dest`` using bounded-memory streaming reads."""


def check_chunk_size(chunk_size: int) -> int:
    """Validate streaming buffer chunk size."""
    return validate_chunk_size(chunk_size)


__all__ = [
    "BaseDecompressor",
    "CodecUnavailableError",
    "DEFAULT_DECOMPRESS_CHUNK_SIZE",
    "DecompressionError",
    "DecompressionStats",
    "check_chunk_size",
    "new_sha256",
]
