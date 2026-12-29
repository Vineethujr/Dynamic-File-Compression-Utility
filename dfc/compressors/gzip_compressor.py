"""Standard-library streaming gzip compressor adapter."""

from __future__ import annotations

import gzip
from typing import BinaryIO

from dfc.compressors.base import (
    BaseCompressor,
    CompressionError,
    StreamStats,
    iter_bounded_chunks,
    new_sha256,
)


class _CountingWriter:
    """Thin write wrapper tracking total bytes written to ``dest``."""

    def __init__(self, target: BinaryIO) -> None:
        self._target = target
        self.bytes_written = 0

    def write(self, data: bytes | bytearray | memoryview) -> int:
        written = self._target.write(data)
        self.bytes_written += len(data) if written is None else written
        return len(data) if written is None else written

    def flush(self) -> None:
        self._target.flush()


class GzipCompressor(BaseCompressor):
    """Streaming RFC 1952 gzip adapter using Python's ``gzip`` module."""

    codec_name = "gzip"
    default_extension = ".gz"
    framing_name = "gzip_stream"
    supports_parallel = False

    def is_available(self) -> bool:
        return True

    def compress_stream(
        self,
        source: BinaryIO,
        dest: BinaryIO,
        *,
        level: int,
        chunk_size: int,
        dict_id: str | None = None,
    ) -> StreamStats:
        self.validate_params(level=level, chunk_size=chunk_size, dict_id=dict_id)

        hasher = new_sha256()
        original_size = 0
        chunk_count = 0
        counter = _CountingWriter(dest)

        try:
            # mtime=0 ensures deterministic headers; closefd is avoided because
            # fileobj= leaves ownership of dest with the caller.
            with gzip.GzipFile(
                filename="",
                mode="wb",
                fileobj=counter,
                compresslevel=level,
                mtime=0,
            ) as gz_writer:
                for chunk in iter_bounded_chunks(source, chunk_size):
                    original_size += len(chunk)
                    chunk_count += 1
                    hasher.update(chunk)
                    gz_writer.write(chunk)
        except CompressionError:
            raise
        except Exception as exc:
            raise CompressionError(f"gzip compression failed: {exc}") from exc

        return StreamStats(
            original_size=original_size,
            compressed_size=counter.bytes_written,
            chunk_count=chunk_count,
            sha256=hasher.hexdigest(),
            parallel_used=False,
            workers_used=1,
            framing=self.framing_name,
        )
