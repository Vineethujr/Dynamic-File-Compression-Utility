"""Bounded-memory passthrough (``store``) compressor adapter."""

from __future__ import annotations

from typing import BinaryIO

from dfc.compressors.base import (
    BaseCompressor,
    CompressionError,
    StreamStats,
    iter_bounded_chunks,
    new_sha256,
)


class StoreCompressor(BaseCompressor):
    """Uncompressed bounded-memory copy adapter (never hard-links or modifies source)."""

    codec_name = "store"
    default_extension = ".dfcstore"
    framing_name = "raw_store"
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
        total_bytes = 0
        chunk_count = 0

        try:
            for chunk in iter_bounded_chunks(source, chunk_size):
                total_bytes += len(chunk)
                chunk_count += 1
                hasher.update(chunk)
                dest.write(chunk)
        except CompressionError:
            raise
        except Exception as exc:
            raise CompressionError(f"store copy failed: {exc}") from exc

        return StreamStats(
            original_size=total_bytes,
            compressed_size=total_bytes,
            chunk_count=chunk_count,
            sha256=hasher.hexdigest(),
            parallel_used=False,
            workers_used=1,
            framing=self.framing_name,
        )
