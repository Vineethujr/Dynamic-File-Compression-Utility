"""Standard-library streaming LZMA/XZ compressor adapter."""

from __future__ import annotations

import importlib.util
from typing import BinaryIO

from dfc.compressors.base import (
    BaseCompressor,
    CodecUnavailableError,
    CompressionError,
    StreamStats,
    iter_bounded_chunks,
    new_sha256,
)


class LzmaCompressor(BaseCompressor):
    """Streaming XZ-container adapter using Python's ``lzma.LZMACompressor``."""

    codec_name = "lzma"
    default_extension = ".xz"
    framing_name = "xz_stream"
    supports_parallel = False

    def is_available(self) -> bool:
        return importlib.util.find_spec("lzma") is not None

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

        try:
            import lzma
        except ImportError as exc:
            raise CodecUnavailableError(
                "lzma codec is unavailable in this Python build"
            ) from exc

        hasher = new_sha256()
        original_size = 0
        compressed_size = 0
        chunk_count = 0

        try:
            compressor = lzma.LZMACompressor(format=lzma.FORMAT_XZ, preset=level)
            for chunk in iter_bounded_chunks(source, chunk_size):
                original_size += len(chunk)
                chunk_count += 1
                hasher.update(chunk)
                out = compressor.compress(chunk)
                if out:
                    dest.write(out)
                    compressed_size += len(out)

            tail = compressor.flush()
            if tail:
                dest.write(tail)
                compressed_size += len(tail)
        except CompressionError:
            raise
        except Exception as exc:
            raise CompressionError(f"lzma/xz compression failed: {exc}") from exc

        return StreamStats(
            original_size=original_size,
            compressed_size=compressed_size,
            chunk_count=chunk_count,
            sha256=hasher.hexdigest(),
            parallel_used=False,
            workers_used=1,
            framing=self.framing_name,
        )
