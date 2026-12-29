"""Optional streaming Brotli compressor adapter."""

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


def _import_brotli():
    try:
        import brotli
    except ImportError as exc:
        raise CodecUnavailableError(
            "Optional codec 'brotli' is not installed. Install with: pip install brotli"
        ) from exc
    return brotli


class BrotliCompressor(BaseCompressor):
    """Streaming Brotli adapter using the optional ``brotli`` package."""

    codec_name = "brotli"
    default_extension = ".br"
    framing_name = "brotli_stream"
    supports_parallel = False

    def is_available(self) -> bool:
        return importlib.util.find_spec("brotli") is not None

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
        brotli = _import_brotli()

        hasher = new_sha256()
        original_size = 0
        compressed_size = 0
        chunk_count = 0

        try:
            compressor = brotli.Compressor(quality=level)
            for chunk in iter_bounded_chunks(source, chunk_size):
                original_size += len(chunk)
                chunk_count += 1
                hasher.update(chunk)
                out = compressor.process(chunk)
                if out:
                    dest.write(out)
                    compressed_size += len(out)

            tail = compressor.finish()
            if tail:
                dest.write(tail)
                compressed_size += len(tail)
        except CompressionError:
            raise
        except Exception as exc:
            raise CompressionError(f"brotli compression failed: {exc}") from exc

        return StreamStats(
            original_size=original_size,
            compressed_size=compressed_size,
            chunk_count=chunk_count,
            sha256=hasher.hexdigest(),
            parallel_used=False,
            workers_used=1,
            framing=self.framing_name,
        )
