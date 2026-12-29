"""Optional incremental streaming Brotli decompressor adapter."""

from __future__ import annotations

import importlib.util
import os
from typing import BinaryIO

from dfc.decompressors.base import (
    DEFAULT_DECOMPRESS_CHUNK_SIZE,
    BaseDecompressor,
    CodecUnavailableError,
    DecompressionError,
    DecompressionStats,
    check_chunk_size,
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


class BrotliDecompressor(BaseDecompressor):
    """Bounded-memory Brotli decoder using ``brotli.Decompressor.process``."""

    codec_name = "brotli"
    extensions = (".br", ".brotli")

    def is_available(self) -> bool:
        return importlib.util.find_spec("brotli") is not None

    def decompress_stream(
        self,
        source: BinaryIO,
        dest: BinaryIO,
        *,
        chunk_size: int = DEFAULT_DECOMPRESS_CHUNK_SIZE,
        dict_path: str | os.PathLike[str] | None = None,
        expected_dict_id: str | None = None,
    ) -> DecompressionStats:
        buf_size = check_chunk_size(chunk_size)
        if dict_path is not None or expected_dict_id is not None:
            raise DecompressionError("brotli decompression does not support dictionaries")

        brotli = _import_brotli()
        hasher = new_sha256()
        source_size = 0
        restored_size = 0
        saw_input = False

        try:
            decompressor = brotli.Decompressor()
            while True:
                chunk = source.read(buf_size)
                if not chunk:
                    break
                saw_input = True
                source_size += len(chunk)
                out = decompressor.process(chunk)
                if out:
                    dest.write(out)
                    hasher.update(out)
                    restored_size += len(out)

            if not saw_input or not decompressor.is_finished():
                raise DecompressionError("Corrupted or truncated Brotli stream")
        except DecompressionError:
            raise
        except Exception as exc:
            raise DecompressionError(f"brotli decompression failed: {exc}") from exc

        return DecompressionStats(
            source_size=source_size,
            restored_size=restored_size,
            sha256=hasher.hexdigest(),
            codec=self.codec_name,
        )
