"""Bounded-memory restoration adapter for ``store`` (uncompressed) files."""

from __future__ import annotations

import os
from typing import BinaryIO

from dfc.decompressors.base import (
    DEFAULT_DECOMPRESS_CHUNK_SIZE,
    BaseDecompressor,
    DecompressionError,
    DecompressionStats,
    check_chunk_size,
    new_sha256,
)


class StoreDecompressor(BaseDecompressor):
    """Restores stored files by bounded-memory byte copy without codec decoding."""

    codec_name = "store"
    extensions = (".dfcstore",)

    def is_available(self) -> bool:
        return True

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
            raise DecompressionError("store restoration does not support dictionaries")

        hasher = new_sha256()
        total_bytes = 0

        try:
            while True:
                chunk = source.read(buf_size)
                if not chunk:
                    break
                dest.write(chunk)
                hasher.update(chunk)
                total_bytes += len(chunk)
        except Exception as exc:
            raise DecompressionError(f"store restoration failed: {exc}") from exc

        return DecompressionStats(
            source_size=total_bytes,
            restored_size=total_bytes,
            sha256=hasher.hexdigest(),
            codec=self.codec_name,
        )
