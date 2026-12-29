"""Streaming compressor adapters and registry lookup."""

from __future__ import annotations

from dfc.compressors.base import (
    BaseCompressor,
    CodecUnavailableError,
    CompressionError,
    StreamStats,
)
from dfc.compressors.brotli_compressor import BrotliCompressor
from dfc.compressors.bz2_compressor import Bz2Compressor
from dfc.compressors.gzip_compressor import GzipCompressor
from dfc.compressors.lzma_compressor import LzmaCompressor
from dfc.compressors.parallel import compress_parallel_frames
from dfc.compressors.store import StoreCompressor
from dfc.compressors.zstd_compressor import ZstdCompressor

_COMPRESSOR_FACTORIES: dict[str, type[BaseCompressor]] = {
    "store": StoreCompressor,
    "gzip": GzipCompressor,
    "bz2": Bz2Compressor,
    "lzma": LzmaCompressor,
    "zstd": ZstdCompressor,
    "brotli": BrotliCompressor,
}


def get_compressor(codec: str) -> BaseCompressor:
    """Return a fresh :class:`BaseCompressor` adapter for ``codec``.

    Raises:
        ValueError: If ``codec`` is not a recognized DFC codec name.
    """
    normalized = codec.strip().lower()
    factory = _COMPRESSOR_FACTORIES.get(normalized)
    if factory is None:
        raise ValueError(
            f"Unsupported codec {codec!r}; expected one of: "
            f"{', '.join(_COMPRESSOR_FACTORIES.keys())}"
        )
    return factory()


__all__ = [
    "BaseCompressor",
    "BrotliCompressor",
    "Bz2Compressor",
    "CodecUnavailableError",
    "CompressionError",
    "GzipCompressor",
    "LzmaCompressor",
    "StoreCompressor",
    "StreamStats",
    "ZstdCompressor",
    "compress_parallel_frames",
    "get_compressor",
]
