"""Streaming decompressor adapters and registry lookup."""

from __future__ import annotations

from pathlib import Path

from dfc.decompressors.base import (
    DEFAULT_DECOMPRESS_CHUNK_SIZE,
    BaseDecompressor,
    CodecUnavailableError,
    DecompressionError,
    DecompressionStats,
)
from dfc.decompressors.brotli_decompressor import BrotliDecompressor
from dfc.decompressors.bz2_decompressor import Bz2Decompressor
from dfc.decompressors.gzip_decompressor import GzipDecompressor
from dfc.decompressors.lzma_decompressor import LzmaDecompressor
from dfc.decompressors.store_decompressor import StoreDecompressor
from dfc.decompressors.zstd_decompressor import ZstdDecompressor

_DECOMPRESSOR_FACTORIES: dict[str, type[BaseDecompressor]] = {
    "store": StoreDecompressor,
    "gzip": GzipDecompressor,
    "bz2": Bz2Decompressor,
    "lzma": LzmaDecompressor,
    "zstd": ZstdDecompressor,
    "brotli": BrotliDecompressor,
}

_EXTENSION_TO_CODEC: dict[str, str] = {
    ".gz": "gzip",
    ".gzip": "gzip",
    ".bz2": "bz2",
    ".bzip2": "bz2",
    ".xz": "lzma",
    ".lzma": "lzma",
    ".zst": "zstd",
    ".zstd": "zstd",
    ".br": "brotli",
    ".brotli": "brotli",
    ".dfcstore": "store",
}


def get_decompressor(codec: str) -> BaseDecompressor:
    """Return a fresh :class:`BaseDecompressor` adapter for ``codec``."""
    if not isinstance(codec, str) or not codec.strip():
        raise ValueError(f"Unsupported codec {codec!r}")
    normalized = codec.strip().lower()
    factory = _DECOMPRESSOR_FACTORIES.get(normalized)
    if factory is None:
        raise ValueError(
            f"Unsupported codec {codec!r}; expected one of: "
            f"{', '.join(_DECOMPRESSOR_FACTORIES.keys())}"
        )
    return factory()


def codec_from_extension(path: str | Path) -> str | None:
    """Infer a codec name from a reliable compressed file extension, or ``None``."""
    suffix = Path(path).suffix.lower()
    return _EXTENSION_TO_CODEC.get(suffix)


__all__ = [
    "BaseDecompressor",
    "BrotliDecompressor",
    "Bz2Decompressor",
    "CodecUnavailableError",
    "DEFAULT_DECOMPRESS_CHUNK_SIZE",
    "DecompressionError",
    "DecompressionStats",
    "GzipDecompressor",
    "LzmaDecompressor",
    "StoreDecompressor",
    "ZstdDecompressor",
    "codec_from_extension",
    "get_decompressor",
]
