"""Optional streaming Zstandard compressor adapter with frame and dictionary support."""

from __future__ import annotations

import importlib.util
import os
from typing import BinaryIO

from dfc.compressors.base import (
    BaseCompressor,
    CodecUnavailableError,
    CompressionError,
    StreamStats,
    iter_bounded_chunks,
    new_sha256,
    validate_chunk_size,
)
from dfc.compressors.parallel import compress_parallel_frames
from dfc.dictionary_trainer import LoadedDictionary, load_dictionary
from dfc.strategies.level_selector import validate_level


def _import_zstandard():
    try:
        import zstandard
    except ImportError as exc:
        raise CodecUnavailableError(
            "Optional codec 'zstd' is not installed. Install with: pip install zstandard"
        ) from exc
    return zstandard


class ZstdCompressor(BaseCompressor):
    """Streaming Zstandard adapter using the optional ``zstandard`` package.

    Supports single-stream compression, bounded parallel compression producing
    concatenated independent RFC 8878 Zstandard frames, and optional trained
    dictionary compression for both serial and parallel execution.
    """

    codec_name = "zstd"
    default_extension = ".zst"
    framing_name = "zstd_stream"
    parallel_framing_name = "zstd_concatenated_frames"
    supports_parallel = True

    def is_available(self) -> bool:
        return importlib.util.find_spec("zstandard") is not None

    def validate_zstd_params(
        self,
        *,
        level: int,
        chunk_size: int,
        dict_id: str | None = None,
        dict_path: str | os.PathLike[str] | None = None,
    ) -> None:
        """Validate Zstandard parameters including explicit dictionary pairing."""
        validate_level(self.codec_name, level)
        validate_chunk_size(chunk_size)
        if dict_id is not None and dict_path is None:
            raise CompressionError(
                f"Explicit dict_id {dict_id!r} requires a valid dictionary file (dict_path); "
                "refusing to fall back to non-dictionary compression"
            )

    def _prepare_dictionary(
        self,
        zstandard,
        *,
        dict_path: str | os.PathLike[str] | None,
        dict_id: str | None,
    ) -> tuple[LoadedDictionary | None, object | None]:
        """Load and validate a Zstandard dictionary before starting compression."""
        if dict_path is None:
            if dict_id is not None:
                raise CompressionError(
                    f"Explicit dict_id {dict_id!r} requires a valid dictionary file (dict_path); "
                    "refusing to fall back to non-dictionary compression"
                )
            return None, None

        loaded = load_dictionary(dict_path, expected_dict_id=dict_id)
        return loaded, zstandard.ZstdCompressionDict(loaded.dict_bytes)

    def compress_chunk_frame(self, chunk: bytes, *, level: int) -> bytes:
        """Compress a single independent RFC 8878 Zstandard frame."""
        zstandard = _import_zstandard()
        compressor = zstandard.ZstdCompressor(level=level)
        return compressor.compress(chunk)

    def compress_stream(
        self,
        source: BinaryIO,
        dest: BinaryIO,
        *,
        level: int,
        chunk_size: int,
        dict_id: str | None = None,
        dict_path: str | os.PathLike[str] | None = None,
    ) -> StreamStats:
        self.validate_zstd_params(
            level=level,
            chunk_size=chunk_size,
            dict_id=dict_id,
            dict_path=dict_path,
        )
        zstandard = _import_zstandard()
        loaded_dict, zstd_dict = self._prepare_dictionary(
            zstandard,
            dict_path=dict_path,
            dict_id=dict_id,
        )

        hasher = new_sha256()
        original_size = 0
        chunk_count = 0

        class _CountingSink:
            def __init__(self, target: BinaryIO) -> None:
                self._target = target
                self.bytes_written = 0

            def write(self, data: bytes | bytearray | memoryview) -> int:
                written = self._target.write(data)
                count = len(data) if written is None else written
                self.bytes_written += count
                return count

            def flush(self) -> None:
                self._target.flush()

        sink = _CountingSink(dest)

        try:
            cctx = (
                zstandard.ZstdCompressor(level=level, dict_data=zstd_dict)
                if zstd_dict is not None
                else zstandard.ZstdCompressor(level=level)
            )
            with cctx.stream_writer(sink, closefd=False) as writer:
                for chunk in iter_bounded_chunks(source, chunk_size):
                    original_size += len(chunk)
                    chunk_count += 1
                    hasher.update(chunk)
                    writer.write(chunk)
        except CompressionError:
            raise
        except Exception as exc:
            raise CompressionError(f"zstd compression failed: {exc}") from exc

        return StreamStats(
            original_size=original_size,
            compressed_size=sink.bytes_written,
            chunk_count=chunk_count,
            sha256=hasher.hexdigest(),
            parallel_used=False,
            workers_used=1,
            framing=self.framing_name,
            dict_id=str(loaded_dict.dict_id) if loaded_dict is not None else None,
            dict_filename=loaded_dict.path.name if loaded_dict is not None else None,
            dict_size=loaded_dict.dict_size if loaded_dict is not None else None,
            dict_applied=loaded_dict is not None,
        )

    def compress_parallel(
        self,
        source: BinaryIO,
        dest: BinaryIO,
        *,
        level: int,
        chunk_size: int,
        threads: int,
        dict_id: str | None = None,
        dict_path: str | os.PathLike[str] | None = None,
        max_pending_chunks: int | None = None,
    ) -> StreamStats:
        """Compress independent Zstandard frames concurrently with bounded memory.

        When ``dict_path`` is provided, every independent frame is compressed with
        its own per-call ``ZstdCompressionDict`` instance constructed from the
        validated dictionary bytes so worker threads never share mutable C state.
        """
        self.validate_zstd_params(
            level=level,
            chunk_size=chunk_size,
            dict_id=dict_id,
            dict_path=dict_path,
        )
        if threads <= 1:
            return self.compress_stream(
                source,
                dest,
                level=level,
                chunk_size=chunk_size,
                dict_id=dict_id,
                dict_path=dict_path,
            )

        zstandard = _import_zstandard()
        loaded_dict, _ = self._prepare_dictionary(
            zstandard,
            dict_path=dict_path,
            dict_id=dict_id,
        )
        dict_bytes = loaded_dict.dict_bytes if loaded_dict is not None else None

        def _make_compressor():
            if dict_bytes is not None:
                return zstandard.ZstdCompressor(
                    level=level,
                    dict_data=zstandard.ZstdCompressionDict(dict_bytes),
                )
            return zstandard.ZstdCompressor(level=level)

        def _compress_frame(chunk: bytes) -> bytes:
            # Create a fresh compressor (and dict wrapper) per call so worker threads
            # never share mutable native state.
            return _make_compressor().compress(chunk)

        return compress_parallel_frames(
            source,
            dest,
            compress_chunk_fn=_compress_frame,
            chunk_size=chunk_size,
            threads=threads,
            framing=self.parallel_framing_name,
            empty_frame_fn=lambda: _make_compressor().compress(b""),
            max_pending_chunks=max_pending_chunks,
            dict_id=str(loaded_dict.dict_id) if loaded_dict is not None else None,
            dict_filename=loaded_dict.path.name if loaded_dict is not None else None,
            dict_size=loaded_dict.dict_size if loaded_dict is not None else None,
            dict_applied=loaded_dict is not None,
        )
