"""Standard-library streaming bzip2 decompressor with strict EOF validation."""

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


class Bz2Decompressor(BaseDecompressor):
    """Bounded-memory bzip2 decoder supporting concatenated streams."""

    codec_name = "bz2"
    extensions = (".bz2", ".bzip2")

    def is_available(self) -> bool:
        return importlib.util.find_spec("bz2") is not None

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
            raise DecompressionError("bz2 decompression does not support dictionaries")

        try:
            import bz2
        except ImportError as exc:
            raise CodecUnavailableError(
                "bz2 codec is unavailable in this Python build"
            ) from exc

        hasher = new_sha256()
        source_size = 0
        restored_size = 0
        saw_input = False
        in_stream = False

        try:
            dobj = bz2.BZ2Decompressor()
            while True:
                chunk = source.read(buf_size)
                if not chunk:
                    break
                saw_input = True
                source_size += len(chunk)
                pending = chunk

                while pending:
                    in_stream = True
                    out = dobj.decompress(pending, max_length=buf_size)
                    if out:
                        dest.write(out)
                        hasher.update(out)
                        restored_size += len(out)

                    if dobj.eof:
                        leftover = dobj.unused_data
                        dobj = bz2.BZ2Decompressor()
                        in_stream = False
                        pending = leftover
                    elif not dobj.needs_input:
                        pending = b""
                        while not dobj.eof and not dobj.needs_input:
                            more = dobj.decompress(b"", max_length=buf_size)
                            if more:
                                dest.write(more)
                                hasher.update(more)
                                restored_size += len(more)
                            elif not dobj.eof and not dobj.needs_input:
                                break
                        if dobj.eof:
                            leftover = dobj.unused_data
                            dobj = bz2.BZ2Decompressor()
                            in_stream = False
                            pending = leftover
                    else:
                        pending = b""

            if not saw_input or in_stream:
                raise DecompressionError("Corrupted or truncated bz2 stream")
        except DecompressionError:
            raise
        except Exception as exc:
            raise DecompressionError(f"bz2 decompression failed: {exc}") from exc

        return DecompressionStats(
            source_size=source_size,
            restored_size=restored_size,
            sha256=hasher.hexdigest(),
            codec=self.codec_name,
        )
