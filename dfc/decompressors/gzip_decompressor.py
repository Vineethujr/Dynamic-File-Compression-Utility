"""Standard-library streaming gzip decompressor supporting multi-member streams."""

from __future__ import annotations

import os
import zlib
from typing import BinaryIO

from dfc.decompressors.base import (
    DEFAULT_DECOMPRESS_CHUNK_SIZE,
    BaseDecompressor,
    DecompressionError,
    DecompressionStats,
    check_chunk_size,
    new_sha256,
)


class GzipDecompressor(BaseDecompressor):
    """Bounded-memory RFC 1952 gzip decoder with strict EOF validation."""

    codec_name = "gzip"
    extensions = (".gz", ".gzip")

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
            raise DecompressionError("gzip decompression does not support dictionaries")

        hasher = new_sha256()
        source_size = 0
        restored_size = 0
        saw_input = False
        in_member = False

        try:
            dobj = zlib.decompressobj(wbits=16 + zlib.MAX_WBITS)

            while True:
                chunk = source.read(buf_size)
                if not chunk:
                    break
                saw_input = True
                source_size += len(chunk)
                pending = chunk

                while pending:
                    in_member = True
                    out = dobj.decompress(pending, buf_size)
                    if out:
                        dest.write(out)
                        hasher.update(out)
                        restored_size += len(out)

                    if dobj.eof:
                        leftover = dobj.unused_data
                        dobj = zlib.decompressobj(wbits=16 + zlib.MAX_WBITS)
                        in_member = False
                        pending = leftover
                    elif dobj.unconsumed_tail:
                        pending = dobj.unconsumed_tail
                    else:
                        pending = b""

            if not saw_input or in_member:
                raise DecompressionError("Corrupted or truncated gzip stream")
        except DecompressionError:
            raise
        except Exception as exc:
            raise DecompressionError(f"gzip decompression failed: {exc}") from exc

        return DecompressionStats(
            source_size=source_size,
            restored_size=restored_size,
            sha256=hasher.hexdigest(),
            codec=self.codec_name,
        )
