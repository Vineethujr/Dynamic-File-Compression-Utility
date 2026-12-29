"""Optional streaming Zstandard decompressor with multi-frame and dictionary support."""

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
from dfc.dictionary_trainer import DictionaryError, LoadedDictionary, load_dictionary


def _import_zstandard():
    try:
        import zstandard
    except ImportError as exc:
        raise CodecUnavailableError(
            "Optional codec 'zstd' is not installed. Install with: pip install zstandard"
        ) from exc
    return zstandard


class ZstdDecompressor(BaseDecompressor):
    """Bounded-memory Zstandard decoder supporting concatenated frames and dictionaries.

    Uses ``decompressobj()`` in a frame loop rather than ``stream_reader`` because
    ``zstandard.stream_reader(..., read_across_frames=True)`` can silently stop at
    a truncated frame boundary without raising an exception.
    """

    codec_name = "zstd"
    extensions = (".zst", ".zstd")

    def is_available(self) -> bool:
        return importlib.util.find_spec("zstandard") is not None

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
        zstandard = _import_zstandard()

        loaded_dict: LoadedDictionary | None = None
        zstd_dict = None
        if dict_path is not None:
            loaded_dict = load_dictionary(dict_path, expected_dict_id=expected_dict_id)
            zstd_dict = zstandard.ZstdCompressionDict(loaded_dict.dict_bytes)
        elif expected_dict_id is not None:
            raise DictionaryError(
                f"Zstandard stream requires dictionary ID '{expected_dict_id}', "
                "but no dictionary file (dict_path) was provided"
            )

        dctx = (
            zstandard.ZstdDecompressor(dict_data=zstd_dict)
            if zstd_dict is not None
            else zstandard.ZstdDecompressor()
        )

        hasher = new_sha256()
        source_size = 0
        restored_size = 0
        saw_input = False
        in_frame = False
        dobj = dctx.decompressobj()

        try:
            while True:
                chunk = source.read(buf_size)
                if not chunk:
                    break
                saw_input = True
                source_size += len(chunk)
                pending = chunk

                while pending:
                    in_frame = True
                    out = dobj.decompress(pending)
                    if out:
                        dest.write(out)
                        hasher.update(out)
                        restored_size += len(out)

                    if dobj.eof:
                        leftover = dobj.unused_data
                        dobj = dctx.decompressobj()
                        in_frame = False
                        pending = leftover
                    else:
                        pending = b""

            if not saw_input or in_frame:
                raise DecompressionError("Corrupted or truncated Zstandard frame")
        except (DecompressionError, DictionaryError, CodecUnavailableError):
            raise
        except Exception as exc:
            raise DecompressionError(f"zstd decompression failed: {exc}") from exc

        return DecompressionStats(
            source_size=source_size,
            restored_size=restored_size,
            sha256=hasher.hexdigest(),
            codec=self.codec_name,
            dictionary_used=(loaded_dict is not None),
            dict_id=str(loaded_dict.dict_id) if loaded_dict is not None else None,
        )
