"""Unified bounded-memory decompression facade for all DFC codecs and stored files."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dfc.decompressors import (
    DEFAULT_DECOMPRESS_CHUNK_SIZE,
    CodecUnavailableError,
    DecompressionError,
    DecompressionStats,
    codec_from_extension,
    get_decompressor,
)
from dfc.dictionary_trainer import DictionaryError
from dfc.manifest import CompressionManifest, load_manifest
from dfc.output_manager import (
    _paths_refer_to_same_file,
    create_temp_path,
    fsync_handle,
    safe_unlink,
)


@dataclass(frozen=True, slots=True)
class DecompressionResult:
    """Result returned after safely decompressing or restoring a DFC output file."""

    source_path: Path
    output_path: Path
    codec: str
    source_size: int
    restored_size: int
    sha256: str
    dictionary_used: bool
    dict_id: str | None
    stats: DecompressionStats


def _infer_default_destination(source_path: Path, manifest: CompressionManifest | None) -> Path:
    """Choose a safe default restored path without overwriting ``source_path``."""
    if manifest is not None:
        candidate = source_path.parent / manifest.source_filename
        if candidate.resolve(strict=False).parent != source_path.parent.resolve(strict=False):
            raise ValueError(
                "Manifest source_filename resolves outside the source directory"
            )
        return candidate

    if codec_from_extension(source_path) is not None and source_path.stem:
        return source_path.parent / source_path.stem

    raise ValueError(
        f"Cannot determine default destination path for '{source_path.name}'; "
        "provide destination explicitly"
    )


class Decompressor:
    """Safely decompresses DFC-compressed or stored files with bounded memory."""

    def decompress(
        self,
        source: str | os.PathLike[str],
        destination: str | os.PathLike[str] | None = None,
        *,
        codec: str | None = None,
        dict_path: str | os.PathLike[str] | None = None,
        overwrite: bool = False,
        chunk_size: int = DEFAULT_DECOMPRESS_CHUNK_SIZE,
        manifest_path: str | os.PathLike[str] | None = None,
    ) -> DecompressionResult:
        """Decompress or restore ``source`` safely using atomic temp-file replacement.

        Codec selection priority:
        1. Explicit ``codec`` argument when supplied.
        2. Sidecar ``.dfc`` manifest (``<source>.dfc`` or ``manifest_path``) when present.
        3. Reliable extension-based detection.

        When a manifest records dictionary-backed Zstandard compression, ``dict_path``
        is required and validated against the manifest's ``dict_id``.
        """
        source_path = Path(source)
        if not source_path.exists():
            raise FileNotFoundError(f"Source file does not exist: {source_path}")
        if source_path.is_dir():
            raise IsADirectoryError(f"Source path is a directory, expected a file: {source_path}")

        manifest: CompressionManifest | None = None
        if manifest_path is not None:
            manifest = load_manifest(manifest_path)
        else:
            sidecar = Path(f"{source_path}.dfc")
            if sidecar.exists() and sidecar.is_file():
                manifest = load_manifest(sidecar)

        resolved_codec: str | None
        if codec is not None:
            resolved_codec = codec.strip().lower()
        elif manifest is not None:
            resolved_codec = manifest.codec
        else:
            resolved_codec = codec_from_extension(source_path)

        if resolved_codec is None:
            raise ValueError(
                f"Cannot determine codec for '{source_path.name}'; "
                "provide codec explicitly or ensure its .dfc manifest is present"
            )

        adapter = get_decompressor(resolved_codec)
        if not adapter.is_available():
            raise CodecUnavailableError(
                f"Codec '{resolved_codec}' is not available in the current environment"
            )

        # Preserve dictionary requirement whenever manifest indicates dictionary usage.
        expected_dict_id: str | None = None
        if manifest is not None and (manifest.dict_applied or manifest.dict_id is not None):
            if resolved_codec == "zstd":
                expected_dict_id = manifest.dict_id
                if dict_path is None:
                    raise DictionaryError(
                        f"Compressed file '{source_path.name}' requires Zstandard dictionary "
                        f"(dict_id={manifest.dict_id!r}, filename={manifest.dict_filename!r}); "
                        "provide dict_path explicitly"
                    )

        dest_path = (
            Path(destination)
            if destination is not None
            else _infer_default_destination(source_path, manifest)
        )

        if _paths_refer_to_same_file(source_path, dest_path):
            raise ValueError(f"Refusing to overwrite compressed source file: {dest_path}")
        if dest_path.exists() and dest_path.is_dir():
            raise IsADirectoryError(f"Destination path is a directory: {dest_path}")
        if dest_path.exists() and not overwrite:
            raise FileExistsError(
                f"Destination already exists: {dest_path} (pass overwrite=True to replace)"
            )

        tmp_path = create_temp_path(dest_path)
        try:
            with source_path.open("rb") as src_handle, tmp_path.open("wb") as dst_handle:
                stats = adapter.decompress_stream(
                    src_handle,
                    dst_handle,
                    chunk_size=chunk_size,
                    dict_path=dict_path,
                    expected_dict_id=expected_dict_id,
                )
                fsync_handle(dst_handle)
            os.replace(tmp_path, dest_path)
        except BaseException:
            safe_unlink(tmp_path)
            raise

        return DecompressionResult(
            source_path=source_path,
            output_path=dest_path,
            codec=resolved_codec,
            source_size=stats.source_size,
            restored_size=stats.restored_size,
            sha256=stats.sha256,
            dictionary_used=stats.dictionary_used,
            dict_id=stats.dict_id,
            stats=stats,
        )


def decompress_file(
    source: str | os.PathLike[str],
    destination: str | os.PathLike[str] | None = None,
    codec: str | None = None,
    dict_path: str | os.PathLike[str] | None = None,
    overwrite: bool = False,
) -> DecompressionResult:
    """Decompress or restore ``source`` using DFC's unified streaming decompressor."""
    return Decompressor().decompress(
        source,
        destination=destination,
        codec=codec,
        dict_path=dict_path,
        overwrite=overwrite,
    )
