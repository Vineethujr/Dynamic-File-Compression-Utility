"""Public streaming compression facade integrating Strategy CompressionPlans."""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from pathlib import Path

from dfc.compressors import (
    BaseCompressor,
    CodecUnavailableError,
    CompressionError,
    StreamStats,
    ZstdCompressor,
    get_compressor,
)
from dfc.manifest import (
    CompressionManifest,
    build_manifest,
    utc_timestamp_iso,
    write_manifest_to_temp,
)
from dfc.output_manager import (
    atomic_output_pair,
    create_temp_path,
    fsync_handle,
    resolve_output_paths,
    safe_unlink,
)
from dfc.strategy import CompressionPlan


@dataclass(frozen=True, slots=True)
class CompressionResult:
    """Result returned after compressing (or storing) a file and writing its manifest."""

    source_path: Path
    output_path: Path
    manifest_path: Path
    manifest: CompressionManifest
    stats: StreamStats


class Compressor:
    """Executes an existing :class:`CompressionPlan` using bounded-memory streaming.

    The Compressor never performs format detection or automatic codec/level selection.
    Parallel execution is enabled conservatively for Zstandard only (using RFC 8878
    concatenated independent frames); all other codecs execute serially.
    """

    def compress(
        self,
        source: str | os.PathLike[str],
        plan: CompressionPlan,
        destination: str | os.PathLike[str] | None = None,
        *,
        overwrite: bool = False,
        output_dir: str | os.PathLike[str] | None = None,
        manifest_path: str | os.PathLike[str] | None = None,
        max_pending_chunks: int | None = None,
        dict_path: str | os.PathLike[str] | None = None,
    ) -> CompressionResult:
        """Compress or store ``source`` according to ``plan`` and write a ``.dfc`` manifest.

        Args:
            source: Path to the input file (never modified or deleted).
            plan: Validated :class:`CompressionPlan` produced by the Strategy Engine.
            destination: Optional explicit output file path.
            overwrite: If ``False`` (default), refuse to overwrite existing files.
            output_dir: Optional directory for default-named output when ``destination``
                is omitted.
            manifest_path: Optional explicit ``.dfc`` manifest path.
            max_pending_chunks: Optional bound on concurrent in-flight chunks for
                parallel Zstandard compression.

        Returns:
            A :class:`CompressionResult` describing output paths, manifest, and stats.

        Raises:
            TypeError: If ``plan`` is not a :class:`CompressionPlan`.
            FileNotFoundError: If ``source`` does not exist.
            FileExistsError: If output or manifest exists and ``overwrite=False``.
            CodecUnavailableError: If the requested codec backend is not installed.
            CompressionError: If streaming compression fails.
            ValueError: If paths collide with the source or parameters are invalid.
        """
        if not isinstance(plan, CompressionPlan):
            raise TypeError(f"Expected CompressionPlan, got {type(plan).__name__}")

        adapter: BaseCompressor = get_compressor(plan.codec)
        if isinstance(adapter, ZstdCompressor):
            adapter.validate_zstd_params(
                level=plan.level,
                chunk_size=plan.chunk_size,
                dict_id=plan.dict_id,
                dict_path=dict_path,
            )
        else:
            if dict_path is not None:
                raise CompressionError(
                    f"Dictionary compression is only supported for 'zstd', not '{plan.codec}'"
                )
            adapter.validate_params(
                level=plan.level,
                chunk_size=plan.chunk_size,
                dict_id=plan.dict_id,
            )
        if not adapter.is_available():
            raise CodecUnavailableError(
                f"Codec '{plan.codec}' is not available in the current environment"
            )
        if isinstance(adapter, ZstdCompressor) and dict_path is not None:
            # Validate dictionary existence, format, and ID mismatch before allocating temps.
            from dfc.dictionary_trainer import load_dictionary

            load_dictionary(dict_path, expected_dict_id=plan.dict_id)

        paths = resolve_output_paths(
            source,
            plan.codec,
            destination=destination,
            output_dir=output_dir,
            manifest_path=manifest_path,
            overwrite=overwrite,
        )

        output_existed = paths.output.exists()
        started_at = utc_timestamp_iso()
        perf_start = time.perf_counter()

        with atomic_output_pair(paths.output, paths.manifest) as (payload_tmp, manifest_tmp):
            with paths.source.open("rb") as src_handle, payload_tmp.open("wb") as dst_handle:
                if isinstance(adapter, ZstdCompressor) and plan.threads > 1:
                    stats = adapter.compress_parallel(
                        src_handle,
                        dst_handle,
                        level=plan.level,
                        chunk_size=plan.chunk_size,
                        threads=plan.threads,
                        dict_id=plan.dict_id,
                        dict_path=dict_path,
                        max_pending_chunks=max_pending_chunks,
                    )
                elif isinstance(adapter, ZstdCompressor):
                    stats = adapter.compress_stream(
                        src_handle,
                        dst_handle,
                        level=plan.level,
                        chunk_size=plan.chunk_size,
                        dict_id=plan.dict_id,
                        dict_path=dict_path,
                    )
                else:
                    stats = adapter.compress_stream(
                        src_handle,
                        dst_handle,
                        level=plan.level,
                        chunk_size=plan.chunk_size,
                        dict_id=plan.dict_id,
                    )
                fsync_handle(dst_handle)

            duration_ms = (time.perf_counter() - perf_start) * 1000.0
            finished_at = utc_timestamp_iso()

            manifest = build_manifest(
                source_path=paths.source,
                output_path=paths.output,
                plan=plan,
                stats=stats,
                started_at=started_at,
                finished_at=finished_at,
                duration_ms=duration_ms,
            )
            write_manifest_to_temp(manifest, manifest_tmp)

            # Commit payload and manifest; on overwrite, move the existing payload to
            # a sibling backup so manifest failure restores exact prior consistency.
            backup_path: Path | None = None
            if output_existed:
                backup_path = create_temp_path(paths.output)
                try:
                    os.replace(paths.output, backup_path)
                except BaseException:
                    safe_unlink(backup_path)
                    raise

            try:
                os.replace(payload_tmp, paths.output)
            except BaseException:
                if backup_path is not None:
                    os.replace(backup_path, paths.output)
                raise

            try:
                os.replace(manifest_tmp, paths.manifest)
            except BaseException:
                if backup_path is not None:
                    os.replace(backup_path, paths.output)
                else:
                    safe_unlink(paths.output)
                raise
            else:
                safe_unlink(backup_path)

        return CompressionResult(
            source_path=paths.source,
            output_path=paths.output,
            manifest_path=paths.manifest,
            manifest=manifest,
            stats=stats,
        )


def compress_file(
    source: str | os.PathLike[str],
    plan: CompressionPlan,
    destination: str | os.PathLike[str] | None = None,
    *,
    overwrite: bool = False,
    output_dir: str | os.PathLike[str] | None = None,
    manifest_path: str | os.PathLike[str] | None = None,
    max_pending_chunks: int | None = None,
    dict_path: str | os.PathLike[str] | None = None,
) -> CompressionResult:
    """Convenience wrapper around :class:`Compressor.compress`."""
    return Compressor().compress(
        source,
        plan,
        destination=destination,
        overwrite=overwrite,
        output_dir=output_dir,
        manifest_path=manifest_path,
        max_pending_chunks=max_pending_chunks,
        dict_path=dict_path,
    )
