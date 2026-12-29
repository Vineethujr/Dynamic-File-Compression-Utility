"""Safe output path resolution and atomic temporary-file writing."""

from __future__ import annotations

import os
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

DEFAULT_EXTENSIONS: dict[str, str] = {
    "gzip": ".gz",
    "bz2": ".bz2",
    "lzma": ".xz",
    "zstd": ".zst",
    "brotli": ".br",
    "store": ".dfcstore",
}


@dataclass(frozen=True, slots=True)
class OutputPaths:
    """Validated destination and sidecar manifest paths for a compression run."""

    source: Path
    output: Path
    manifest: Path


def _paths_refer_to_same_file(first: Path, second: Path) -> bool:
    """Check whether two paths resolve to the same file, handling symlinks and case."""
    try:
        if first.exists() and second.exists():
            return os.path.samefile(first, second)
    except OSError:
        pass
    return first.resolve(strict=False) == second.resolve(strict=False)


def resolve_output_paths(
    source: str | os.PathLike[str],
    codec: str,
    destination: str | os.PathLike[str] | None = None,
    *,
    output_dir: str | os.PathLike[str] | None = None,
    manifest_path: str | os.PathLike[str] | None = None,
    overwrite: bool = False,
) -> OutputPaths:
    """Compute and validate safe output and ``.dfc`` manifest paths.

    Guarantees that neither the output payload nor the manifest can overwrite
    the source file, and rejects existing destination files unless ``overwrite=True``.
    """
    source_path = Path(source)
    if not source_path.exists():
        raise FileNotFoundError(f"Source file does not exist: {source_path}")
    if source_path.is_dir():
        raise IsADirectoryError(f"Source path is a directory, expected a file: {source_path}")

    if destination is not None:
        out_path = Path(destination)
    else:
        ext = DEFAULT_EXTENSIONS.get(codec, ".dfcbin")
        parent = Path(output_dir) if output_dir is not None else source_path.parent
        out_path = parent / f"{source_path.name}{ext}"

    mf_path = Path(manifest_path) if manifest_path is not None else Path(f"{out_path}.dfc")

    if _paths_refer_to_same_file(source_path, out_path):
        raise ValueError(f"Refusing to overwrite source file: {out_path}")
    if _paths_refer_to_same_file(source_path, mf_path):
        raise ValueError(f"Manifest path must not point to source file: {mf_path}")
    if _paths_refer_to_same_file(out_path, mf_path):
        raise ValueError(f"Manifest path must differ from output path: {mf_path}")

    if out_path.exists() and out_path.is_dir():
        raise IsADirectoryError(f"Output path is a directory: {out_path}")
    if mf_path.exists() and mf_path.is_dir():
        raise IsADirectoryError(f"Manifest path is a directory: {mf_path}")

    if not overwrite:
        if out_path.exists():
            raise FileExistsError(
                f"Destination already exists: {out_path} (pass overwrite=True to replace)"
            )
        if mf_path.exists():
            raise FileExistsError(
                f"Manifest already exists: {mf_path} (pass overwrite=True to replace)"
            )

    return OutputPaths(source=source_path, output=out_path, manifest=mf_path)


def safe_unlink(path: Path | None) -> None:
    """Remove a temporary file without masking an active exception."""
    if path is None:
        return
    try:
        path.unlink(missing_ok=True)
    except OSError:
        pass


def create_temp_path(target: Path) -> Path:
    """Create a unique temporary file alongside ``target`` for atomic replacement."""
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, raw_name = tempfile.mkstemp(
        prefix=f".{target.name}.",
        suffix=".tmp",
        dir=str(target.parent),
    )
    os.close(fd)
    return Path(raw_name)


def fsync_handle(handle: BinaryIO) -> None:
    """Flush Python buffers and request OS sync to disk (best effort)."""
    handle.flush()
    try:
        os.fsync(handle.fileno())
    except OSError:
        pass


@contextmanager
def atomic_output_pair(
    output_path: Path,
    manifest_path: Path,
) -> Iterator[tuple[Path, Path]]:
    """Allocate sibling temporary paths for payload and manifest and clean up on error.

    The caller writes both temporary files, then calls ``os.replace`` to commit them.
    If any exception escapes the ``with`` block, both temp files are removed cleanly.
    """
    payload_tmp: Path | None = None
    manifest_tmp: Path | None = None
    try:
        payload_tmp = create_temp_path(output_path)
        manifest_tmp = create_temp_path(manifest_path)
        yield payload_tmp, manifest_tmp
    except BaseException:
        safe_unlink(payload_tmp)
        safe_unlink(manifest_tmp)
        raise


def atomic_write_bytes(target: Path, data: bytes) -> None:
    """Write ``data`` to a sibling temp file and atomically replace ``target``."""
    tmp_path = create_temp_path(target)
    try:
        with tmp_path.open("wb") as handle:
            handle.write(data)
            fsync_handle(handle)
        os.replace(tmp_path, target)
    except BaseException:
        safe_unlink(tmp_path)
        raise
