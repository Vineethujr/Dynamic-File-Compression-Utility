"""Cross-platform command-line interface for the Dynamic File Compression Utility (DFC)."""

from __future__ import annotations

import argparse
import sys
import time
from collections.abc import Sequence
from pathlib import Path

from dfc.archive import ArchiveError, DEFAULT_ARCHIVE_LEVEL, compress_folder
from dfc.compressor import compress_file
from dfc.compressors.base import CodecUnavailableError, CompressionError
from dfc.decompressor import decompress_file
from dfc.decompressors.base import DecompressionError
from dfc.detector import detect_file
from dfc.dictionary_trainer import (
    DictionaryError,
    DictionaryTrainingError,
    load_dictionary,
    train_dictionary,
)
from dfc.manifest import ManifestValidationError
from dfc.output_manager import DEFAULT_EXTENSIONS
from dfc.strategy import select_strategy
from dfc.verifier import verify_file

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_USAGE = 2
EXIT_VERIFY_FAIL = 3

CLI_MODES: tuple[str, ...] = ("auto", "fast", "balanced", "max")
_GENERATED_SUFFIXES: frozenset[str] = frozenset(
    {ext.lower() for ext in DEFAULT_EXTENSIONS.values()} | {".dfc", ".dict"}
)


def _format_bytes(size: int) -> str:
    """Format a byte count cleanly for terminal display."""
    if size < 1024:
        return f"{size} B"
    value = float(size)
    for unit in ("KB", "MB", "GB", "TB"):
        value /= 1024.0
        if value < 1024.0 or unit == "TB":
            if value >= 100:
                return f"{value:.0f} {unit}"
            return f"{value:.2f} {unit}"
    return f"{size} B"


def _format_ratio(original_size: int, compressed_size: int) -> str:
    """Return compressed/original ratio string safely without division by zero."""
    if original_size <= 0:
        return "0.000"
    return f"{compressed_size / original_size:.3f}"


def _is_generated_artifact(path: Path) -> bool:
    """Skip generated manifests, dictionaries, and previously compressed DFC outputs."""
    suffix = path.suffix.lower()
    if suffix in _GENERATED_SUFFIXES:
        return True
    if Path(f"{path}.dfc").exists():
        return True
    return False


def _collect_folder_files(folder: Path, *, recursive: bool) -> list[Path]:
    """Snapshot regular compressible files deterministically before processing."""
    iterator = folder.rglob("*") if recursive else folder.iterdir()
    files: list[Path] = []
    for entry in sorted(iterator, key=lambda p: str(p)):
        if not entry.is_file():
            continue
        if _is_generated_artifact(entry):
            continue
        files.append(entry)
    return files


def _compress_single_file(
    source: Path,
    *,
    mode: str,
    codec: str | None,
    level: int | None,
    chunk_size: int | None,
    threads: int | None,
    dict_path: Path | None,
    resolved_dict_id: str | None,
    destination: Path | None,
    output_dir: Path | None,
    overwrite: bool,
) -> None:
    """Compress one file using existing Detector -> Strategy -> Compressor APIs."""
    start = time.perf_counter()
    detection = detect_file(source)
    plan = select_strategy(
        detection,
        mode=mode,
        codec=codec,
        level=level,
        chunk_size=chunk_size,
        threads=threads,
        dict_id=resolved_dict_id,
    )
    result = compress_file(
        source,
        plan,
        destination=destination,
        output_dir=output_dir,
        overwrite=overwrite,
        dict_path=dict_path,
    )
    elapsed = time.perf_counter() - start

    print(f"OK {source.name}")
    print(f"  Output: {result.output_path.name}")
    print(f"  Codec: {result.manifest.codec}")
    print(f"  Level: {result.manifest.level}")
    print(f"  Original: {_format_bytes(result.stats.original_size)}")
    print(f"  Compressed: {_format_bytes(result.stats.compressed_size)}")
    print(f"  Ratio: {_format_ratio(result.stats.original_size, result.stats.compressed_size)}")
    print(f"  Time: {elapsed:.2f}s")


def _cmd_compress(args: argparse.Namespace) -> int:
    target = Path(args.path)
    if not target.exists():
        print(f"ERROR: Input path does not exist: {target}", file=sys.stderr)
        return EXIT_ERROR

    dict_path = Path(args.dict) if args.dict else None
    resolved_dict_id: str | None = None
    if dict_path is not None:
        try:
            loaded = load_dictionary(dict_path)
        except (FileNotFoundError, IsADirectoryError, CodecUnavailableError, DictionaryError, OSError) as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return EXIT_ERROR
        resolved_dict_id = str(loaded.dict_id)

    destination = Path(args.output) if args.output else None
    output_dir = Path(args.output_dir) if args.output_dir else None

    if target.is_file():
        if destination is not None and output_dir is not None:
            print("ERROR: Specify either --output or --output-dir, not both", file=sys.stderr)
            return EXIT_USAGE
        try:
            _compress_single_file(
                target,
                mode=args.mode,
                codec=args.codec,
                level=args.level,
                chunk_size=args.chunk_size,
                threads=args.threads,
                dict_path=dict_path,
                resolved_dict_id=resolved_dict_id,
                destination=destination,
                output_dir=output_dir,
                overwrite=args.overwrite,
            )
            return EXIT_OK
        except (
            FileNotFoundError,
            FileExistsError,
            IsADirectoryError,
            PermissionError,
            CodecUnavailableError,
            DictionaryError,
            CompressionError,
            ValueError,
            OSError,
        ) as exc:
            print(f"FAIL {target.name}: {exc}", file=sys.stderr)
            return EXIT_ERROR

    if not target.is_dir():
        print(f"ERROR: Unsupported input path type: {target}", file=sys.stderr)
        return EXIT_ERROR

    if destination is not None:
        print("ERROR: --output cannot be used when compressing a directory (use --output-dir)", file=sys.stderr)
        return EXIT_USAGE

    files = _collect_folder_files(target, recursive=args.recursive)
    if not files:
        print(f"No compressible files found in: {target}")
        return EXIT_OK

    succeeded = 0
    failed = 0
    failures: list[tuple[Path, str]] = []
    batch_start = time.perf_counter()

    for file_path in files:
        per_file_out_dir: Path | None = None
        if output_dir is not None:
            rel_parent = file_path.relative_to(target).parent
            per_file_out_dir = output_dir / rel_parent

        try:
            _compress_single_file(
                file_path,
                mode=args.mode,
                codec=args.codec,
                level=args.level,
                chunk_size=args.chunk_size,
                threads=args.threads,
                dict_path=dict_path,
                resolved_dict_id=resolved_dict_id,
                destination=None,
                output_dir=per_file_out_dir,
                overwrite=args.overwrite,
            )
            succeeded += 1
        except (
            FileNotFoundError,
            FileExistsError,
            IsADirectoryError,
            PermissionError,
            CodecUnavailableError,
            DictionaryError,
            CompressionError,
            ValueError,
            OSError,
        ) as exc:
            failed += 1
            failures.append((file_path, str(exc)))
            print(f"FAIL {file_path.name}: {exc}", file=sys.stderr)

    batch_elapsed = time.perf_counter() - batch_start
    print(f"Summary: {succeeded} succeeded, {failed} failed, {len(files)} total ({batch_elapsed:.2f}s)")
    if failures:
        print("Failed files:", file=sys.stderr)
        for path, reason in failures:
            print(f"  - {path}: {reason}", file=sys.stderr)
        return EXIT_ERROR
    return EXIT_OK


def _cmd_decompress(args: argparse.Namespace) -> int:
    source = Path(args.path)
    if not source.exists():
        print(f"ERROR: Input file does not exist: {source}", file=sys.stderr)
        return EXIT_ERROR

    destination = Path(args.output) if args.output else None
    dict_path = Path(args.dict) if args.dict else None

    start = time.perf_counter()
    try:
        result = decompress_file(
            source,
            destination=destination,
            codec=args.codec,
            dict_path=dict_path,
            overwrite=args.overwrite,
        )
    except (
        FileNotFoundError,
        FileExistsError,
        IsADirectoryError,
        PermissionError,
        CodecUnavailableError,
        DictionaryError,
        ManifestValidationError,
        DecompressionError,
        ValueError,
        OSError,
    ) as exc:
        print(f"FAIL {source.name}: {exc}", file=sys.stderr)
        return EXIT_ERROR

    elapsed = time.perf_counter() - start
    print(f"OK {result.output_path}")
    print(f"  Codec: {result.codec}")
    print(f"  Source: {_format_bytes(result.source_size)}")
    print(f"  Restored: {_format_bytes(result.restored_size)}")
    if result.dictionary_used:
        print(f"  Dictionary ID: {result.dict_id}")
    print(f"  Time: {elapsed:.2f}s")
    return EXIT_OK


def _cmd_verify(args: argparse.Namespace) -> int:
    manifest_path = Path(args.manifest)
    compressed_path = Path(args.compressed) if args.compressed else None
    dict_path = Path(args.dict) if args.dict else None

    start = time.perf_counter()
    result = verify_file(
        manifest_path,
        compressed_path=compressed_path,
        dict_path=dict_path,
    )
    elapsed = time.perf_counter() - start

    status = "VERIFIED" if result.success else "FAILED"
    print(f"{status} {manifest_path.name}")
    if result.codec is not None:
        print(f"  Codec: {result.codec}")
    if result.original_size is not None:
        print(f"  Original size: {_format_bytes(result.original_size)}")
    if result.restored_size is not None:
        print(f"  Restored size: {_format_bytes(result.restored_size)}")
    if result.expected_compressed_size is not None:
        comp_status = "OK" if result.compressed_size_match else "MISMATCH"
        actual_text = (
            _format_bytes(result.actual_compressed_size)
            if result.actual_compressed_size is not None
            else "unavailable"
        )
        print(
            f"  Compressed size: {comp_status} "
            f"(expected {_format_bytes(result.expected_compressed_size)}, got {actual_text})"
        )
    if result.expected_sha256 is not None:
        sha_status = "OK" if result.checksum_match else "MISMATCH"
        print(f"  SHA-256: {sha_status}")
    if result.dictionary_used:
        print("  Dictionary: used")
    print(f"  Time: {elapsed:.2f}s")

    if not result.success:
        for error in result.errors:
            print(f"  ERROR: {error}", file=sys.stderr)
        return EXIT_VERIFY_FAIL
    return EXIT_OK


def _cmd_train_dict(args: argparse.Namespace) -> int:
    inputs: str | list[str]
    if args.glob:
        if args.paths:
            print("ERROR: Use either --glob or positional input paths, not both", file=sys.stderr)
            return EXIT_USAGE
        inputs = args.glob
    elif args.paths:
        inputs = list(args.paths)
    else:
        print("ERROR: Provide --glob PATTERN or one or more input paths", file=sys.stderr)
        return EXIT_USAGE

    output_path = Path(args.output) if args.output else None
    start = time.perf_counter()
    try:
        trained = train_dictionary(
            inputs,
            dict_size=args.size,
            sample_size=args.sample_size,
            max_samples=args.max_samples,
            output_path=output_path,
            overwrite=args.overwrite,
        )
    except (
        FileNotFoundError,
        FileExistsError,
        IsADirectoryError,
        PermissionError,
        CodecUnavailableError,
        DictionaryTrainingError,
        DictionaryError,
        ValueError,
        OSError,
    ) as exc:
        print(f"FAIL train-dict: {exc}", file=sys.stderr)
        return EXIT_ERROR

    elapsed = time.perf_counter() - start
    meta = trained.metadata
    print("OK dictionary trained")
    print(f"  Output: {meta.path if meta.path is not None else '(in-memory only)'}")
    print(f"  Dictionary ID: {trained.dict_id}")
    print(f"  Dictionary size: {_format_bytes(meta.dict_size)} ({meta.dict_size} B)")
    print(f"  Source files: {meta.source_file_count}")
    print(f"  Samples used: {meta.sample_count}")
    print(f"  Time: {elapsed:.2f}s")
    return EXIT_OK


def _cmd_compress_folder(args: argparse.Namespace) -> int:
    source_dir = Path(args.folder)
    if not source_dir.exists():
        print(f"ERROR: Source directory does not exist: {source_dir}", file=sys.stderr)
        return EXIT_ERROR
    if not source_dir.is_dir():
        print(f"ERROR: Source path is not a directory: {source_dir}", file=sys.stderr)
        return EXIT_ERROR

    dst = Path(args.output) if args.output else None
    start = time.perf_counter()
    try:
        result = compress_folder(
            source_dir,
            dst=dst,
            level=args.level,
            overwrite=args.overwrite,
        )
    except (
        FileNotFoundError,
        FileExistsError,
        IsADirectoryError,
        NotADirectoryError,
        PermissionError,
        CodecUnavailableError,
        ArchiveError,
        CompressionError,
        ValueError,
        OSError,
    ) as exc:
        print(f"FAIL compress-folder {source_dir.name}: {exc}", file=sys.stderr)
        return EXIT_ERROR

    elapsed = time.perf_counter() - start
    meta = result.metadata
    print(f"OK {source_dir}")
    print(f"  Archive: {result.archive_path}")
    print(f"  Level: {meta.level}")
    print(f"  Files: {meta.file_count} | Directories: {meta.directory_count}")
    print(f"  Original: {_format_bytes(meta.uncompressed_file_bytes)}")
    print(f"  Compressed: {_format_bytes(meta.compressed_size)}")
    print(f"  Ratio: {_format_ratio(meta.uncompressed_file_bytes, meta.compressed_size)}")
    if meta.symlinks_skipped:
        print(f"  Symlinks skipped: {meta.symlinks_skipped}")
    print(f"  Time: {elapsed:.2f}s")
    return EXIT_OK


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level ``argparse`` parser for the DFC CLI."""
    parser = argparse.ArgumentParser(
        prog="dfc",
        description="Dynamic File Compression Utility (DFC) - content-aware lossless compression.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")

    # compress
    p_compress = subparsers.add_parser(
        "compress",
        help="Compress a file or directory using DFC strategy selection.",
    )
    p_compress.add_argument("path", help="Input file or directory to compress.")
    p_compress.add_argument(
        "--mode",
        choices=CLI_MODES,
        default="auto",
        help="Compression mode (default: auto).",
    )
    p_compress.add_argument(
        "--recursive",
        action="store_true",
        help="Recursively process nested directories when path is a directory.",
    )
    p_compress.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow overwriting existing output or manifest files.",
    )
    p_compress.add_argument(
        "--output",
        help="Explicit output file path (single-file compression only).",
    )
    p_compress.add_argument(
        "--output-dir",
        help="Directory for generated output files.",
    )
    p_compress.add_argument(
        "--codec",
        help="Explicit codec override (gzip, bz2, lzma, zstd, brotli, store).",
    )
    p_compress.add_argument(
        "--level",
        type=int,
        help="Explicit codec-specific compression level override.",
    )
    p_compress.add_argument(
        "--chunk-size",
        type=int,
        help="Explicit streaming chunk size in bytes.",
    )
    p_compress.add_argument(
        "--threads",
        type=int,
        help="Explicit worker thread count.",
    )
    p_compress.add_argument(
        "--dict",
        help="Path to a trained Zstandard .dict file for dictionary-backed compression.",
    )
    p_compress.set_defaults(handler=_cmd_compress)

    # decompress
    p_decompress = subparsers.add_parser(
        "decompress",
        help="Decompress or restore a DFC-compressed or stored file.",
    )
    p_decompress.add_argument("path", help="Compressed or stored input file.")
    p_decompress.add_argument(
        "--output",
        help="Explicit restored destination file path.",
    )
    p_decompress.add_argument(
        "--codec",
        help="Explicit codec override (defaults to sidecar manifest or extension).",
    )
    p_decompress.add_argument(
        "--dict",
        help="Path to a trained Zstandard .dict file if required.",
    )
    p_decompress.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow overwriting an existing restored destination file.",
    )
    p_decompress.set_defaults(handler=_cmd_decompress)

    # verify
    p_verify = subparsers.add_parser(
        "verify",
        help="Verify a compressed or stored output against its .dfc manifest.",
    )
    p_verify.add_argument("manifest", help="Path to the .dfc manifest file.")
    p_verify.add_argument(
        "--compressed",
        help="Explicit compressed or stored payload path (defaults to manifest output_filename).",
    )
    p_verify.add_argument(
        "--dict",
        help="Path to the trained Zstandard .dict file if required.",
    )
    p_verify.set_defaults(handler=_cmd_verify)

    # train-dict
    p_train = subparsers.add_parser(
        "train-dict",
        help="Train an optional Zstandard dictionary from a text corpus.",
    )
    p_train.add_argument(
        "paths",
        nargs="*",
        help="Input corpus files or glob patterns (alternative to --glob).",
    )
    p_train.add_argument(
        "--glob",
        help="Glob pattern matching training corpus files (e.g. 'samples/*.log').",
    )
    p_train.add_argument(
        "--size",
        type=int,
        default=112 * 1024,
        help="Target dictionary size in bytes (default: 114688).",
    )
    p_train.add_argument(
        "--sample-size",
        type=int,
        default=4096,
        help="Maximum bytes sampled per chunk (default: 4096).",
    )
    p_train.add_argument(
        "--max-samples",
        type=int,
        default=1000,
        help="Maximum total samples collected (default: 1000).",
    )
    p_train.add_argument(
        "--output",
        help="Output .dict file path.",
    )
    p_train.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow overwriting an existing .dict output file.",
    )
    p_train.set_defaults(handler=_cmd_train_dict)

    # compress-folder
    p_archive = subparsers.add_parser(
        "compress-folder",
        help="Archive a directory into a streaming .tar.zst file.",
    )
    p_archive.add_argument("folder", help="Source directory to archive.")
    p_archive.add_argument(
        "--output",
        help="Destination .tar.zst archive path (defaults to <folder>.tar.zst).",
    )
    p_archive.add_argument(
        "--level",
        type=int,
        default=DEFAULT_ARCHIVE_LEVEL,
        help=f"Zstandard compression level (default: {DEFAULT_ARCHIVE_LEVEL}).",
    )
    p_archive.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow overwriting an existing archive or manifest.",
    )
    p_archive.set_defaults(handler=_cmd_compress_folder)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for the DFC command-line interface."""
    parser = build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        code = exc.code
        return code if isinstance(code, int) else EXIT_USAGE

    return int(args.handler(args))


if __name__ == "__main__":
    raise SystemExit(main())
