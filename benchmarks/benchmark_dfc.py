"""Reproducible performance and compression-ratio benchmark runner for DFC."""

from __future__ import annotations

import argparse
import csv
import importlib.metadata
import json
import os
import platform
import shutil
import statistics
import sys
import tempfile
import time
import tracemalloc
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Ensure repo root is importable when invoked as `python benchmarks/benchmark_dfc.py`.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from benchmarks.generate_datasets import DEFAULT_SEED, generate_datasets
from dfc.archive import _HashingNullSink, compress_folder
from dfc.compressor import compress_file
from dfc.decompressor import decompress_file
from dfc.decompressors.zstd_decompressor import ZstdDecompressor
from dfc.strategies.codec_selector import CODEC_SPECS, detect_available_codecs
from dfc.strategies.level_selector import validate_level
from dfc.strategy import CompressionPlan

DEFAULT_LEVELS: dict[str, tuple[int, ...]] = {
    "store": (0,),
    "gzip": (1, 6, 9),
    "bz2": (1, 6, 9),
    "lzma": (1, 6),
    "zstd": (1, 3, 6, 12),
    "brotli": (1, 4, 9),
}


def _safe_ratio(original_size: int, compressed_size: int) -> float:
    if original_size <= 0:
        return 0.0
    return compressed_size / original_size


def _safe_mb_s(byte_count: int, seconds: float) -> float:
    if seconds <= 0.0 or byte_count <= 0:
        return 0.0
    return (byte_count / (1024 * 1024)) / seconds


def _package_version(dist_name: str) -> str | None:
    try:
        return importlib.metadata.version(dist_name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _collect_environment() -> dict[str, Any]:
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "python_version": platform.python_version(),
        "os": platform.system(),
        "os_release": platform.release(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor() or "unknown",
        "cpu_count": os.cpu_count(),
        "optional_codecs": {
            "zstandard": _package_version("zstandard"),
            "brotli": _package_version("brotli"),
        },
        "memory_metric": "tracemalloc_python_peak_bytes (excludes native C allocator RSS)",
    }


def _parse_level_overrides(raw: str | None) -> dict[str, tuple[int, ...]]:
    """Parse optional CLI override like ``gzip:1,6;zstd:3,9``."""
    levels = dict(DEFAULT_LEVELS)
    if not raw:
        return levels
    for part in raw.split(";"):
        part = part.strip()
        if not part:
            continue
        codec, vals = part.split(":", 1)
        codec = codec.strip().lower()
        if codec not in CODEC_SPECS:
            raise ValueError(f"Unknown codec in --levels: {codec!r}")
        parsed = tuple(validate_level(codec, int(v.strip())) for v in vals.split(",") if v.strip())
        if not parsed:
            raise ValueError(f"No levels specified for codec {codec!r}")
        levels[codec] = parsed
    return levels


def _benchmark_single_file(
    src: Path,
    dataset_name: str,
    codec: str,
    level: int,
    *,
    warmup: int,
    repeats: int,
    work_dir: Path,
) -> dict[str, Any]:
    original_size = src.stat().st_size
    plan = CompressionPlan(
        codec=codec,
        level=level,
        chunk_size=64 * 1024,
        threads=1,
        store=(codec == "store"),
        dict_id=None,
        mode="balanced",
        reason="benchmark",
        confidence=1.0,
    )

    comp_path = work_dir / f"{dataset_name}.{codec}.l{level}.out"
    dec_path = work_dir / f"{dataset_name}.{codec}.l{level}.restored"

    # Warm-up iterations (excluded from reported timings).
    for _ in range(warmup):
        compress_file(src, plan, destination=comp_path, overwrite=True)
        decompress_file(comp_path, destination=dec_path, overwrite=True)

    comp_times: list[float] = []
    dec_times: list[float] = []
    peak_py_comp_bytes = 0
    peak_py_dec_bytes = 0
    compressed_size = 0

    for _ in range(repeats):
        tracemalloc.start()
        t0 = time.perf_counter()
        comp_res = compress_file(src, plan, destination=comp_path, overwrite=True)
        t1 = time.perf_counter()
        _, comp_peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        comp_times.append(t1 - t0)
        peak_py_comp_bytes = max(peak_py_comp_bytes, comp_peak)
        compressed_size = comp_res.stats.compressed_size

        tracemalloc.start()
        t2 = time.perf_counter()
        decompress_file(comp_path, destination=dec_path, overwrite=True)
        t3 = time.perf_counter()
        _, dec_peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        dec_times.append(t3 - t2)
        peak_py_dec_bytes = max(peak_py_dec_bytes, dec_peak)

    comp_mean = statistics.fmean(comp_times)
    comp_median = statistics.median(comp_times)
    dec_mean = statistics.fmean(dec_times)
    dec_median = statistics.median(dec_times)

    # Remove scratch files after recording metrics.
    comp_path.unlink(missing_ok=True)
    Path(f"{comp_path}.dfc").unlink(missing_ok=True)
    dec_path.unlink(missing_ok=True)

    return {
        "dataset": dataset_name,
        "codec": codec,
        "level": level,
        "original_size": original_size,
        "compressed_size": compressed_size,
        "compression_ratio": round(_safe_ratio(original_size, compressed_size), 4),
        "compress_time_mean_s": round(comp_mean, 6),
        "compress_time_median_s": round(comp_median, 6),
        "decompress_time_mean_s": round(dec_mean, 6),
        "decompress_time_median_s": round(dec_median, 6),
        "compress_mb_s": round(_safe_mb_s(original_size, comp_median), 2),
        "decompress_mb_s": round(_safe_mb_s(original_size, dec_median), 2),
        "python_peak_alloc_compress_kb": round(peak_py_comp_bytes / 1024.0, 2),
        "python_peak_alloc_decompress_kb": round(peak_py_dec_bytes / 1024.0, 2),
        "repeats": repeats,
    }


def _benchmark_archive_vs_individual(
    small_dir: Path,
    *,
    available_codecs: frozenset[str],
    level: int,
    repeats: int,
    work_dir: Path,
) -> dict[str, Any]:
    files = sorted(p for p in small_dir.iterdir() if p.is_file())
    total_original = sum(p.stat().st_size for p in files)
    codec = "zstd" if "zstd" in available_codecs else "gzip"

    # Individual file compression
    ind_dir = work_dir / "individual"
    ind_times: list[float] = []
    ind_dec_times: list[float] = []
    ind_compressed_total = 0

    for _ in range(repeats):
        if ind_dir.exists():
            shutil.rmtree(ind_dir)
        ind_dir.mkdir(parents=True, exist_ok=True)
        plan = CompressionPlan(
            codec=codec,
            level=level,
            chunk_size=64 * 1024,
            threads=1,
            store=False,
            dict_id=None,
            mode="balanced",
            reason="benchmark individual",
            confidence=1.0,
        )
        t0 = time.perf_counter()
        comp_outputs: list[Path] = []
        ind_compressed_total = 0
        for src in files:
            res = compress_file(src, plan, output_dir=ind_dir, overwrite=True)
            comp_outputs.append(res.output_path)
            ind_compressed_total += res.stats.compressed_size
        ind_times.append(time.perf_counter() - t0)

        t1 = time.perf_counter()
        for cp in comp_outputs:
            decompress_file(cp, destination=ind_dir / f"{cp.name}.restored", overwrite=True)
        ind_dec_times.append(time.perf_counter() - t1)

    result: dict[str, Any] = {
        "file_count": len(files),
        "total_original_bytes": total_original,
        "individual": {
            "codec": codec,
            "level": level,
            "total_compressed_bytes": ind_compressed_total,
            "compression_ratio": round(_safe_ratio(total_original, ind_compressed_total), 4),
            "compress_time_median_s": round(statistics.median(ind_times), 6),
            "decompress_time_median_s": round(statistics.median(ind_dec_times), 6),
        },
        "archive_tar_zst": None,
    }

    if "zstd" in available_codecs:
        arc_path = work_dir / "many_small.tar.zst"
        arc_times: list[float] = []
        arc_dec_times: list[float] = []
        arc_compressed_size = 0

        for _ in range(repeats):
            t0 = time.perf_counter()
            arc_res = compress_folder(small_dir, dst=arc_path, level=level, overwrite=True)
            arc_times.append(time.perf_counter() - t0)
            arc_compressed_size = arc_res.metadata.compressed_size

            t1 = time.perf_counter()
            with arc_path.open("rb") as raw_in:
                ZstdDecompressor().decompress_stream(raw_in, _HashingNullSink())  # type: ignore[arg-type]
            arc_dec_times.append(time.perf_counter() - t1)

        result["archive_tar_zst"] = {
            "codec": "zstd",
            "level": level,
            "total_compressed_bytes": arc_compressed_size,
            "compression_ratio": round(_safe_ratio(total_original, arc_compressed_size), 4),
            "compress_time_median_s": round(statistics.median(arc_times), 6),
            "decompress_time_median_s": round(statistics.median(arc_dec_times), 6),
        }

    return result


def _write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _print_summary(rows: list[dict[str, Any]], archive_cmp: dict[str, Any] | None) -> None:
    print("\n=== Codec Benchmark Results ===")
    header = (
        f"{'Dataset':14s} {'Codec':7s} {'Lvl':>3s} {'Orig':>10s} {'Comp':>10s} "
        f"{'Ratio':>7s} {'C MB/s':>8s} {'D MB/s':>8s}"
    )
    print(header)
    print("-" * len(header))
    for r in rows:
        print(
            f"{r['dataset']:14s} {r['codec']:7s} {r['level']:>3d} "
            f"{r['original_size']:>10d} {r['compressed_size']:>10d} "
            f"{r['compression_ratio']:>7.4f} {r['compress_mb_s']:>8.2f} {r['decompress_mb_s']:>8.2f}"
        )

    if archive_cmp is not None:
        print("\n=== Archive vs Individual (many_small) ===")
        ind = archive_cmp["individual"]
        print(
            f"Files: {archive_cmp['file_count']} | Total original: {archive_cmp['total_original_bytes']} B"
        )
        print(
            f"  Individual ({ind['codec']} L{ind['level']}): {ind['total_compressed_bytes']} B "
            f"| ratio={ind['compression_ratio']:.4f} "
            f"| comp={ind['compress_time_median_s']:.4f}s | dec={ind['decompress_time_median_s']:.4f}s"
        )
        arc = archive_cmp["archive_tar_zst"]
        if arc is not None:
            print(
                f"  TAR+Zstd   ({arc['codec']} L{arc['level']}): {arc['total_compressed_bytes']} B "
                f"| ratio={arc['compression_ratio']:.4f} "
                f"| comp={arc['compress_time_median_s']:.4f}s | dec={arc['decompress_time_median_s']:.4f}s"
            )
        else:
            print("  TAR+Zstd: skipped (optional dependency 'zstandard' unavailable)")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run reproducible DFC performance benchmarks.")
    parser.add_argument(
        "--codecs",
        default="store,gzip,bz2,lzma,zstd,brotli",
        help="Comma-separated codecs to benchmark.",
    )
    parser.add_argument(
        "--levels",
        help="Optional per-codec level overrides (e.g. 'gzip:1,6;zstd:1,6,12').",
    )
    parser.add_argument(
        "--datasets",
        default="logs,csv,json,ndjson,random_binary,repeated_text,large_file",
        help="Comma-separated dataset names to benchmark.",
    )
    parser.add_argument("--base-size-kb", type=int, default=256)
    parser.add_argument("--large-size-kb", type=int, default=2048)
    parser.add_argument("--small-count", type=int, default=150)
    parser.add_argument("--small-bytes", type=int, default=2048)
    parser.add_argument("--archive-level", type=int, default=6)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--skip-archive",
        action="store_true",
        help="Skip the archive vs individual small-files comparison.",
    )
    parser.add_argument(
        "--output-dir",
        default=str(_REPO_ROOT / "benchmarks" / "results"),
        help="Directory where JSON and CSV benchmark results are saved.",
    )
    args = parser.parse_args(argv)

    available = detect_available_codecs()
    requested_codecs = [c.strip().lower() for c in args.codecs.split(",") if c.strip()]
    requested_datasets = [d.strip() for d in args.datasets.split(",") if d.strip()]
    level_map = _parse_level_overrides(args.levels)

    unavailable_codecs: list[str] = []
    active_codecs: list[str] = []
    for codec in requested_codecs:
        if codec not in CODEC_SPECS:
            raise ValueError(f"Unknown codec: {codec!r}")
        if codec not in available:
            unavailable_codecs.append(codec)
        else:
            active_codecs.append(codec)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    env_info = _collect_environment()
    rows: list[dict[str, Any]] = []
    archive_cmp: dict[str, Any] | None = None

    with tempfile.TemporaryDirectory(prefix="dfc-bench-") as tmp_root:
        tmp_path = Path(tmp_root)
        dataset_dir = tmp_path / "datasets"
        work_dir = tmp_path / "work"
        work_dir.mkdir(parents=True, exist_ok=True)

        datasets = generate_datasets(
            dataset_dir,
            base_size_bytes=args.base_size_kb * 1024,
            large_size_bytes=args.large_size_kb * 1024,
            small_file_count=args.small_count,
            small_file_bytes=args.small_bytes,
            seed=args.seed,
        )

        for ds_name in requested_datasets:
            if ds_name not in datasets:
                raise ValueError(f"Unknown dataset: {ds_name!r}")
            src = datasets[ds_name]
            if not src.is_file():
                continue
            for codec in active_codecs:
                for lvl in level_map[codec]:
                    rows.append(
                        _benchmark_single_file(
                            src,
                            ds_name,
                            codec,
                            lvl,
                            warmup=args.warmup,
                            repeats=args.repeats,
                            work_dir=work_dir,
                        )
                    )

        if not args.skip_archive:
            archive_cmp = _benchmark_archive_vs_individual(
                datasets["many_small"],
                available_codecs=available,
                level=args.archive_level,
                repeats=args.repeats,
                work_dir=work_dir,
            )

    payload = {
        "environment": env_info,
        "config": {
            "seed": args.seed,
            "base_size_kb": args.base_size_kb,
            "large_size_kb": args.large_size_kb,
            "small_count": args.small_count,
            "small_bytes": args.small_bytes,
            "warmup": args.warmup,
            "repeats": args.repeats,
            "active_codecs": active_codecs,
            "unavailable_codecs": unavailable_codecs,
        },
        "codec_results": rows,
        "archive_comparison": archive_cmp,
    }

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    json_path = out_dir / f"benchmark_{timestamp}.json"
    csv_path = out_dir / f"benchmark_{timestamp}.csv"
    json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    _write_csv(rows, csv_path)

    if unavailable_codecs:
        print(f"Unavailable optional codecs (skipped): {', '.join(unavailable_codecs)}")
    _print_summary(rows, archive_cmp)
    print(f"\nSaved JSON: {json_path}")
    print(f"Saved CSV:  {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
