"""Reproducible synthetic dataset generator for DFC benchmarks."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

DEFAULT_SEED = 42


def _write_sized_text(path: Path, lines_iter, target_bytes: int) -> int:
    """Write lines until ``path`` reaches at least ``target_bytes``."""
    written = 0
    with path.open("wb") as handle:
        for line in lines_iter:
            raw = line.encode("utf-8")
            handle.write(raw)
            written += len(raw)
            if written >= target_bytes:
                break
    return written


def _log_lines(rng: random.Random):
    services = ("auth", "billing", "ingest", "gateway", "search")
    levels = ("INFO", "INFO", "INFO", "WARN", "ERROR")
    i = 0
    while True:
        svc = rng.choice(services)
        lvl = rng.choice(levels)
        latency = rng.randint(5, 250)
        yield (
            f"2026-12-28T{i // 3600 % 24:02d}:{i // 60 % 60:02d}:{i % 60:02d}Z "
            f"{lvl} service={svc} host=node-{i % 8}.internal request_id=req-{i:07d} "
            f"route=/api/v1/{svc}/items/{i % 50} status=200 latency_ms={latency}\n"
        )
        i += 1


def _csv_lines(rng: random.Random):
    yield "id,timestamp,region,category,units,price_usd,status\n"
    regions = ("ap-south-1", "us-east-1", "eu-west-1", "ap-northeast-1")
    categories = ("compute", "storage", "network", "database")
    statuses = ("paid", "pending", "refunded")
    i = 1
    while True:
        yield (
            f"{i},2026-12-28T{i % 24:02d}:{i % 60:02d}:00Z,"
            f"{rng.choice(regions)},{rng.choice(categories)},"
            f"{rng.randint(1, 20)},{rng.uniform(5.0, 500.0):.2f},{rng.choice(statuses)}\n"
        )
        i += 1


def _ndjson_lines(rng: random.Random):
    events = ("page_view", "click", "add_to_cart", "checkout")
    browsers = ("chrome", "firefox", "safari", "edge")
    i = 0
    while True:
        record = {
            "ts": f"2026-12-28T{i // 3600 % 24:02d}:{i // 60 % 60:02d}:{i % 60:02d}Z",
            "seq": i,
            "event": rng.choice(events),
            "user_id": f"u-{rng.randint(1000, 1200)}",
            "browser": rng.choice(browsers),
            "duration_ms": rng.randint(10, 4000),
            "ok": True,
        }
        yield json.dumps(record) + "\n"
        i += 1


def generate_datasets(
    output_dir: str | Path,
    *,
    base_size_bytes: int = 512 * 1024,
    large_size_bytes: int = 4 * 1024 * 1024,
    small_file_count: int = 200,
    small_file_bytes: int = 2048,
    seed: int = DEFAULT_SEED,
) -> dict[str, Path]:
    """Generate reproducible benchmark datasets inside ``output_dir``.

    Never overwrites files outside ``output_dir``; caller should pass a dedicated
    temporary or benchmark directory.
    """
    if base_size_bytes <= 0 or large_size_bytes <= 0:
        raise ValueError("Dataset sizes must be positive integers")
    if small_file_count <= 0 or small_file_bytes <= 0:
        raise ValueError("Small-file count and size must be positive integers")

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    paths: dict[str, Path] = {}

    # 1. Logs
    logs_path = out / "logs.log"
    _write_sized_text(logs_path, _log_lines(rng), base_size_bytes)
    paths["logs"] = logs_path

    # 2. CSV
    csv_path = out / "data.csv"
    _write_sized_text(csv_path, _csv_lines(rng), base_size_bytes)
    paths["csv"] = csv_path

    # 3. JSON document
    json_path = out / "document.json"
    record_count = max(50, base_size_bytes // 180)
    doc = {
        "schema": "dfc.benchmark.json",
        "seed": seed,
        "records": [
            {
                "id": i,
                "service": f"svc-{i % 5}",
                "region": ("ap-south-1", "us-east-1", "eu-west-1")[i % 3],
                "active": (i % 2 == 0),
                "score": round(rng.uniform(0.0, 100.0), 3),
            }
            for i in range(record_count)
        ],
    }
    json_path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    paths["json"] = json_path

    # 4. NDJSON
    ndjson_path = out / "records.ndjson"
    _write_sized_text(ndjson_path, _ndjson_lines(rng), base_size_bytes)
    paths["ndjson"] = ndjson_path

    # 5. Random binary (low compressibility)
    random_path = out / "random.bin"
    remaining = base_size_bytes
    with random_path.open("wb") as handle:
        while remaining > 0:
            step = min(64 * 1024, remaining)
            handle.write(rng.randbytes(step))
            remaining -= step
    paths["random_binary"] = random_path

    # 6. Repeated text (high compressibility)
    repeated_path = out / "repeated.txt"
    phrase = (
        "Dynamic File Compression Utility benchmark phrase for high-compressibility text.\n"
    )
    _write_sized_text(repeated_path, (phrase for _ in range(1_000_000)), base_size_bytes)
    paths["repeated_text"] = repeated_path

    # 7. Many small files (for archive vs individual comparison)
    small_dir = out / "many_small"
    small_dir.mkdir(parents=True, exist_ok=True)
    for idx in range(small_file_count):
        f_path = small_dir / f"entry_{idx:04d}.log"
        _write_sized_text(
            f_path,
            (
                f"2026-12-28T10:00:{j % 60:02d}Z INFO batch_file={idx:04d} "
                f"worker={idx % 8} event=heartbeat status=ok seq={j}\n"
                for j in range(10_000)
            ),
            small_file_bytes,
        )
    paths["many_small"] = small_dir

    # 8. Large streaming file
    large_path = out / "large.log"
    _write_sized_text(large_path, _log_lines(rng), large_size_bytes)
    paths["large_file"] = large_path

    return paths


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate reproducible DFC benchmark datasets.")
    parser.add_argument("output_dir", help="Target directory for synthetic datasets.")
    parser.add_argument(
        "--base-size-kb",
        type=int,
        default=512,
        help="Target size in KiB for standard datasets (default: 512).",
    )
    parser.add_argument(
        "--large-size-kb",
        type=int,
        default=4096,
        help="Target size in KiB for the large streaming dataset (default: 4096).",
    )
    parser.add_argument(
        "--small-count",
        type=int,
        default=200,
        help="Number of files in the many_small directory (default: 200).",
    )
    parser.add_argument(
        "--small-bytes",
        type=int,
        default=2048,
        help="Approximate size of each file in many_small (default: 2048).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"Random seed for reproducibility (default: {DEFAULT_SEED}).",
    )
    args = parser.parse_args()

    generated = generate_datasets(
        args.output_dir,
        base_size_bytes=args.base_size_kb * 1024,
        large_size_bytes=args.large_size_kb * 1024,
        small_file_count=args.small_count,
        small_file_bytes=args.small_bytes,
        seed=args.seed,
    )
    for name, path in generated.items():
        if path.is_file():
            print(f"{name:15s} {path.stat().st_size:>10d} B  {path}")
        else:
            count = sum(1 for p in path.iterdir() if p.is_file())
            print(f"{name:15s} {count:>8d} files  {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
