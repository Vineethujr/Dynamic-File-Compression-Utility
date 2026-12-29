"""Bounded, order-preserving parallel chunk compression for frame-safe codecs."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from typing import BinaryIO

from dfc.compressors.base import (
    CompressionError,
    StreamStats,
    new_sha256,
    validate_chunk_size,
)


def compress_parallel_frames(
    source: BinaryIO,
    dest: BinaryIO,
    *,
    compress_chunk_fn: Callable[[bytes], bytes],
    chunk_size: int,
    threads: int,
    framing: str,
    empty_frame_fn: Callable[[], bytes] | None = None,
    max_pending_chunks: int | None = None,
    dict_id: str | None = None,
    dict_filename: str | None = None,
    dict_size: int | None = None,
    dict_applied: bool = False,
) -> StreamStats:
    """Compress independent chunks concurrently with strict FIFO ordering and backpressure.

    Only codecs whose compressed frames can be safely concatenated per standard
    specification (currently Zstandard via RFC 8878 concatenated frames) may use
    this helper.

    Memory bound:
        At most ``max_pending_chunks`` (default ``max(1, threads * 2)``) input/output
        chunks are in flight simultaneously. The oldest future is always awaited and
        flushed to ``dest`` before additional chunks are submitted, guaranteeing
        deterministic input order and bounded memory growth.
    """
    size = validate_chunk_size(chunk_size)
    if isinstance(threads, bool) or not isinstance(threads, int) or threads <= 0:
        raise ValueError(f"threads must be a positive integer, got {threads!r}")

    if max_pending_chunks is None:
        pending_limit = max(1, threads * 2)
    else:
        if (
            isinstance(max_pending_chunks, bool)
            or not isinstance(max_pending_chunks, int)
            or max_pending_chunks <= 0
        ):
            raise ValueError(
                f"max_pending_chunks must be a positive integer, got {max_pending_chunks!r}"
            )
        pending_limit = max_pending_chunks

    hasher = new_sha256()
    original_size = 0
    compressed_size = 0
    chunk_count = 0

    first_chunk = source.read(size)
    if not first_chunk:
        # Empty file: emit valid empty frame if provided by codec.
        if empty_frame_fn is not None:
            try:
                frame = empty_frame_fn()
            except Exception as exc:
                raise CompressionError(f"parallel empty frame compression failed: {exc}") from exc
            if frame:
                dest.write(frame)
                compressed_size = len(frame)
        return StreamStats(
            original_size=0,
            compressed_size=compressed_size,
            chunk_count=0,
            sha256=hasher.hexdigest(),
            parallel_used=False,
            workers_used=1,
            framing=framing,
            dict_id=dict_id,
            dict_filename=dict_filename,
            dict_size=dict_size,
            dict_applied=dict_applied,
        )

    second_chunk = source.read(size)
    if not second_chunk or threads == 1:
        # Single-chunk (or single-thread) fast path: avoid thread-pool overhead.
        for chunk in (first_chunk, second_chunk):
            if not chunk:
                continue
            original_size += len(chunk)
            chunk_count += 1
            hasher.update(chunk)
            try:
                frame = compress_chunk_fn(chunk)
            except CompressionError:
                raise
            except Exception as exc:
                raise CompressionError(f"chunk compression failed: {exc}") from exc
            dest.write(frame)
            compressed_size += len(frame)

        # Continue sequentially if threads == 1 and more data exists.
        if second_chunk and threads == 1:
            while True:
                nxt = source.read(size)
                if not nxt:
                    break
                original_size += len(nxt)
                chunk_count += 1
                hasher.update(nxt)
                try:
                    frame = compress_chunk_fn(nxt)
                except CompressionError:
                    raise
                except Exception as exc:
                    raise CompressionError(f"chunk compression failed: {exc}") from exc
                dest.write(frame)
                compressed_size += len(frame)

        return StreamStats(
            original_size=original_size,
            compressed_size=compressed_size,
            chunk_count=chunk_count,
            sha256=hasher.hexdigest(),
            parallel_used=False,
            workers_used=1,
            framing=framing,
            dict_id=dict_id,
            dict_filename=dict_filename,
            dict_size=dict_size,
            dict_applied=dict_applied,
        )

    # Multi-chunk parallel path with bounded FIFO pending queue.
    pending: deque[Future[bytes]] = deque()
    executor = ThreadPoolExecutor(max_workers=threads, thread_name_prefix="dfc-compress")

    def _drain_one() -> None:
        nonlocal compressed_size
        fut = pending.popleft()
        frame = fut.result()
        dest.write(frame)
        compressed_size += len(frame)

    def _submit_chunk(chunk: bytes) -> None:
        nonlocal original_size, chunk_count
        if len(pending) >= pending_limit:
            _drain_one()
        original_size += len(chunk)
        chunk_count += 1
        hasher.update(chunk)
        pending.append(executor.submit(compress_chunk_fn, chunk))

    try:
        _submit_chunk(first_chunk)
        _submit_chunk(second_chunk)

        while True:
            nxt = source.read(size)
            if not nxt:
                break
            _submit_chunk(nxt)

        while pending:
            _drain_one()
    except CompressionError:
        for fut in pending:
            fut.cancel()
        raise
    except Exception as exc:
        for fut in pending:
            fut.cancel()
        raise CompressionError(f"parallel chunk compression failed: {exc}") from exc
    finally:
        executor.shutdown(wait=True, cancel_futures=True)

    return StreamStats(
        original_size=original_size,
        compressed_size=compressed_size,
        chunk_count=chunk_count,
        sha256=hasher.hexdigest(),
        parallel_used=True,
        workers_used=min(threads, chunk_count),
        framing=framing,
        dict_id=dict_id,
        dict_filename=dict_filename,
        dict_size=dict_size,
        dict_applied=dict_applied,
    )
