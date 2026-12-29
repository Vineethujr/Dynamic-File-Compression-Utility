"""Supplementary MIME-type detection using Python's standard ``mimetypes`` module."""

from __future__ import annotations

import mimetypes
from dataclasses import dataclass
from pathlib import Path

_EXTRA_MIME_TYPES: tuple[tuple[str, str], ...] = (
    ("application/x-ndjson", ".ndjson"),
    ("application/x-ndjson", ".jsonl"),
    ("application/zstd", ".zst"),
    ("application/zstd", ".zstd"),
    ("application/vnd.apache.parquet", ".parquet"),
    ("image/webp", ".webp"),
    ("text/plain", ".log"),
    ("text/markdown", ".md"),
    ("text/csv", ".csv"),
    ("text/tab-separated-values", ".tsv"),
    ("application/yaml", ".yaml"),
    ("application/yaml", ".yml"),
    ("application/toml", ".toml"),
    ("application/x-xz", ".xz"),
    ("application/x-bzip2", ".bz2"),
    ("application/gzip", ".gz"),
)


def _build_mime_database() -> mimetypes.MimeTypes:
    """Create an isolated ``MimeTypes`` instance to avoid mutating global state."""
    db = mimetypes.MimeTypes()
    for mime_type, ext in _EXTRA_MIME_TYPES:
        db.add_type(mime_type, ext, strict=True)
    return db


_MIME_DB = _build_mime_database()


@dataclass(frozen=True, slots=True)
class MimeResult:
    """Supplementary MIME guess derived from a filename extension.

    Attributes:
        mime_type: Guessed MIME type string, or ``None`` if unknown.
        encoding: Optional content encoding guess (e.g., ``"gzip"`` for ``.tar.gz``).
    """

    mime_type: str | None
    encoding: str | None


def detect_mime(path: str | Path) -> MimeResult:
    """Guess a file's MIME type and content encoding from its filename.

    This result is strictly supplementary and must not override magic-byte detection
    or direct content analysis.

    Args:
        path: File path or filename to inspect.

    Returns:
        A :class:`MimeResult` containing the guessed MIME type and encoding.
    """
    filename = Path(path).name
    if not filename:
        return MimeResult(mime_type=None, encoding=None)

    mime_type, encoding = _MIME_DB.guess_type(filename, strict=False)
    return MimeResult(mime_type=mime_type, encoding=encoding)
