"""Magic-byte signature detection for common compressed, archive, media, and document formats."""

from __future__ import annotations

from dataclasses import dataclass

_MP4_BRANDS = frozenset(
    {
        b"isom",
        b"iso2",
        b"iso3",
        b"iso4",
        b"iso5",
        b"iso6",
        b"mp41",
        b"mp42",
        b"avc1",
        b"M4V ",
        b"M4A ",
        b"M4B ",
        b"M4P ",
        b"dash",
        b"MSNV",
        b"NDXC",
        b"f4v ",
        b"F4V ",
    }
)

_ZIP_SIGNATURES = (
    b"PK\x03\x04",  # Local file header
    b"PK\x05\x06",  # Empty archive (end of central directory)
    b"PK\x07\x08",  # Spanned archive
)


@dataclass(frozen=True, slots=True)
class MagicMatch:
    """Result of a successful magic-byte signature match.

    Attributes:
        format_name: Normalized short format identifier (e.g., ``"gzip"``, ``"png"``).
        category_hint: Preliminary category (``"already_compressed"`` or ``"binary"``).
        already_compressed: Whether the format is typically pre-compressed.
        description: Human-readable description of the matched signature.
        confidence: Confidence score in ``[0.0, 1.0]``.
    """

    format_name: str
    category_hint: str
    already_compressed: bool
    description: str
    confidence: float


def detect_magic(header: bytes, tail: bytes = b"") -> MagicMatch | None:
    """Identify a file format from leading magic bytes (and optional trailing bytes).

    Magic-byte inspection is intentionally independent of filename extensions.

    Args:
        header: Leading bytes read from offset 0 of the file.
        tail: Optional trailing bytes from the end of the file (used to confirm
            formats such as Parquet that carry a footer signature).

    Returns:
        A :class:`MagicMatch` when a known signature matches, otherwise ``None``.
    """
    if not header:
        return None

    # Compressed streams and archives
    if header.startswith(b"\x1f\x8b\x08"):
        return MagicMatch(
            format_name="gzip",
            category_hint="already_compressed",
            already_compressed=True,
            description="gzip compressed stream (RFC 1952)",
            confidence=0.98,
        )

    if len(header) >= 4 and header[:3] == b"BZh" and b"1"[0] <= header[3] <= b"9"[0]:
        return MagicMatch(
            format_name="bzip2",
            category_hint="already_compressed",
            already_compressed=True,
            description="bzip2 compressed stream",
            confidence=0.97,
        )

    if header.startswith(b"\xfd7zXZ\x00"):
        return MagicMatch(
            format_name="xz",
            category_hint="already_compressed",
            already_compressed=True,
            description="XZ compressed stream",
            confidence=0.99,
        )

    if header.startswith(b"\x28\xb5\x2f\xfd"):
        return MagicMatch(
            format_name="zstd",
            category_hint="already_compressed",
            already_compressed=True,
            description="Zstandard compressed frame",
            confidence=0.99,
        )

    if any(header.startswith(sig) for sig in _ZIP_SIGNATURES):
        return MagicMatch(
            format_name="zip",
            category_hint="already_compressed",
            already_compressed=True,
            description="ZIP archive container",
            # ZIP entries may occasionally be stored uncompressed.
            confidence=0.92,
        )

    # Images
    if header.startswith(b"\x89PNG\r\n\x1a\n"):
        return MagicMatch(
            format_name="png",
            category_hint="already_compressed",
            already_compressed=True,
            description="PNG image (DEFLATE-compressed)",
            confidence=0.99,
        )

    if header.startswith(b"\xff\xd8\xff"):
        return MagicMatch(
            format_name="jpeg",
            category_hint="already_compressed",
            already_compressed=True,
            description="JPEG image",
            confidence=0.96,
        )

    if header.startswith((b"GIF87a", b"GIF89a")):
        return MagicMatch(
            format_name="gif",
            category_hint="already_compressed",
            already_compressed=True,
            description="GIF image (LZW-compressed)",
            confidence=0.98,
        )

    if len(header) >= 12 and header[:4] == b"RIFF" and header[8:12] == b"WEBP":
        return MagicMatch(
            format_name="webp",
            category_hint="already_compressed",
            already_compressed=True,
            description="WebP image container",
            confidence=0.98,
        )

    # Video (ISO BMFF / MP4)
    if len(header) >= 12 and header[4:8] == b"ftyp" and header[8:12] in _MP4_BRANDS:
        box_size = int.from_bytes(header[:4], "big")
        if box_size == 0 or box_size >= 16:
            return MagicMatch(
                format_name="mp4",
                category_hint="already_compressed",
                already_compressed=True,
                description="MP4 / ISO BMFF video container",
                confidence=0.97,
            )

    # Columnar data (Parquet)
    if header.startswith(b"PAR1"):
        footer_source = tail if tail else header
        has_footer = len(footer_source) >= 8 and footer_source.endswith(b"PAR1")
        return MagicMatch(
            format_name="parquet",
            category_hint="already_compressed",
            already_compressed=True,
            description=(
                "Apache Parquet columnar file (header and footer confirmed)"
                if has_footer
                else "Apache Parquet columnar file (header signature only)"
            ),
            # Parquet files may occasionally use uncompressed pages.
            confidence=0.95 if has_footer else 0.85,
        )

    # Documents (PDF often mixes compressed streams with uncompressed structure)
    if header.startswith(b"%PDF-"):
        return MagicMatch(
            format_name="pdf",
            category_hint="binary",
            already_compressed=False,
            description="PDF document",
            confidence=0.97,
        )

    return None
