"""Compression mode definitions and policy profiles."""

from __future__ import annotations

from dataclasses import dataclass

SUPPORTED_MODES: tuple[str, ...] = (
    "auto",
    "fast",
    "max",
    "balanced",
    "archive",
    "ndjson",
)


@dataclass(frozen=True, slots=True)
class ModeProfile:
    """Policy parameters associated with a named compression mode.

    Attributes:
        mode: Canonical lowercase mode name.
        target_tier: High-level optimization target (``"adaptive"``, ``"fast"``,
            ``"balanced"``, or ``"max"``).
        preferred_codecs: Default codec preference order for the mode when no
            content-specific rule overrides it.
        allow_store_for_compressed: Whether already-compressed inputs default to ``store``.
        allow_expensive: Whether CPU/memory-intensive presets are permitted.
        dictionary_eligible: Whether mode actively considers dictionary recommendations.
        archive_oriented: Whether the plan prepares for TAR-based archive streams.
        description: Human-readable summary of the mode's intent.
    """

    mode: str
    target_tier: str
    preferred_codecs: tuple[str, ...]
    allow_store_for_compressed: bool
    allow_expensive: bool
    dictionary_eligible: bool
    archive_oriented: bool
    description: str


def resolve_mode_profile(mode: str, *, allow_expensive: bool = True) -> ModeProfile:
    """Validate and resolve a mode name into a :class:`ModeProfile`.

    Args:
        mode: Requested mode name (case-insensitive).
        allow_expensive: If ``False``, disables expensive presets (for example,
            high-level ``lzma`` or ``zstd`` 19 in ``max`` mode).

    Returns:
        Resolved :class:`ModeProfile`.

    Raises:
        ValueError: If ``mode`` is not one of :data:`SUPPORTED_MODES`.
    """
    if not isinstance(mode, str):
        raise ValueError(f"Unsupported mode {mode!r}; expected one of: {', '.join(SUPPORTED_MODES)}")

    normalized = mode.strip().lower()
    if normalized == "auto":
        return ModeProfile(
            mode="auto",
            target_tier="adaptive",
            preferred_codecs=("zstd", "gzip", "bz2", "lzma"),
            allow_store_for_compressed=True,
            allow_expensive=allow_expensive,
            dictionary_eligible=True,
            archive_oriented=False,
            description="Adaptive selection based on content detection characteristics.",
        )
    if normalized == "fast":
        return ModeProfile(
            mode="fast",
            target_tier="fast",
            preferred_codecs=("zstd", "gzip", "bz2"),
            allow_store_for_compressed=True,
            allow_expensive=False,
            dictionary_eligible=False,
            archive_oriented=False,
            description="Throughput-first mode preferring zstd level 3 or gzip level 3.",
        )
    if normalized == "max":
        return ModeProfile(
            mode="max",
            target_tier="max",
            preferred_codecs=(
                ("lzma", "zstd", "bz2", "gzip")
                if allow_expensive
                else ("zstd", "gzip", "bz2")
            ),
            allow_store_for_compressed=True,
            allow_expensive=allow_expensive,
            dictionary_eligible=True,
            archive_oriented=False,
            description=(
                "Ratio-first mode preferring lzma level 7 or zstd level 19."
                if allow_expensive
                else "Ratio-oriented mode with expensive presets disabled."
            ),
        )
    if normalized == "balanced":
        return ModeProfile(
            mode="balanced",
            target_tier="balanced",
            preferred_codecs=("zstd", "gzip", "brotli", "bz2"),
            allow_store_for_compressed=True,
            allow_expensive=False,
            dictionary_eligible=False,
            archive_oriented=False,
            description="Balanced speed-to-ratio mode preferring zstd level 6.",
        )
    if normalized == "archive":
        return ModeProfile(
            mode="archive",
            target_tier="max" if allow_expensive else "balanced",
            preferred_codecs=(
                ("zstd", "lzma", "bz2", "gzip")
                if allow_expensive
                else ("zstd", "gzip", "bz2")
            ),
            allow_store_for_compressed=False,
            allow_expensive=allow_expensive,
            dictionary_eligible=False,
            archive_oriented=True,
            description="TAR-stream archive compression strategy.",
        )
    if normalized == "ndjson":
        return ModeProfile(
            mode="ndjson",
            target_tier="balanced",
            preferred_codecs=("zstd", "brotli", "gzip", "bz2"),
            allow_store_for_compressed=True,
            allow_expensive=False,
            dictionary_eligible=True,
            archive_oriented=False,
            description="NDJSON-optimized strategy preferring zstd with optional dictionary support.",
        )

    raise ValueError(f"Unsupported mode {mode!r}; expected one of: {', '.join(SUPPORTED_MODES)}")
