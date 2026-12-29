"""Codec-specific compression level validation and mode-aware level selection."""

from __future__ import annotations

from dfc.strategies.codec_selector import CODEC_SPECS
from dfc.strategies.mode_selector import ModeProfile

_FAST_LEVELS: dict[str, int] = {
    "store": 0,
    "zstd": 3,
    "gzip": 3,
    "bz2": 1,
    "lzma": 1,
    "brotli": 2,
}

_BALANCED_LEVELS: dict[str, int] = {
    "store": 0,
    "zstd": 6,
    "gzip": 6,
    "bz2": 6,
    "lzma": 5,
    "brotli": 5,
}

_MAX_LEVELS: dict[str, int] = {
    "store": 0,
    "lzma": 7,
    "zstd": 19,
    "bz2": 9,
    "gzip": 9,
    "brotli": 9,
}

_MAX_CAPPED_LEVELS: dict[str, int] = {
    "store": 0,
    "lzma": 4,
    "zstd": 9,
    "bz2": 6,
    "gzip": 6,
    "brotli": 5,
}

_ARCHIVE_LEVELS: dict[str, int] = {
    "store": 0,
    "zstd": 9,
    "lzma": 6,
    "bz2": 7,
    "gzip": 6,
    "brotli": 6,
}

_NDJSON_LEVELS: dict[str, int] = {
    "store": 0,
    "zstd": 6,
    "gzip": 6,
    "brotli": 5,
    "bz2": 6,
    "lzma": 6,
}

_CONSERVATIVE_LEVELS: dict[str, int] = {
    "store": 0,
    "zstd": 5,
    "gzip": 6,
    "bz2": 6,
    "lzma": 4,
    "brotli": 4,
}


def validate_level(codec: str, level: int) -> int:
    """Validate that ``level`` is an integer within ``codec``'s legal range.

    Compression levels are codec-specific and never treated as interchangeable.

    Raises:
        ValueError: If ``codec`` is unknown or ``level`` is invalid/out of range.
    """
    if codec not in CODEC_SPECS:
        raise ValueError(f"Unknown codec {codec!r}")
    if isinstance(level, bool) or not isinstance(level, int):
        raise ValueError(
            f"Compression level for codec '{codec}' must be an integer, got {level!r}"
        )

    spec = CODEC_SPECS[codec]
    if not (spec.min_level <= level <= spec.max_level):
        raise ValueError(
            f"Invalid level {level} for codec '{codec}'; "
            f"allowed range is {spec.min_level}..{spec.max_level}"
        )
    return level


def select_level(
    codec: str,
    content_key: str,
    mode_profile: ModeProfile,
    *,
    low_confidence: bool = False,
    explicit_level: int | None = None,
) -> tuple[int, str]:
    """Choose and validate a compression level for ``codec``.

    Returns:
        A tuple of ``(validated_level, rationale)``.
    """
    if explicit_level is not None:
        level = validate_level(codec, explicit_level)
        return level, f"user explicitly set level {level} for '{codec}'"

    if codec == "store":
        return 0, "store mode uses level 0 (passthrough)"

    if low_confidence:
        level = validate_level(codec, _CONSERVATIVE_LEVELS[codec])
        return level, f"conservative level {level} due to low detection confidence"

    mode = mode_profile.mode
    if mode == "fast":
        level = _FAST_LEVELS[codec]
        note = f"fast preset level {level}"
    elif mode == "balanced":
        level = _BALANCED_LEVELS[codec]
        note = f"balanced preset level {level}"
    elif mode == "max":
        if mode_profile.allow_expensive:
            level = _MAX_LEVELS[codec]
            note = f"max ratio preset level {level}"
        else:
            level = _MAX_CAPPED_LEVELS[codec]
            note = f"capped level {level} because expensive presets are disabled"
    elif mode == "archive":
        level = _ARCHIVE_LEVELS[codec] if mode_profile.allow_expensive else _BALANCED_LEVELS[codec]
        note = f"archive stream level {level}"
    elif mode == "ndjson":
        level = _NDJSON_LEVELS[codec]
        note = f"ndjson preset level {level}"
    else:
        # Adaptive ("auto") mode
        if content_key == "high_entropy_binary":
            level = _FAST_LEVELS[codec]
            note = f"light level {level} for high-entropy content"
        elif content_key == "low_entropy_binary":
            level = _MAX_LEVELS[codec] if codec == "lzma" and mode_profile.allow_expensive else _ARCHIVE_LEVELS[codec]
            note = f"high-ratio level {level} for low-entropy binary"
        elif content_key == "unknown":
            level = _CONSERVATIVE_LEVELS[codec]
            note = f"conservative level {level} for unknown content"
        else:
            level = _BALANCED_LEVELS[codec]
            note = f"adaptive balanced level {level}"

    validated = validate_level(codec, level)
    return validated, note
