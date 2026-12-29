"""Codec specifications, optional availability probing, and heuristic selection."""

from __future__ import annotations

import importlib.util
from collections.abc import Collection, Mapping
from dataclasses import dataclass

from dfc.detector import DetectionResult
from dfc.strategies.mode_selector import ModeProfile

_TEXT_LIKE_TYPES = frozenset({"text", "log", "csv", "tsv", "delimited_text", "json", "ndjson"})


@dataclass(frozen=True, slots=True)
class CodecSpec:
    """Static metadata describing a codec's level bounds and capabilities."""

    name: str
    min_level: int
    max_level: int
    default_level: int
    optional: bool
    supports_dict: bool
    high_memory: bool
    module_name: str | None


CODEC_SPECS: dict[str, CodecSpec] = {
    "store": CodecSpec(
        name="store",
        min_level=0,
        max_level=0,
        default_level=0,
        optional=False,
        supports_dict=False,
        high_memory=False,
        module_name=None,
    ),
    "gzip": CodecSpec(
        name="gzip",
        min_level=0,
        max_level=9,
        default_level=6,
        optional=False,
        supports_dict=False,
        high_memory=False,
        module_name="gzip",
    ),
    "bz2": CodecSpec(
        name="bz2",
        min_level=1,
        max_level=9,
        default_level=6,
        optional=False,
        supports_dict=False,
        high_memory=False,
        module_name="bz2",
    ),
    "lzma": CodecSpec(
        name="lzma",
        min_level=0,
        max_level=9,
        default_level=6,
        optional=False,
        supports_dict=False,
        high_memory=True,
        module_name="lzma",
    ),
    "zstd": CodecSpec(
        name="zstd",
        min_level=1,
        max_level=22,
        default_level=6,
        optional=True,
        supports_dict=True,
        high_memory=False,
        module_name="zstandard",
    ),
    "brotli": CodecSpec(
        name="brotli",
        min_level=0,
        max_level=11,
        default_level=5,
        optional=True,
        supports_dict=False,
        high_memory=False,
        module_name="brotli",
    ),
}

SUPPORTED_CODECS: tuple[str, ...] = tuple(CODEC_SPECS.keys())


def detect_available_codecs() -> frozenset[str]:
    """Probe installed codec backends without importing heavy modules."""
    available: set[str] = {"store"}
    for name, spec in CODEC_SPECS.items():
        if spec.module_name is None:
            continue
        if importlib.util.find_spec(spec.module_name) is not None:
            available.add(name)
    return frozenset(available)


def normalize_available_codecs(available_codecs: Collection[str] | None) -> frozenset[str]:
    """Validate an explicit availability set or probe the environment."""
    if available_codecs is None:
        return detect_available_codecs()
    normalized = {c.strip().lower() for c in available_codecs}
    unknown = normalized - set(CODEC_SPECS)
    if unknown:
        raise ValueError(f"Unknown codec(s) in available_codecs: {', '.join(sorted(unknown))}")
    normalized.add("store")
    return frozenset(normalized)


@dataclass(frozen=True, slots=True)
class CodecSelection:
    """Outcome of codec selection prior to level and execution planning."""

    codec: str
    store: bool
    content_key: str
    fallback_used: bool
    fallback_reason: str | None
    low_confidence: bool
    explanation: str


def _classify_content_key(
    detection: DetectionResult,
    *,
    low_entropy_threshold: float,
    high_entropy_threshold: float,
) -> str:
    """Map a DetectionResult to a configurable preference lookup key."""
    if detection.file_size == 0 or detection.detected_type == "empty":
        return "empty"
    if detection.already_compressed or detection.content_category == "already_compressed":
        return "already_compressed"
    if detection.detected_type in _TEXT_LIKE_TYPES:
        return detection.detected_type
    if detection.content_category in ("text", "structured_text"):
        return "text"
    if detection.content_category == "binary":
        if detection.entropy < low_entropy_threshold:
            return "low_entropy_binary"
        if detection.entropy >= high_entropy_threshold:
            return "high_entropy_binary"
        return "binary"
    return "unknown"


def _pick_first_available(
    candidates: tuple[str, ...],
    available: frozenset[str],
    *,
    avoid_expensive: bool = False,
) -> tuple[str, bool, str | None]:
    """Return the first available codec, noting if fallback occurred."""
    filtered = (
        tuple(c for c in candidates if not CODEC_SPECS[c].high_memory)
        if avoid_expensive
        else candidates
    )
    ordered = filtered if filtered else candidates
    preferred = ordered[0] if ordered else "store"

    for candidate in ordered:
        if candidate in available:
            if candidate != preferred:
                return (
                    candidate,
                    True,
                    f"preferred codec '{preferred}' is unavailable; fell back to '{candidate}'",
                )
            return candidate, False, None

    return (
        "store",
        True,
        f"none of preferred codecs {ordered} are available; fell back to 'store'",
    )


def select_codec(
    detection: DetectionResult,
    mode_profile: ModeProfile,
    content_preferences: Mapping[str, tuple[str, ...]],
    *,
    available_codecs: frozenset[str],
    low_entropy_threshold: float,
    high_entropy_threshold: float,
    low_confidence_threshold: float,
    prefer_brotli_for_text: bool = False,
    explicit_codec: str | None = None,
    force_recompress: bool = False,
) -> CodecSelection:
    """Select an appropriate codec using detection traits, mode profile, and overrides.

    Raises:
        ValueError: If ``explicit_codec`` is unknown or unavailable in the environment.
    """
    content_key = _classify_content_key(
        detection,
        low_entropy_threshold=low_entropy_threshold,
        high_entropy_threshold=high_entropy_threshold,
    )
    low_confidence = (
        detection.file_size > 0 and detection.confidence < low_confidence_threshold
    )

    # Explicit user override always wins and never silently falls back.
    if explicit_codec is not None:
        codec = explicit_codec.strip().lower()
        if codec not in CODEC_SPECS:
            raise ValueError(
                f"Unsupported codec {explicit_codec!r}; expected one of: {', '.join(SUPPORTED_CODECS)}"
            )
        if codec not in available_codecs:
            raise ValueError(
                f"Requested codec '{codec}' is not available in the current environment"
            )
        return CodecSelection(
            codec=codec,
            store=(codec == "store"),
            content_key=content_key,
            fallback_used=False,
            fallback_reason=None,
            low_confidence=low_confidence,
            explanation=f"user explicitly selected codec '{codec}'",
        )

    # Empty files always store cleanly without compression overhead.
    if content_key == "empty":
        return CodecSelection(
            codec="store",
            store=True,
            content_key=content_key,
            fallback_used=False,
            fallback_reason=None,
            low_confidence=False,
            explanation="empty file requires no compression; selected 'store'",
        )

    # Already-compressed content defaults to store unless recompression is forced.
    if (
        content_key == "already_compressed"
        and mode_profile.allow_store_for_compressed
        and not force_recompress
    ):
        return CodecSelection(
            codec="store",
            store=True,
            content_key=content_key,
            fallback_used=False,
            fallback_reason=None,
            low_confidence=low_confidence,
            explanation=(
                f"detected already-compressed format '{detection.detected_type}'; "
                "selected 'store' to avoid redundant compression"
            ),
        )

    # Low-confidence detections avoid aggressive codecs and stay conservative.
    if low_confidence:
        conservative = ("zstd", "gzip", "bz2")
        codec, fallback_used, fallback_reason = _pick_first_available(
            conservative,
            available_codecs,
            avoid_expensive=True,
        )
        explanation = (
            f"low detection confidence ({detection.confidence:.2f} < {low_confidence_threshold:.2f}); "
            f"using conservative codec '{codec}'"
        )
        if fallback_reason:
            explanation = f"{explanation} ({fallback_reason})"
        return CodecSelection(
            codec=codec,
            store=(codec == "store"),
            content_key=content_key,
            fallback_used=fallback_used,
            fallback_reason=fallback_reason,
            low_confidence=True,
            explanation=explanation,
        )

    # Determine candidate order by mode first, then configurable content preferences.
    if mode_profile.mode in ("fast", "balanced", "max", "archive", "ndjson"):
        candidates = mode_profile.preferred_codecs
        if (
            prefer_brotli_for_text
            and mode_profile.mode in ("balanced", "max")
            and content_key in _TEXT_LIKE_TYPES
        ):
            candidates = ("brotli",) + tuple(c for c in candidates if c != "brotli")
    else:
        # Adaptive ("auto") mode uses configurable content preferences.
        if content_key == "already_compressed" and force_recompress:
            # Forced recompression bypasses the default "store" preference.
            candidates = content_preferences.get("binary", ("zstd", "gzip", "bz2"))
            candidates = tuple(c for c in candidates if c != "store") or ("zstd", "gzip", "bz2")
        else:
            candidates = content_preferences.get(content_key, ("zstd", "gzip", "bz2"))
        if prefer_brotli_for_text and content_key in _TEXT_LIKE_TYPES:
            candidates = ("brotli",) + tuple(c for c in candidates if c != "brotli")

    avoid_expensive = not mode_profile.allow_expensive
    codec, fallback_used, fallback_reason = _pick_first_available(
        candidates,
        available_codecs,
        avoid_expensive=avoid_expensive,
    )

    if mode_profile.mode == "auto":
        if content_key == "high_entropy_binary":
            explanation = (
                f"high-entropy binary ({detection.entropy:.2f} b/B) without compressed magic signature; "
                f"selected '{codec}' conservatively"
            )
        elif content_key == "low_entropy_binary":
            explanation = (
                f"low-entropy binary ({detection.entropy:.2f} b/B) favors high-ratio codec '{codec}'"
            )
        elif content_key == "already_compressed" and force_recompress:
            explanation = (
                f"recompression explicitly forced for '{detection.detected_type}'; selected '{codec}'"
            )
        else:
            explanation = (
                f"auto mode selected '{codec}' for content profile '{content_key}'"
            )
    else:
        explanation = (
            f"{mode_profile.mode} mode selected '{codec}' for content profile '{content_key}'"
        )

    if fallback_reason:
        explanation = f"{explanation} ({fallback_reason})"

    return CodecSelection(
        codec=codec,
        store=(codec == "store"),
        content_key=content_key,
        fallback_used=fallback_used,
        fallback_reason=fallback_reason,
        low_confidence=False,
        explanation=explanation,
    )
