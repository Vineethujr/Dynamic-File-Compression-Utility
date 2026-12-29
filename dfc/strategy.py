"""Strategy Engine converting Detector results and user preferences into CompressionPlans."""

from __future__ import annotations

from collections.abc import Collection, Mapping
from dataclasses import asdict, dataclass, field
from types import MappingProxyType
from typing import Any

from dfc.detector import DetectionResult
from dfc.strategies.codec_selector import (
    CODEC_SPECS,
    SUPPORTED_CODECS,
    normalize_available_codecs,
    select_codec,
)
from dfc.strategies.execution_planner import plan_execution
from dfc.strategies.level_selector import select_level, validate_level
from dfc.strategies.mode_selector import SUPPORTED_MODES, resolve_mode_profile

DEFAULT_CONTENT_PREFERENCES: Mapping[str, tuple[str, ...]] = MappingProxyType(
    {
        "text": ("zstd", "brotli", "gzip", "bz2"),
        "log": ("zstd", "brotli", "gzip", "bz2"),
        "csv": ("zstd", "brotli", "gzip", "bz2"),
        "tsv": ("zstd", "brotli", "gzip", "bz2"),
        "delimited_text": ("zstd", "brotli", "gzip", "bz2"),
        "json": ("zstd", "brotli", "gzip", "bz2"),
        "ndjson": ("zstd", "brotli", "gzip", "bz2"),
        "already_compressed": ("store",),
        "low_entropy_binary": ("lzma", "zstd", "bz2", "gzip"),
        "high_entropy_binary": ("zstd", "gzip", "bz2"),
        "binary": ("zstd", "gzip", "bz2", "lzma"),
        "unknown": ("zstd", "gzip", "bz2"),
        "empty": ("store",),
    }
)


def _validate_positive_int(name: str, value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")


def _validate_non_negative_int(name: str, value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer, got {value!r}")


def _validate_dict_id(dict_id: str | None) -> str | None:
    if dict_id is None:
        return None
    if not isinstance(dict_id, str) or not dict_id.strip():
        raise ValueError(f"dict_id must be a non-empty string when provided, got {dict_id!r}")
    return dict_id.strip()


@dataclass(frozen=True, slots=True)
class StrategyConfig:
    """Configurable heuristics and defaults used by :class:`Strategy`."""

    content_preferences: Mapping[str, tuple[str, ...]] = field(
        default_factory=lambda: DEFAULT_CONTENT_PREFERENCES
    )
    low_entropy_threshold: float = 4.5
    high_entropy_threshold: float = 7.5
    low_confidence_threshold: float = 0.55
    default_chunk_size: int = 4 * 1024 * 1024
    fast_chunk_size: int = 8 * 1024 * 1024
    max_chunk_size: int = 16 * 1024 * 1024
    archive_chunk_size: int = 16 * 1024 * 1024
    ndjson_chunk_size: int = 4 * 1024 * 1024
    small_file_threshold: int = 1 * 1024 * 1024
    parallel_min_file_size: int = 16 * 1024 * 1024
    max_default_threads: int = 4
    prefer_brotli_for_text: bool = False
    allow_expensive_max: bool = True
    dictionary_min_size: int = 4 * 1024
    default_ndjson_dict_id: str | None = None

    def __post_init__(self) -> None:
        if not (0.0 <= self.low_entropy_threshold < self.high_entropy_threshold <= 8.0):
            raise ValueError(
                "Entropy thresholds must satisfy 0.0 <= low_entropy_threshold "
                "< high_entropy_threshold <= 8.0"
            )
        if not (0.0 <= self.low_confidence_threshold <= 1.0):
            raise ValueError("low_confidence_threshold must be between 0.0 and 1.0")
        for name in (
            "default_chunk_size",
            "fast_chunk_size",
            "max_chunk_size",
            "archive_chunk_size",
            "ndjson_chunk_size",
            "max_default_threads",
        ):
            _validate_positive_int(name, getattr(self, name))
        for name in ("small_file_threshold", "parallel_min_file_size", "dictionary_min_size"):
            _validate_non_negative_int(name, getattr(self, name))
        _validate_dict_id(self.default_ndjson_dict_id)

        for key, prefs in self.content_preferences.items():
            if not prefs:
                raise ValueError(f"content_preferences[{key!r}] must not be empty")
            for codec in prefs:
                if codec not in CODEC_SPECS:
                    raise ValueError(
                        f"Unknown codec {codec!r} in content_preferences[{key!r}]"
                    )


@dataclass(frozen=True, slots=True)
class StrategyOptions:
    """Explicit user preferences and overrides for strategy selection."""

    mode: str = "auto"
    codec: str | None = None
    level: int | None = None
    chunk_size: int | None = None
    threads: int | None = None
    dict_id: str | None = None
    prefer_dictionary: bool = False
    force_recompress: bool = False
    allow_expensive: bool | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.mode, str) or self.mode.strip().lower() not in SUPPORTED_MODES:
            raise ValueError(
                f"Unsupported mode {self.mode!r}; expected one of: {', '.join(SUPPORTED_MODES)}"
            )
        if self.codec is not None:
            if not isinstance(self.codec, str) or self.codec.strip().lower() not in CODEC_SPECS:
                raise ValueError(
                    f"Unsupported codec {self.codec!r}; expected one of: {', '.join(SUPPORTED_CODECS)}"
                )
        if self.level is not None and (isinstance(self.level, bool) or not isinstance(self.level, int)):
            raise ValueError(f"level must be an integer, got {self.level!r}")
        if self.chunk_size is not None:
            _validate_positive_int("chunk_size", self.chunk_size)
        if self.threads is not None:
            _validate_positive_int("threads", self.threads)
        _validate_dict_id(self.dict_id)


@dataclass(frozen=True, slots=True)
class CompressionPlan:
    """Validated execution plan emitted by :class:`Strategy`."""

    codec: str
    level: int
    chunk_size: int
    threads: int
    store: bool
    dict_id: str | None
    mode: str
    reason: str
    confidence: float

    def __post_init__(self) -> None:
        if self.codec not in CODEC_SPECS:
            raise ValueError(f"Unsupported codec {self.codec!r}")
        if self.mode not in SUPPORTED_MODES:
            raise ValueError(f"Unsupported mode {self.mode!r}")
        if self.store != (self.codec == "store"):
            raise ValueError(
                f"Inconsistent store={self.store} for codec={self.codec!r}"
            )
        validate_level(self.codec, self.level)
        _validate_positive_int("chunk_size", self.chunk_size)
        _validate_positive_int("threads", self.threads)
        _validate_dict_id(self.dict_id)
        if self.dict_id is not None and not CODEC_SPECS[self.codec].supports_dict:
            raise ValueError(
                f"Codec '{self.codec}' does not support dictionary compression"
            )
        if not (0.0 <= self.confidence <= 1.0):
            raise ValueError(f"confidence must be between 0.0 and 1.0, got {self.confidence!r}")
        if not isinstance(self.reason, str) or not self.reason.strip():
            raise ValueError("reason must be a non-empty string")

    def to_dict(self) -> dict[str, Any]:
        """Serialize the plan to a JSON-compatible dictionary."""
        return asdict(self)


def _resolve_dictionary(
    codec: str,
    detection: DetectionResult,
    mode_profile_dict_eligible: bool,
    config: StrategyConfig,
    *,
    explicit_dict_id: str | None,
    prefer_dictionary: bool,
) -> tuple[str | None, str | None]:
    """Validate explicit dictionary config or recommend metadata for structured data."""
    spec = CODEC_SPECS[codec]
    dict_id = _validate_dict_id(explicit_dict_id)

    if dict_id is not None:
        if not spec.supports_dict:
            raise ValueError(
                f"Explicit dict_id {dict_id!r} cannot be used with codec '{codec}' "
                "(dictionary support requires 'zstd')"
            )
        return dict_id, f"using user-specified dictionary '{dict_id}'"

    is_structured_candidate = detection.detected_type in ("ndjson", "json", "csv", "log")
    large_enough = detection.file_size >= config.dictionary_min_size

    if spec.supports_dict and large_enough and (mode_profile_dict_eligible or prefer_dictionary):
        if detection.detected_type == "ndjson" or mode_profile_dict_eligible:
            if is_structured_candidate and config.default_ndjson_dict_id is not None:
                return (
                    config.default_ndjson_dict_id,
                    f"recommended configured dictionary '{config.default_ndjson_dict_id}'",
                )
            if detection.detected_type == "ndjson" or prefer_dictionary:
                return (
                    None,
                    "dictionary recommended for repetitive structured data (no dict_id configured)",
                )

    return None, None


class Strategy:
    """Translates :class:`DetectionResult` and user options into a :class:`CompressionPlan`.

    The Strategy Engine performs policy selection only; it never runs compression,
    streaming I/O, parallel execution, or dictionary training.
    """

    def __init__(
        self,
        config: StrategyConfig | None = None,
        *,
        available_codecs: Collection[str] | None = None,
        cpu_count: int | None = None,
    ) -> None:
        self._config = config or StrategyConfig()
        self._available_codecs_override = (
            normalize_available_codecs(available_codecs)
            if available_codecs is not None
            else None
        )
        self._cpu_count = cpu_count

    @property
    def config(self) -> StrategyConfig:
        """Return the active :class:`StrategyConfig`."""
        return self._config

    def _get_available_codecs(self) -> frozenset[str]:
        if self._available_codecs_override is not None:
            return self._available_codecs_override
        return normalize_available_codecs(None)

    def select(
        self,
        detection: DetectionResult,
        options: StrategyOptions | None = None,
    ) -> CompressionPlan:
        """Produce a validated, deterministic :class:`CompressionPlan`.

        Raises:
            ValueError: If mode, codec, level, dictionary, or numeric overrides are invalid,
                or if an explicitly requested codec is unavailable.
        """
        if not isinstance(detection, DetectionResult):
            raise TypeError(f"Expected DetectionResult, got {type(detection).__name__}")

        opts = options or StrategyOptions()
        allow_expensive = (
            self._config.allow_expensive_max
            if opts.allow_expensive is None
            else opts.allow_expensive
        )
        mode_profile = resolve_mode_profile(opts.mode, allow_expensive=allow_expensive)
        available = self._get_available_codecs()

        codec_choice = select_codec(
            detection,
            mode_profile,
            self._config.content_preferences,
            available_codecs=available,
            low_entropy_threshold=self._config.low_entropy_threshold,
            high_entropy_threshold=self._config.high_entropy_threshold,
            low_confidence_threshold=self._config.low_confidence_threshold,
            prefer_brotli_for_text=self._config.prefer_brotli_for_text,
            explicit_codec=opts.codec,
            force_recompress=opts.force_recompress,
        )

        level, level_note = select_level(
            codec_choice.codec,
            codec_choice.content_key,
            mode_profile,
            low_confidence=codec_choice.low_confidence,
            explicit_level=opts.level,
        )

        exec_plan = plan_execution(
            codec_choice.codec,
            detection.file_size,
            mode_profile,
            default_chunk_size=self._config.default_chunk_size,
            fast_chunk_size=self._config.fast_chunk_size,
            max_chunk_size=self._config.max_chunk_size,
            archive_chunk_size=self._config.archive_chunk_size,
            ndjson_chunk_size=self._config.ndjson_chunk_size,
            small_file_threshold=self._config.small_file_threshold,
            parallel_min_file_size=self._config.parallel_min_file_size,
            max_default_threads=self._config.max_default_threads,
            explicit_chunk_size=opts.chunk_size,
            explicit_threads=opts.threads,
            cpu_count=self._cpu_count,
        )

        dict_id, dict_note = _resolve_dictionary(
            codec_choice.codec,
            detection,
            mode_profile.dictionary_eligible,
            self._config,
            explicit_dict_id=opts.dict_id,
            prefer_dictionary=opts.prefer_dictionary,
        )

        reasons = [codec_choice.explanation, level_note, exec_plan.note]
        if dict_note:
            reasons.append(dict_note)

        # Preserve Detector confidence, slightly moderated when a codec fallback occurred.
        plan_confidence = detection.confidence
        if codec_choice.fallback_used:
            plan_confidence = round(max(0.0, plan_confidence - 0.05), 2)

        return CompressionPlan(
            codec=codec_choice.codec,
            level=level,
            chunk_size=exec_plan.chunk_size,
            threads=exec_plan.threads,
            store=codec_choice.store,
            dict_id=dict_id,
            mode=mode_profile.mode,
            reason="; ".join(reasons),
            confidence=round(plan_confidence, 2),
        )


def select_strategy(
    detection: DetectionResult,
    *,
    mode: str = "auto",
    codec: str | None = None,
    level: int | None = None,
    chunk_size: int | None = None,
    threads: int | None = None,
    dict_id: str | None = None,
    prefer_dictionary: bool = False,
    force_recompress: bool = False,
    allow_expensive: bool | None = None,
    config: StrategyConfig | None = None,
    available_codecs: Collection[str] | None = None,
    cpu_count: int | None = None,
) -> CompressionPlan:
    """Convenience helper wrapping :class:`Strategy.select`."""
    options = StrategyOptions(
        mode=mode,
        codec=codec,
        level=level,
        chunk_size=chunk_size,
        threads=threads,
        dict_id=dict_id,
        prefer_dictionary=prefer_dictionary,
        force_recompress=force_recompress,
        allow_expensive=allow_expensive,
    )
    return Strategy(
        config=config,
        available_codecs=available_codecs,
        cpu_count=cpu_count,
    ).select(detection, options)
