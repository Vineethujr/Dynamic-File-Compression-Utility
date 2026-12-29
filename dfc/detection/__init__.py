"""Content detection submodules for bounded, streaming-safe file inspection."""

from dfc.detection.entropy import calculate_entropy
from dfc.detection.magic_detector import MagicMatch, detect_magic
from dfc.detection.mime_detector import MimeResult, detect_mime
from dfc.detection.sampler import FileSample, SamplingConfig, sample_file
from dfc.detection.text_analyzer import TextAnalysisResult, analyze_text

__all__ = [
    "FileSample",
    "MagicMatch",
    "MimeResult",
    "SamplingConfig",
    "TextAnalysisResult",
    "analyze_text",
    "calculate_entropy",
    "detect_magic",
    "detect_mime",
    "sample_file",
]
