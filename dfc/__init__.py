"""Dynamic File Compression Utility (DFC)."""

from dfc.archive import (
    ArchiveError,
    ArchiveMetadata,
    ArchiveResult,
    ArchiveVerificationResult,
    compress_folder,
    verify_archive,
)
from dfc.compressor import CompressionResult, Compressor, compress_file
from dfc.decompressor import DecompressionResult, Decompressor, decompress_file
from dfc.detector import DetectionResult, Detector, detect_file
from dfc.dictionary_trainer import (
    DictionaryError,
    DictionaryMetadata,
    DictionaryTrainingError,
    LoadedDictionary,
    TrainedDictionary,
    load_dictionary,
    train_dictionary,
)
from dfc.manifest import ManifestValidationError, load_manifest
from dfc.strategy import (
    CompressionPlan,
    Strategy,
    StrategyConfig,
    StrategyOptions,
    select_strategy,
)
from dfc.verifier import VerificationResult, verify_file

__all__ = [
    "ArchiveError",
    "ArchiveMetadata",
    "ArchiveResult",
    "ArchiveVerificationResult",
    "CompressionPlan",
    "CompressionResult",
    "Compressor",
    "DecompressionResult",
    "Decompressor",
    "DetectionResult",
    "Detector",
    "DictionaryError",
    "DictionaryMetadata",
    "DictionaryTrainingError",
    "LoadedDictionary",
    "ManifestValidationError",
    "Strategy",
    "StrategyConfig",
    "StrategyOptions",
    "TrainedDictionary",
    "VerificationResult",
    "compress_file",
    "compress_folder",
    "decompress_file",
    "detect_file",
    "load_dictionary",
    "load_manifest",
    "select_strategy",
    "train_dictionary",
    "verify_archive",
    "verify_file",
]
__version__ = "0.1.0"
