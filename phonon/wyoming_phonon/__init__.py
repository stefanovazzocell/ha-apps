"""Wyoming protocol server for Gradium Phonon text-to-speech models."""

from __future__ import annotations

__version__ = "0.1.0"

from .catalog import (
    CURATED_ENGLISH_VOICES,
    MAX_CURATED_VOICES_PER_LANG,
    MODELS,
    VALID_QUANTIZATIONS,
    VOICES_REPO_ID,
    ModelSpec,
    VoiceSpec,
    get_model_spec,
    normalize_language_code,
    quant_weight_filename,
    resolve_language,
)

__all__ = [
    "CURATED_ENGLISH_VOICES",
    "MAX_CURATED_VOICES_PER_LANG",
    "MODELS",
    "ModelSpec",
    "VALID_QUANTIZATIONS",
    "VOICES_REPO_ID",
    "VoiceSpec",
    "__version__",
    "get_model_spec",
    "normalize_language_code",
    "quant_weight_filename",
    "resolve_language",
]
