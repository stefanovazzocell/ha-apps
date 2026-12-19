"""Model, quantization, language, and curated voice catalog for Phonon TTS."""

from __future__ import annotations

from dataclasses import dataclass

VOICES_REPO_ID = "gradium/phonon-voices"
MAX_CURATED_VOICES_PER_LANG = 6
VALID_QUANTIZATIONS: tuple[str, ...] = ("q8", "q4k", "f32")

_QUANT_WEIGHT_FILENAMES: dict[str, str] = {
    "q8": "model.q8.gguf",
    "q4k": "model.q4k.gguf",
    "f32": "model.safetensors",
}

_LANGUAGE_NAMES: dict[str, str] = {
    "en": "English",
    "fr": "French",
    "de": "German",
    "es": "Spanish",
    "pt": "Portuguese",
    "ar": "Arabic",
    "nl": "Dutch",
    "fi": "Finnish",
    "hi": "Hindi",
    "it": "Italian",
    "ja": "Japanese",
    "ko": "Korean",
    "no": "Norwegian",
    "pl": "Polish",
    "sv": "Swedish",
}


@dataclass(frozen=True, slots=True)
class ModelSpec:
    """Metadata for a supported Gradium Phonon model."""

    id: str
    repo_id: str
    revision: str
    license: str
    gated: bool
    languages: tuple[str, ...]
    default_language: str
    description: str


@dataclass(frozen=True, slots=True)
class VoiceSpec:
    """Metadata for a curated Phonon voice embedding."""

    name: str
    voice_id: str
    language: str
    description: str


CURATED_ENGLISH_VOICES: tuple[VoiceSpec, ...] = (
    VoiceSpec(
        name="Freya",
        voice_id="GgfEkEJtxZR7gnpy",
        language="en-GB",
        description="Freya (English, UK)",
    ),
    VoiceSpec(
        name="Maeve",
        voice_id="6PWnV0Nq4wu7RVBT",
        language="en-GB",
        description="Maeve (English, UK)",
    ),
    VoiceSpec(
        name="Pippa",
        voice_id="uem82D50GRv2Dwma",
        language="en-GB",
        description="Pippa (English, UK)",
    ),
    VoiceSpec(
        name="Zoey",
        voice_id="NbpkqMVS3CJeq2j8",
        language="en-US",
        description="Zoey (English, US)",
    ),
    VoiceSpec(
        name="Juniper",
        voice_id="NIWIOv5vTi5eRMj8",
        language="en-US",
        description="Juniper (English, US)",
    ),
    VoiceSpec(
        name="Everly",
        voice_id="vjFyp2BcCyTlUmYb",
        language="en-US",
        description="Everly (English, US)",
    ),
    VoiceSpec(
        name="Harper",
        voice_id="4SZHfMpw-p46Ywgs",
        language="en-US",
        description="Harper (English, US)",
    ),
)

_PER_LANG_40M_CODES: tuple[str, ...] = (
    "en",
    "fr",
    "de",
    "es",
    "pt",
    "ar",
    "nl",
    "fi",
    "hi",
    "it",
    "ja",
    "ko",
    "no",
    "pl",
    "sv",
)


def _build_models() -> dict[str, ModelSpec]:
    models: dict[str, ModelSpec] = {
        "phonon-31m-en": ModelSpec(
            id="phonon-31m-en",
            repo_id="gradium/phonon-31m-en",
            revision="main",
            license="Apache-2.0",
            gated=False,
            languages=("en",),
            default_language="en",
            description="Gradium Phonon 31M English-only TTS model (Apache-2.0)",
        ),
        "phonon-40m-multilingual": ModelSpec(
            id="phonon-40m-multilingual",
            repo_id="gradium/phonon-40m-multilingual",
            revision="main",
            license="CC-BY-NC-4.0",
            gated=True,
            languages=("en", "fr", "de", "es", "pt"),
            default_language="en",
            description=(
                "Gradium Phonon 40M Multilingual TTS model for EN/FR/DE/ES/PT "
                "(CC-BY-NC-4.0)"
            ),
        ),
    }

    for lang in _PER_LANG_40M_CODES:
        model_id = f"phonon-40m-{lang}"
        lang_name = _LANGUAGE_NAMES[lang]
        models[model_id] = ModelSpec(
            id=model_id,
            repo_id=f"gradium/phonon-40m-{lang}",
            revision="main",
            license="CC-BY-NC-4.0",
            gated=True,
            languages=(lang,),
            default_language=lang,
            description=f"Gradium Phonon 40M {lang_name} TTS model (CC-BY-NC-4.0)",
        )

    return models


MODELS: dict[str, ModelSpec] = _build_models()


def get_model_spec(model_id: str) -> ModelSpec:
    """Return the ModelSpec for `model_id`, raising ValueError if unknown."""
    spec = MODELS.get(model_id)
    if spec is None:
        raise ValueError(
            f"Unsupported model {model_id!r}; expected one of {list(MODELS)}"
        )
    return spec


def quant_weight_filename(quant: str) -> str:
    """Return the expected weight filename for a quantization mode."""
    filename = _QUANT_WEIGHT_FILENAMES.get(quant)
    if filename is None:
        raise ValueError(
            f"Unsupported quantization {quant!r}; expected one of {VALID_QUANTIZATIONS}"
        )
    return filename


def normalize_language_code(lang: str) -> str:
    """Normalize a BCP-47 / locale code (e.g. 'en-US' or 'en_US') to base ISO code."""
    cleaned = lang.strip().lower().replace("_", "-")
    if not cleaned:
        return ""
    return cleaned.split("-", 1)[0]


def resolve_language(model_spec: ModelSpec, configured_language: str) -> str:
    """Resolve the active language for `model_spec` from user configuration."""
    cleaned = configured_language.strip()
    if not cleaned or cleaned.lower() == "auto":
        return model_spec.default_language

    normalized = normalize_language_code(cleaned)
    if normalized not in model_spec.languages:
        raise ValueError(
            f"Language {configured_language!r} is not supported by model "
            f"{model_spec.id!r}; supported languages: {list(model_spec.languages)}"
        )
    return normalized
