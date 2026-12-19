"""Tests for Phonon model, quantization, language, and curated voice catalog."""

from __future__ import annotations

import pytest

from wyoming_phonon.catalog import (
    CURATED_ENGLISH_VOICES,
    MODELS,
    VALID_QUANTIZATIONS,
    get_model_spec,
    normalize_language_code,
    quant_weight_filename,
    resolve_language,
)

EXPECTED_40M_LANGS = (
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


def test_catalog_contains_all_17_models_and_licenses() -> None:
    assert len(MODELS) == 17

    default_model = MODELS["phonon-31m-en"]
    assert default_model.repo_id == "gradium/phonon-31m-en"
    assert default_model.license == "Apache-2.0"
    assert default_model.gated is False
    assert default_model.languages == ("en",)
    assert default_model.default_language == "en"

    multi = MODELS["phonon-40m-multilingual"]
    assert multi.repo_id == "gradium/phonon-40m-multilingual"
    assert multi.license == "CC-BY-NC-4.0"
    assert multi.gated is True
    assert multi.languages == ("en", "fr", "de", "es", "pt")
    assert multi.default_language == "en"

    for lang in EXPECTED_40M_LANGS:
        model_id = f"phonon-40m-{lang}"
        assert model_id in MODELS
        spec = MODELS[model_id]
        assert spec.repo_id == f"gradium/phonon-40m-{lang}"
        assert spec.license == "CC-BY-NC-4.0"
        assert spec.gated is True
        assert spec.languages == (lang,)
        assert spec.default_language == lang


def test_get_model_spec_valid_and_invalid() -> None:
    assert get_model_spec("phonon-31m-en").id == "phonon-31m-en"
    assert get_model_spec("phonon-40m-fr").default_language == "fr"
    with pytest.raises(ValueError, match="Unsupported model"):
        get_model_spec("phonon-99m-xx")


def test_quant_weight_filename() -> None:
    assert VALID_QUANTIZATIONS == ("q8", "q4k", "f32")
    assert quant_weight_filename("q8") == "model.q8.gguf"
    assert quant_weight_filename("q4k") == "model.q4k.gguf"
    assert quant_weight_filename("f32") == "model.safetensors"
    with pytest.raises(ValueError, match="Unsupported quantization"):
        quant_weight_filename("q2")


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("en-US", "en"),
        ("en_GB", "en"),
        ("FR", "fr"),
        ("  pt_BR ", "pt"),
        ("ja", "ja"),
        ("", ""),
        ("   ", ""),
    ],
)
def test_normalize_language_code(raw: str, expected: str) -> None:
    assert normalize_language_code(raw) == expected


def test_resolve_language() -> None:
    en_model = get_model_spec("phonon-31m-en")
    multi_model = get_model_spec("phonon-40m-multilingual")

    assert resolve_language(en_model, "auto") == "en"
    assert resolve_language(en_model, "AUTO") == "en"
    assert resolve_language(en_model, "") == "en"
    assert resolve_language(en_model, "en-US") == "en"
    assert resolve_language(en_model, "en_GB") == "en"

    assert resolve_language(multi_model, "auto") == "en"
    assert resolve_language(multi_model, "fr-FR") == "fr"
    assert resolve_language(multi_model, "PT_br") == "pt"

    with pytest.raises(ValueError, match="not supported by model"):
        resolve_language(en_model, "fr")
    with pytest.raises(ValueError, match="not supported by model"):
        resolve_language(multi_model, "ja")


def test_curated_english_voices_metadata() -> None:
    assert len(CURATED_ENGLISH_VOICES) == 7
    names = {v.name for v in CURATED_ENGLISH_VOICES}
    assert {"Freya", "Maeve", "Pippa", "Zoey", "Juniper", "Everly", "Harper"} == names
    for voice in CURATED_ENGLISH_VOICES:
        assert voice.voice_id
        assert voice.language.startswith("en-")
