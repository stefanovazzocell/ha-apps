"""Tests for PhononEngine, PCM16 conversion, and SentenceChunker."""

from __future__ import annotations

import json
import struct
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from wyoming_phonon.catalog import get_model_spec
from wyoming_phonon.engine import PhononEngine, SentenceChunker, float32_to_pcm16


class _FakeStreamContext:
    def __init__(self, chunks: list[np.ndarray], on_enter=None, on_exit=None) -> None:
        self._chunks = chunks
        self._on_enter = on_enter
        self._on_exit = on_exit

    def __enter__(self):
        if self._on_enter is not None:
            self._on_enter()
        return iter(self._chunks)

    def __exit__(self, exc_type, exc, tb) -> None:
        if self._on_exit is not None:
            self._on_exit()
        return None


class _FakeTTS:
    def __init__(self, model: str, *, lang: str, quant: str | None) -> None:
        self.init_kwargs = {"lang": lang, "model": model, "quant": quant}
        self.sample_rate = 24000
        self.voices = ["default", "Alloy"]
        self.added_voices: list[tuple[str, str]] = []
        self.calls: list[tuple[str, str | None, dict]] = []
        self._active = 0
        self.max_concurrent = 0
        self._guard = threading.Lock()
        self.stream_delay = 0.0
        self.chunks = [
            np.array([0.0, 0.5, -0.5], dtype=np.float32),
            np.array([1.0, -1.0], dtype=np.float32),
        ]

    def add_voice(self, name: str, path: str) -> None:
        self.added_voices.append((name, path))

    def stream(self, text: str, voice: str | None = None, **kwargs):
        self.calls.append((text, voice, kwargs))

        def _enter() -> None:
            with self._guard:
                self._active += 1
                if self._active > self.max_concurrent:
                    self.max_concurrent = self._active
            if self.stream_delay > 0:
                time.sleep(self.stream_delay)

        def _exit() -> None:
            with self._guard:
                self._active -= 1

        return _FakeStreamContext(self.chunks, on_enter=_enter, on_exit=_exit)


@pytest.mark.parametrize(
    ("quant", "expected_quant_arg"),
    [
        ("q8", "q8"),
        ("q4k", "q4k"),
        ("f32", None),
    ],
)
def test_engine_init_quant_mapping(
    tmp_path: Path, quant: str, expected_quant_arg: str | None
) -> None:
    created: list[_FakeTTS] = []

    def factory(model: str, **kwargs) -> _FakeTTS:
        inst = _FakeTTS(model, **kwargs)
        created.append(inst)
        return inst

    spec = get_model_spec("phonon-31m-en")
    engine = PhononEngine(
        model_spec=spec,
        model_dir=tmp_path,
        active_language="en",
        quant=quant,
        tts_factory=factory,
    )

    assert len(created) == 1
    assert created[0].init_kwargs == {
        "lang": "en",
        "model": str(tmp_path),
        "quant": expected_quant_arg,
    }
    assert engine.sample_rate == 24000
    assert engine.sample_width == 2
    assert engine.channels == 1


def test_engine_voices_manifest_and_resolve_voice(tmp_path: Path) -> None:
    voices_dir = tmp_path / "voices"
    voices_dir.mkdir(parents=True)
    (voices_dir / "Freya.safetensors").write_bytes(b"freya")
    (voices_dir / "Camille.safetensors").write_bytes(b"camille")
    manifest = [
        {
            "name": "Freya",
            "voice_id": "GgfEkEJtxZR7gnpy",
            "language": "en-GB",
            "description": "Freya (English, UK)",
            "file": "Freya.safetensors",
        },
        {
            "name": "Camille",
            "voice_id": "fr_id",
            "language": "fr-FR",
            "description": "Camille (French)",
            "file": "Camille.safetensors",
        },
    ]
    (voices_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    created: list[_FakeTTS] = []

    def factory(model: str, **kw) -> _FakeTTS:
        inst = _FakeTTS(model, **kw)
        created.append(inst)
        return inst

    spec = get_model_spec("phonon-40m-multilingual")
    engine = PhononEngine(
        model_spec=spec,
        model_dir=tmp_path,
        active_language="en",
        quant="q8",
        tts_factory=factory,
    )

    # Curated voices are filtered to active_language ("en") and registered via add_voice
    voice_names = {v.name for v in engine.voices}
    assert {"Freya", "default", "Alloy"} == voice_names
    assert created[0].added_voices == [("Freya", str(voices_dir / "Freya.safetensors"))]

    # Long cached descriptions in manifest.json are overridden with clean "Name (locale)"
    by_name = {v.name: v for v in engine.voices}
    assert by_name["Freya"].description == "Freya (en-GB)"
    assert by_name["default"].description == "Default (en)"
    assert by_name["Alloy"].description == "Alloy (en)"

    # Exact match
    assert engine.resolve_voice(voice_name="Freya") == "Freya"
    # Case-insensitive match
    assert engine.resolve_voice(voice_name="freya") == "Freya"
    assert engine.resolve_voice(voice_name="ALLOY") == "Alloy"
    # Language match when voice_name omitted or unknown
    assert engine.resolve_voice(language="en-GB") == "Freya"
    assert engine.resolve_voice(voice_name="Missing", language="en") == "Freya"
    # Default or unknown voice & unknown language resolves to None
    assert engine.resolve_voice(voice_name="default") is None
    assert engine.resolve_voice(voice_name="Missing", language="ja") is None
    assert engine.resolve_voice() is None


def test_float32_to_pcm16_clipping_scaling_and_endianness() -> None:
    assert float32_to_pcm16(np.array([], dtype=np.float32)) == b""

    samples = np.array(
        [-1.5, -1.0, 0.0, 0.5, 1.0, 2.0, np.nan, np.inf, -np.inf],
        dtype=np.float32,
    )
    pcm = float32_to_pcm16(samples)
    assert len(pcm) == len(samples) * 2

    unpacked = struct.unpack("<9h", pcm)
    assert unpacked[0] == -32767
    assert unpacked[1] == -32767
    assert unpacked[2] == 0
    assert unpacked[3] == int(0.5 * 32767.0)
    assert unpacked[4] == 32767
    assert unpacked[5] == 32767
    assert unpacked[6] == 0  # NaN -> 0.0
    assert unpacked[7] == 32767  # +Inf -> 1.0
    assert unpacked[8] == -32767  # -Inf -> -1.0


def test_stream_pcm_yields_chunks_and_serializes_with_lock(tmp_path: Path) -> None:
    fake_tts = _FakeTTS(str(tmp_path), lang="en", quant="q8")
    fake_tts.stream_delay = 0.03

    engine = PhononEngine(
        model_spec=get_model_spec("phonon-31m-en"),
        model_dir=tmp_path,
        active_language="en",
        quant="q8",
        tts_factory=lambda model, **kw: fake_tts,
    )

    # Empty / whitespace text yields nothing and does not invoke TTS
    assert list(engine.stream_pcm("   ")) == []
    assert fake_tts.calls == []

    # Concurrent calls must be serialized by engine._lock
    results: list[list[bytes]] = []
    errors: list[BaseException] = []

    def _run(text: str) -> None:
        try:
            results.append(list(engine.stream_pcm(text, voice_name="Alloy")))
        except BaseException as exc:  # pragma: no cover
            errors.append(exc)

    t1 = threading.Thread(target=_run, args=("Hello one.",))
    t2 = threading.Thread(target=_run, args=("Hello two.",))
    t1.start()
    t2.start()
    t1.join()
    t2.join()

    assert not errors
    assert len(results) == 2
    assert fake_tts.max_concurrent == 1
    assert all(len(r) == 2 for r in results)
    assert struct.unpack("<3h", results[0][0]) == (0, int(0.5 * 32767.0), -int(0.5 * 32767.0))


def test_sentence_chunker_boundaries_decimals_overflow_and_flush() -> None:
    chunker = SentenceChunker()
    assert chunker.push("Hello world. How are you? Great!\nNext") == [
        "Hello world.",
        "How are you?",
        "Great!",
    ]
    assert chunker.push(" line。") == ["Next line。"]
    assert chunker.flush() == []

    # Decimals like 3.7 must not split even across delta boundaries
    assert chunker.push("Pi is 3.") == []
    assert chunker.push("7 or so.") == ["Pi is 3.7 or so."]

    # Overflow > 240 chars splits on clause boundary or whitespace
    small_chunker = SentenceChunker(max_buffer_chars=25)
    out = small_chunker.push("First clause, then second")
    assert out == []
    out2 = small_chunker.push(" part")
    assert out2 == ["First clause,"]
    assert small_chunker.flush() == ["then second part"]

    # Hard split when no clause boundary or whitespace exists
    word_chunker = SentenceChunker(max_buffer_chars=10)
    assert word_chunker.push("abcdefghijklmno") == ["abcdefghij"]
    assert word_chunker.flush() == ["klmno"]


@pytest.mark.parametrize(
    ("speech_speed", "expected_conditions"),
    [
        (1.0, {}),
        (1.3, {"conditions": {"duration_delta": -0.3}}),
        (0.7, {"conditions": {"duration_delta": 0.3}}),
    ],
)
def test_engine_speech_speed_conditions(
    tmp_path: Path, speech_speed: float, expected_conditions: dict
) -> None:
    fake_tts = _FakeTTS(str(tmp_path), lang="en", quant="q8")
    engine = PhononEngine(
        model_spec=get_model_spec("phonon-31m-en"),
        model_dir=tmp_path,
        active_language="en",
        quant="q8",
        speech_speed=speech_speed,
        tts_factory=lambda model, **kw: fake_tts,
    )
    list(engine.stream_pcm("Hello."))
    assert len(fake_tts.calls) == 1
    assert fake_tts.calls[0][2] == expected_conditions


def test_engine_speech_speed_validation_and_typeerror_fallback(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="speech_speed"):
        PhononEngine(
            model_spec=get_model_spec("phonon-31m-en"),
            model_dir=tmp_path,
            active_language="en",
            quant="q8",
            speech_speed=1.6,
            tts_factory=lambda model, **kw: _FakeTTS(model, **kw),
        )

    class _LegacyTTS(_FakeTTS):
        def stream(self, text: str, voice: str | None = None):
            self.calls.append((text, voice, {}))
            return _FakeStreamContext(self.chunks)

    legacy_tts = _LegacyTTS(str(tmp_path), lang="en", quant="q8")
    engine = PhononEngine(
        model_spec=get_model_spec("phonon-31m-en"),
        model_dir=tmp_path,
        active_language="en",
        quant="q8",
        speech_speed=1.3,
        tts_factory=lambda model, **kw: legacy_tts,
    )
    chunks = list(engine.stream_pcm("Hello."))
    assert len(chunks) == 2
    assert len(legacy_tts.calls) == 1
