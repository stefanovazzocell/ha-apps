"""Tests for Wyoming TTS protocol event handling and concurrency."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Iterator

import pytest

from wyoming.audio import AudioChunk, AudioStart, AudioStop
from wyoming.error import Error
from wyoming.event import Event
from wyoming.info import Describe, Info
from wyoming.tts import (
    Synthesize,
    SynthesizeChunk,
    SynthesizeStart,
    SynthesizeStop,
    SynthesizeStopped,
    SynthesizeVoice,
)

from wyoming_phonon.__main__ import parse_args
from wyoming_phonon.catalog import VoiceSpec, get_model_spec
from wyoming_phonon.handler import MAX_TEXT_LENGTH, PhononEventHandler


class _FakeEngine:
    def __init__(self) -> None:
        self.model_spec = get_model_spec("phonon-31m-en")
        self.active_language = "en"
        self.sample_rate = 24000
        self.sample_width = 2
        self.channels = 1
        self.voices = [
            VoiceSpec(
                name="Freya",
                voice_id="GgfEkEJtxZR7gnpy",
                language="en-GB",
                description="Freya (English, UK)",
            ),
            VoiceSpec(
                name="default",
                voice_id="default",
                language="en",
                description="Default (en)",
            ),
        ]
        self.synthesized: list[tuple[str, str | None, str | None]] = []
        self.fail_on_text: str | None = None
        self.delay_seconds: float = 0.0

    def stream_pcm(
        self,
        text: str,
        voice_name: str | None = None,
        language: str | None = None,
    ) -> Iterator[bytes]:
        self.synthesized.append((text, voice_name, language))
        if self.delay_seconds > 0:
            time.sleep(self.delay_seconds)
        if self.fail_on_text is not None and self.fail_on_text in text:
            raise RuntimeError("simulated synthesis failure")
        yield b"\x01\x00\x02\x00"
        yield b"\x03\x00\x04\x00"


class _RecordingHandler(PhononEventHandler):
    def __init__(
        self,
        engine: _FakeEngine,
        *,
        session_semaphore: asyncio.Semaphore | None = None,
        synthesis_lock: asyncio.Lock | None = None,
        semaphore_timeout: float = 0.05,
    ) -> None:
        super().__init__(
            engine,  # type: ignore[arg-type]
            None,
            None,
            session_semaphore=session_semaphore,
            synthesis_lock=synthesis_lock,
            semaphore_timeout=semaphore_timeout,
        )
        self.emitted: list[Event] = []

    async def write_event(self, event: Event) -> None:
        self.emitted.append(event)


@pytest.mark.asyncio
async def test_describe_returns_info_and_is_lock_free_during_synthesis() -> None:
    engine = _FakeEngine()
    synthesis_lock = asyncio.Lock()
    handler = _RecordingHandler(engine, synthesis_lock=synthesis_lock)

    # Simulate an active synthesis holding synthesis_lock
    await synthesis_lock.acquire()
    try:
        assert await asyncio.wait_for(
            handler.handle_event(Describe().event()), timeout=0.2
        ) is True
    finally:
        synthesis_lock.release()

    assert len(handler.emitted) == 1
    assert Info.is_type(handler.emitted[0].type)
    info = Info.from_event(handler.emitted[0])
    assert len(info.tts) == 1
    tts = info.tts[0]
    assert tts.name == "phonon"
    assert tts.installed is True
    assert tts.supports_synthesize_streaming is True
    voice_names = {v.name for v in tts.voices}
    assert voice_names == {"Freya", "default"}
    freya = next(v for v in tts.voices if v.name == "Freya")
    assert freya.languages == ["en"]


@pytest.mark.asyncio
async def test_non_streaming_synthesize() -> None:
    engine = _FakeEngine()
    handler = _RecordingHandler(engine)

    req = Synthesize(
        text="Hello home.",
        voice=SynthesizeVoice(name="Freya", language="en-GB"),
    )
    assert await handler.handle_event(req.event()) is True

    types = [e.type for e in handler.emitted]
    assert AudioStart.is_type(types[0])
    start = AudioStart.from_event(handler.emitted[0])
    assert (start.rate, start.width, start.channels) == (24000, 2, 1)

    chunks = [AudioChunk.from_event(e) for e in handler.emitted[1:-1]]
    assert len(chunks) == 2
    assert b"".join(c.audio for c in chunks) == b"\x01\x00\x02\x00\x03\x00\x04\x00"
    assert AudioStop.is_type(types[-1])
    assert engine.synthesized == [("Hello home.", "Freya", "en-GB")]


@pytest.mark.asyncio
async def test_streaming_synthesize_ignores_backwards_compat_synthesize() -> None:
    engine = _FakeEngine()
    handler = _RecordingHandler(engine)

    assert await handler.handle_event(
        SynthesizeStart(voice=SynthesizeVoice(name="Freya", language="en")).event()
    ) is True
    assert await handler.handle_event(SynthesizeChunk(text="First ").event()) is True
    assert await handler.handle_event(
        SynthesizeChunk(text="sentence. Second").event()
    ) is True

    # Backwards-compatibility Synthesize sent mid-stream MUST be ignored
    assert await handler.handle_event(
        Synthesize(text="IGNORED FULL TEXT").event()
    ) is True

    assert await handler.handle_event(SynthesizeChunk(text=" sentence.").event()) is True
    assert await handler.handle_event(SynthesizeStop().event()) is True

    audio_starts = [e for e in handler.emitted if AudioStart.is_type(e.type)]
    audio_stops = [e for e in handler.emitted if AudioStop.is_type(e.type)]
    stopped = [e for e in handler.emitted if SynthesizeStopped.is_type(e.type)]
    chunks = [e for e in handler.emitted if AudioChunk.is_type(e.type)]

    assert len(audio_starts) == 1
    assert len(audio_stops) == 1
    assert len(stopped) == 1
    assert len(chunks) == 4  # 2 sentences * 2 chunks each
    assert AudioStart.is_type(handler.emitted[0].type)
    assert AudioStop.is_type(handler.emitted[-2].type)
    assert SynthesizeStopped.is_type(handler.emitted[-1].type)
    assert [t for t, _, _ in engine.synthesized] == [
        "First sentence.",
        "Second sentence.",
    ]


@pytest.mark.asyncio
async def test_empty_streaming_input_emits_synthesize_stopped() -> None:
    engine = _FakeEngine()
    handler = _RecordingHandler(engine)

    assert await handler.handle_event(SynthesizeStart().event()) is True
    assert await handler.handle_event(SynthesizeStop().event()) is True

    assert len(handler.emitted) == 1
    assert SynthesizeStopped.is_type(handler.emitted[0].type)
    assert engine.synthesized == []


@pytest.mark.asyncio
async def test_oversized_text_returns_text_too_long() -> None:
    engine = _FakeEngine()
    handler = _RecordingHandler(engine)
    huge = "a" * (MAX_TEXT_LENGTH + 1)

    # Non-streaming
    assert await handler.handle_event(Synthesize(text=huge).event()) is True
    assert len(handler.emitted) == 1
    assert Error.is_type(handler.emitted[0].type)
    assert Error.from_event(handler.emitted[0]).code == "text-too-long"

    # Streaming
    handler.emitted.clear()
    assert await handler.handle_event(SynthesizeStart().event()) is True
    assert await handler.handle_event(SynthesizeChunk(text=huge).event()) is True
    assert Error.is_type(handler.emitted[-1].type)
    assert Error.from_event(handler.emitted[-1]).code == "text-too-long"
    assert await handler.handle_event(SynthesizeStop().event()) is True
    assert SynthesizeStopped.is_type(handler.emitted[-1].type)


@pytest.mark.asyncio
async def test_busy_semaphore_timeout_returns_server_busy() -> None:
    sem = asyncio.Semaphore(1)
    engine = _FakeEngine()
    h1 = _RecordingHandler(engine, session_semaphore=sem, semaphore_timeout=0.02)
    h2 = _RecordingHandler(engine, session_semaphore=sem, semaphore_timeout=0.02)

    assert await h1.handle_event(SynthesizeStart().event()) is True
    assert sem.locked()

    # Second handler times out on both streaming and non-streaming
    assert await h2.handle_event(Synthesize(text="hi").event()) is True
    assert Error.is_type(h2.emitted[-1].type)
    assert Error.from_event(h2.emitted[-1]).code == "server-busy"

    h2.emitted.clear()
    assert await h2.handle_event(SynthesizeStart().event()) is True
    assert Error.is_type(h2.emitted[-1].type)
    assert Error.from_event(h2.emitted[-1]).code == "server-busy"

    await h1.disconnect()
    assert not sem.locked()


@pytest.mark.asyncio
async def test_synthesis_exception_returns_error_and_resets_state() -> None:
    engine = _FakeEngine()
    engine.fail_on_text = "boom"
    sem = asyncio.Semaphore(1)
    handler = _RecordingHandler(engine, session_semaphore=sem, semaphore_timeout=0.05)

    # Streaming failure emits synthesis-error, ignores trailing Synthesize until SynthesizeStop
    assert await handler.handle_event(SynthesizeStart().event()) is True
    assert await handler.handle_event(SynthesizeChunk(text="go boom.").event()) is True
    assert Error.is_type(handler.emitted[-1].type)
    assert Error.from_event(handler.emitted[-1]).code == "synthesis-error"
    assert not sem.locked()

    # Trailing backwards-compat Synthesize while stream is failed must be ignored
    assert await handler.handle_event(Synthesize(text="ignored").event()) is True
    assert await handler.handle_event(SynthesizeStop().event()) is True
    assert SynthesizeStopped.is_type(handler.emitted[-1].type)

    # Subsequent request succeeds cleanly
    handler.emitted.clear()
    assert await handler.handle_event(Synthesize(text="all good.").event()) is True
    assert AudioStart.is_type(handler.emitted[0].type)
    assert AudioStop.is_type(handler.emitted[-1].type)
    assert not sem.locked()


def test_cli_parse_args_speech_speed_validation() -> None:
    assert parse_args([]).speech_speed == 1.0
    assert parse_args(["--speech-speed", "0.5"]).speech_speed == 0.5
    assert parse_args(["--speech-speed", "1.5"]).speech_speed == 1.5

    for bad in ("0.49", "1.51", "nan", "abc"):
        with pytest.raises(SystemExit):
            parse_args(["--speech-speed", bad])
