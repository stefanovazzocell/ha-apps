"""Wyoming protocol event handler for Phonon TTS."""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from typing import Literal

from wyoming.audio import AudioChunk, AudioStart, AudioStop
from wyoming.error import Error
from wyoming.event import Event
from wyoming.info import Attribution, Describe, Info, TtsProgram, TtsVoice
from wyoming.server import AsyncEventHandler
from wyoming.tts import (
    Synthesize,
    SynthesizeChunk,
    SynthesizeStart,
    SynthesizeStop,
    SynthesizeStopped,
)

from . import __version__
from .catalog import VOICES_REPO_ID
from .engine import PhononEngine, SentenceChunker

_LOGGER = logging.getLogger(__name__)

MAX_TEXT_LENGTH = 10_000
DEFAULT_SEMAPHORE_TIMEOUT_SECONDS = 15.0
DEFAULT_WRITE_TIMEOUT_SECONDS = 10.0
DEFAULT_STREAM_TIMEOUT_SECONDS = 120.0


class PhononEventHandler(AsyncEventHandler):
    """Handle Wyoming TTS events for a single client connection."""

    def __init__(
        self,
        engine: PhononEngine,
        *args,
        session_semaphore: asyncio.Semaphore | None = None,
        synthesis_lock: asyncio.Lock | None = None,
        semaphore_timeout: float = DEFAULT_SEMAPHORE_TIMEOUT_SECONDS,
        write_timeout: float = DEFAULT_WRITE_TIMEOUT_SECONDS,
        stream_timeout: float = DEFAULT_STREAM_TIMEOUT_SECONDS,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.engine = engine
        self._session_semaphore = session_semaphore
        self._synthesis_lock = synthesis_lock or asyncio.Lock()
        self._semaphore_timeout = semaphore_timeout
        self._write_timeout = write_timeout
        self._stream_timeout = stream_timeout

        self._semaphore_acquired = False
        self._stream_state: Literal["idle", "active", "failed"] = "idle"
        self._audio_started = False
        self._stream_voice: str | None = None
        self._stream_language: str | None = None
        self._stream_total_chars = 0
        self._chunker = SentenceChunker()
        self._cancel_event = threading.Event()
        self._disconnected = False
        self._stream_idle_task: asyncio.Task[None] | None = None
        self._last_stream_activity = 0.0

    def _release_semaphore(self) -> None:
        if self._semaphore_acquired and self._session_semaphore is not None:
            self._semaphore_acquired = False
            self._session_semaphore.release()

    def _cancel_stream_timer(self) -> None:
        task = self._stream_idle_task
        self._stream_idle_task = None
        if task is not None and task is not asyncio.current_task() and not task.done():
            task.cancel()

    def _arm_stream_timer(self) -> None:
        self._last_stream_activity = asyncio.get_running_loop().time()
        if (
            self._stream_timeout > 0
            and self._stream_state == "active"
            and (self._stream_idle_task is None or self._stream_idle_task.done())
        ):
            self._stream_idle_task = asyncio.create_task(self._stream_idle_watchdog())

    async def _stream_idle_watchdog(self) -> None:
        loop = asyncio.get_running_loop()
        try:
            while self._stream_state == "active":
                remaining = (
                    self._last_stream_activity + self._stream_timeout
                ) - loop.time()
                if remaining <= 0:
                    break
                await asyncio.sleep(remaining)
        except asyncio.CancelledError:
            return

        if self._stream_state != "active":
            return

        _LOGGER.warning(
            "Streaming TTS session timed out after %.1fs of inactivity",
            self._stream_timeout,
        )
        self._fail_streaming_state()
        try:
            await self._write_event(
                Error(
                    text=f"Streaming session timed out after {self._stream_timeout:g}s",
                    code="stream-timeout",
                ).event()
            )
        except Exception:
            _LOGGER.debug("Failed to send stream-timeout error event", exc_info=True)

    def _reset_streaming_state(self) -> None:
        self._cancel_stream_timer()
        self._stream_state = "idle"
        self._audio_started = False
        self._stream_voice = None
        self._stream_language = None
        self._stream_total_chars = 0
        self._chunker.reset()
        self._release_semaphore()

    def _fail_streaming_state(self) -> None:
        self._cancel_stream_timer()
        self._stream_state = "failed"
        self._audio_started = False
        self._stream_voice = None
        self._stream_language = None
        self._stream_total_chars = 0
        self._chunker.reset()
        self._release_semaphore()

    async def _write_event(self, event: Event) -> None:
        await asyncio.wait_for(
            self.write_event(event),
            timeout=self._write_timeout,
        )

    async def _acquire_semaphore(self) -> bool:
        if self._session_semaphore is None or self._semaphore_acquired:
            return True
        try:
            await asyncio.wait_for(
                self._session_semaphore.acquire(),
                timeout=self._semaphore_timeout,
            )
            self._semaphore_acquired = True
            return True
        except asyncio.TimeoutError:
            _LOGGER.warning("Rejecting TTS request: maximum concurrent sessions reached")
            await self._write_event(
                Error(
                    text="Server busy: maximum concurrent sessions reached",
                    code="server-busy",
                ).event()
            )
            return False

    async def disconnect(self) -> None:
        """Cancel any in-flight synthesis and release session resources."""
        self._disconnected = True
        self._cancel_event.set()
        self._reset_streaming_state()
        await super().disconnect()

    async def handle_event(self, event: Event) -> bool:
        """Process an incoming Wyoming event. Return False to close connection."""
        if Describe.is_type(event.type):
            info = self._build_info()
            await self._write_event(info.event())
            return True

        if SynthesizeStart.is_type(event.type):
            await self._handle_synthesize_start(SynthesizeStart.from_event(event))
            return True

        if SynthesizeChunk.is_type(event.type):
            await self._handle_synthesize_chunk(SynthesizeChunk.from_event(event))
            return True

        if SynthesizeStop.is_type(event.type):
            await self._handle_synthesize_stop()
            return True

        if Synthesize.is_type(event.type):
            if self._stream_state != "idle":
                return True
            await self._handle_synthesize(Synthesize.from_event(event))
            return True

        return True

    async def _handle_synthesize(self, synthesize: Synthesize) -> None:
        text = synthesize.text or ""
        if len(text) > MAX_TEXT_LENGTH:
            await self._write_event(
                Error(
                    text=f"Text length {len(text)} exceeds maximum of {MAX_TEXT_LENGTH} characters",
                    code="text-too-long",
                ).event()
            )
            return

        if not await self._acquire_semaphore():
            return

        voice_name = synthesize.voice.name if synthesize.voice else None
        language = synthesize.voice.language if synthesize.voice else None
        if not self._disconnected:
            self._cancel_event.clear()

        try:
            await self._write_event(
                AudioStart(
                    rate=self.engine.sample_rate,
                    width=self.engine.sample_width,
                    channels=self.engine.channels,
                ).event()
            )
            if text.strip():
                await self._stream_text_chunks(text, voice_name, language)
            await self._write_event(AudioStop().event())
        except asyncio.CancelledError:
            self._cancel_event.set()
            raise
        except Exception as err:
            _LOGGER.exception("Error during TTS synthesis")
            await self._write_event(
                Error(text=str(err), code="synthesis-error").event()
            )
        finally:
            self._release_semaphore()

    async def _handle_synthesize_start(self, start: SynthesizeStart) -> None:
        self._reset_streaming_state()
        if not await self._acquire_semaphore():
            self._stream_state = "failed"
            return

        if not self._disconnected:
            self._cancel_event.clear()
        self._stream_state = "active"
        self._audio_started = False
        self._stream_voice = start.voice.name if start.voice else None
        self._stream_language = start.voice.language if start.voice else None
        self._stream_total_chars = 0
        self._chunker.reset()
        self._arm_stream_timer()

    async def _handle_synthesize_chunk(self, chunk: SynthesizeChunk) -> None:
        if self._stream_state != "active":
            return

        self._last_stream_activity = asyncio.get_running_loop().time()
        delta = chunk.text or ""
        if self._stream_total_chars + len(delta) > MAX_TEXT_LENGTH:
            self._fail_streaming_state()
            await self._write_event(
                Error(
                    text=f"Streaming text length exceeds maximum of {MAX_TEXT_LENGTH} characters",
                    code="text-too-long",
                ).event()
            )
            return

        self._stream_total_chars += len(delta)
        try:
            for sentence in self._chunker.push(delta):
                await self._emit_streaming_sentence(sentence)
        except asyncio.CancelledError:
            self._cancel_event.set()
            self._fail_streaming_state()
            raise
        except Exception as err:
            _LOGGER.exception("Error during streaming TTS chunk synthesis")
            self._fail_streaming_state()
            await self._write_event(
                Error(text=str(err), code="synthesis-error").event()
            )
        else:
            self._last_stream_activity = asyncio.get_running_loop().time()

    async def _handle_synthesize_stop(self) -> None:
        if self._stream_state != "active":
            self._reset_streaming_state()
            await self._write_event(SynthesizeStopped().event())
            return

        self._cancel_stream_timer()
        try:
            for sentence in self._chunker.flush():
                await self._emit_streaming_sentence(sentence)

            if self._audio_started:
                await self._write_event(AudioStop().event())
        except asyncio.CancelledError:
            self._cancel_event.set()
            raise
        except Exception as err:
            _LOGGER.exception("Error during streaming TTS stop")
            await self._write_event(
                Error(text=str(err), code="synthesis-error").event()
            )
        finally:
            self._reset_streaming_state()
            await self._write_event(SynthesizeStopped().event())

    async def _emit_streaming_sentence(self, sentence: str) -> None:
        if not sentence.strip():
            return
        if not self._audio_started:
            await self._write_event(
                AudioStart(
                    rate=self.engine.sample_rate,
                    width=self.engine.sample_width,
                    channels=self.engine.channels,
                ).event()
            )
            self._audio_started = True
        await self._stream_text_chunks(
            sentence,
            self._stream_voice,
            self._stream_language,
        )

    async def _stream_text_chunks(
        self,
        text: str,
        voice_name: str | None,
        language: str | None,
    ) -> None:
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[bytes | BaseException | None] = asyncio.Queue()

        def _worker() -> None:
            try:
                for pcm in self.engine.stream_pcm(
                    text,
                    voice_name=voice_name,
                    language=language,
                ):
                    if self._cancel_event.is_set():
                        break
                    loop.call_soon_threadsafe(queue.put_nowait, pcm)
            except BaseException as exc:
                loop.call_soon_threadsafe(queue.put_nowait, exc)
            finally:
                loop.call_soon_threadsafe(queue.put_nowait, None)

        if not self._disconnected:
            self._cancel_event.clear()

        async with self._synthesis_lock:
            start_time = time.monotonic()
            ttfa_ms: float | None = None
            chunk_count = 0
            worker_task = asyncio.create_task(asyncio.to_thread(_worker))
            finished_cleanly = False
            try:
                while True:
                    item = await asyncio.wait_for(
                        queue.get(),
                        timeout=self._stream_timeout,
                    )
                    if item is None:
                        finished_cleanly = True
                        break
                    if isinstance(item, BaseException):
                        raise item
                    if ttfa_ms is None:
                        ttfa_ms = (time.monotonic() - start_time) * 1000.0
                    chunk_count += 1
                    await self._write_event(
                        AudioChunk(
                            audio=item,
                            rate=self.engine.sample_rate,
                            width=self.engine.sample_width,
                            channels=self.engine.channels,
                        ).event()
                    )
            finally:
                if not finished_cleanly and not worker_task.done():
                    self._cancel_event.set()
                await worker_task

            total_ms = (time.monotonic() - start_time) * 1000.0
            _LOGGER.debug(
                "Synthesized %d chars into %d audio chunk(s) (ttfa=%.1fms, total=%.1fms)",
                len(text),
                chunk_count,
                ttfa_ms if ttfa_ms is not None else total_ms,
                total_ms,
            )

    def _build_info(self) -> Info:
        active_langs = [self.engine.active_language]
        tts_voices: list[TtsVoice] = [
            TtsVoice(
                name=voice.name,
                description=voice.description,
                attribution=Attribution(
                    name="Gradium",
                    url=f"https://huggingface.co/{VOICES_REPO_ID}",
                ),
                installed=True,
                version=__version__,
                languages=active_langs,
            )
            for voice in self.engine.voices
        ]

        return Info(
            tts=[
                TtsProgram(
                    name="phonon",
                    description=self.engine.model_spec.description,
                    attribution=Attribution(
                        name="Gradium",
                        url=f"https://huggingface.co/{self.engine.model_spec.repo_id}",
                    ),
                    installed=True,
                    version=__version__,
                    supports_synthesize_streaming=True,
                    voices=tts_voices,
                )
            ]
        )
