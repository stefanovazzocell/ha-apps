"""Phonon TTS inference engine, PCM conversion, and streaming sentence chunker."""

from __future__ import annotations

import json
import logging
import threading
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import numpy as np

from .catalog import ModelSpec, VoiceSpec, normalize_language_code

_LOGGER = logging.getLogger(__name__)

SAMPLE_RATE = 24000
SAMPLE_WIDTH = 2
CHANNELS = 1
DEFAULT_MAX_BUFFER_CHARS = 240

_SENTENCE_ENDINGS = frozenset(".!?。！？\n")
_CLAUSE_BOUNDARIES = frozenset(",;:—–")


def float32_to_pcm16(samples: np.ndarray) -> bytes:
    """Convert float32 audio samples in [-1.0, 1.0] to signed 16-bit little-endian PCM."""
    arr = np.asarray(samples, dtype=np.float32)
    if arr.size == 0:
        return b""
    finite = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=-1.0)
    clipped = np.clip(finite, -1.0, 1.0)
    pcm16 = (clipped * 32767.0).astype("<i2")
    return pcm16.tobytes()


class SentenceChunker:
    """Buffer streaming text deltas into natural sentence/clause chunks for TTS."""

    def __init__(self, max_buffer_chars: int = DEFAULT_MAX_BUFFER_CHARS) -> None:
        if max_buffer_chars < 1:
            raise ValueError(f"max_buffer_chars must be >= 1, got {max_buffer_chars}")
        self._max_buffer_chars = max_buffer_chars
        self._buffer = ""

    def push(self, delta: str) -> list[str]:
        """Append `delta` and return any complete chunks ready for synthesis."""
        if not delta:
            return []
        self._buffer += delta
        chunks: list[str] = []

        while True:
            split_idx = self._find_sentence_boundary(self._buffer)
            if split_idx is not None:
                chunk = self._buffer[:split_idx].strip()
                self._buffer = self._buffer[split_idx:].lstrip()
                if chunk:
                    chunks.append(chunk)
                continue

            if len(self._buffer) > self._max_buffer_chars:
                forced_idx = self._find_overflow_split(self._buffer)
                chunk = self._buffer[:forced_idx].strip()
                self._buffer = self._buffer[forced_idx:].lstrip()
                if chunk:
                    chunks.append(chunk)
                continue

            break

        return chunks

    def flush(self) -> list[str]:
        """Flush any remaining buffered text at end of stream."""
        remaining = self._buffer.strip()
        self._buffer = ""
        return [remaining] if remaining else []

    def reset(self) -> None:
        """Clear any buffered text."""
        self._buffer = ""

    def _find_sentence_boundary(self, text: str) -> int | None:
        length = len(text)
        for idx, ch in enumerate(text):
            if ch not in _SENTENCE_ENDINGS:
                continue
            if ch == ".":
                prev_is_digit = idx > 0 and text[idx - 1].isdigit()
                if prev_is_digit:
                    # Wait if '.' is at end of buffer so '3.' + '7' stays together.
                    if idx + 1 >= length:
                        return None
                    if text[idx + 1].isdigit():
                        continue
            # Include consecutive sentence-ending punctuation (e.g. '?!', '...')
            end = idx + 1
            while end < length and text[end] in _SENTENCE_ENDINGS:
                end += 1
            return end
        return None

    def _find_overflow_split(self, text: str) -> int:
        limit = self._max_buffer_chars
        for idx in range(limit, 0, -1):
            if text[idx - 1] in _CLAUSE_BOUNDARIES:
                return idx
        for idx in range(limit, 0, -1):
            if text[idx - 1].isspace():
                return idx
        return limit


class PhononEngine:
    """Thread-safe wrapper around `ptts.TTS` for offline Wyoming synthesis."""

    def __init__(
        self,
        model_spec: ModelSpec,
        model_dir: Path,
        active_language: str,
        quant: str = "q8",
        speech_speed: float = 1.0,
        *,
        tts_factory: Callable[..., Any] | None = None,
    ) -> None:
        if not (0.5 <= speech_speed <= 1.5):
            raise ValueError(
                f"speech_speed must be between 0.5 and 1.5, got {speech_speed}"
            )
        self.model_spec = model_spec
        self.model_dir = model_dir
        self.active_language = active_language
        self.quant = quant
        self.speech_speed = speech_speed
        self._duration_delta = round(1.0 - speech_speed, 3)
        self._conditions_supported = True
        self._lock = threading.Lock()

        if tts_factory is None:
            import ptts

            tts_factory = ptts.TTS

        quant_arg = None if quant == "f32" else quant
        self._tts = tts_factory(
            str(model_dir),
            lang=active_language,
            quant=quant_arg,
        )

        raw_rate = getattr(self._tts, "sample_rate", SAMPLE_RATE)
        self.sample_rate: int = (
            raw_rate if isinstance(raw_rate, int) and raw_rate > 0 else SAMPLE_RATE
        )
        self.sample_width: int = SAMPLE_WIDTH
        self.channels: int = CHANNELS

        self._voice_paths: dict[str, str] = {}
        self.voices: list[VoiceSpec] = self._load_voices()
        self._voice_exact: dict[str, str] = {v.name: v.name for v in self.voices}
        self._voice_lower: dict[str, str] = {
            v.name.lower(): v.name for v in self.voices
        }

    def _register_voice_file(self, voice_name: str, voice_path: Path) -> None:
        """Register a local .safetensors voice file with ptts, storing path fallback."""
        add_voice = getattr(self._tts, "add_voice", None)
        if callable(add_voice):
            try:
                add_voice(voice_name, str(voice_path))
                return
            except TypeError:
                try:
                    add_voice(str(voice_path))
                    return
                except Exception as err:
                    _LOGGER.warning(
                        "Failed to register voice %r via add_voice: %s",
                        voice_name,
                        err,
                    )
            except Exception as err:
                _LOGGER.warning(
                    "Failed to register voice %r via add_voice: %s",
                    voice_name,
                    err,
                )
        self._voice_paths[voice_name] = str(voice_path)

    def _load_voices(self) -> list[VoiceSpec]:
        voices_by_key: dict[str, VoiceSpec] = {}
        voices_dir = self.model_dir / "voices"
        manifest_path = voices_dir / "manifest.json"

        if manifest_path.is_file():
            try:
                entries = json.loads(manifest_path.read_text(encoding="utf-8"))
                if isinstance(entries, list):
                    for entry in entries:
                        if not isinstance(entry, dict):
                            continue
                        name = entry.get("name")
                        voice_id = entry.get("voice_id", "")
                        language = entry.get("language", self.active_language)
                        voice_file = entry.get("file")
                        if not isinstance(name, str) or not name.strip():
                            continue
                        if (
                            normalize_language_code(str(language))
                            != self.active_language
                        ):
                            continue
                        clean_name = name.strip()
                        if (
                            isinstance(voice_file, str)
                            and voice_file
                            and Path(voice_file).name == voice_file
                            and "/" not in voice_file
                            and "\\" not in voice_file
                        ):
                            voice_path = voices_dir / voice_file
                            if voice_path.is_file() and not voice_path.is_symlink():
                                self._register_voice_file(clean_name, voice_path)

                        lang_str = str(language or "").strip()
                        description = (
                            f"{clean_name} ({lang_str})" if lang_str else clean_name
                        )
                        voices_by_key[clean_name.lower()] = VoiceSpec(
                            name=clean_name,
                            voice_id=str(voice_id),
                            language=lang_str or self.active_language,
                            description=description,
                        )
            except Exception as err:
                _LOGGER.warning("Failed to parse %s: %s", manifest_path, err)

        runtime_voices = getattr(self._tts, "voices", None) or []
        for raw_name in runtime_voices:
            if not isinstance(raw_name, str) or not raw_name.strip():
                continue
            clean_name = raw_name.strip()
            key = clean_name.lower()
            if key == "default":
                continue
            if key not in voices_by_key:
                lang_str = self.active_language.strip()
                voices_by_key[key] = VoiceSpec(
                    name=clean_name,
                    voice_id=clean_name,
                    language=self.active_language,
                    description=f"{clean_name} ({lang_str})" if lang_str else clean_name,
                )

        if "default" not in voices_by_key:
            lang_str = self.active_language.strip()
            voices_by_key["default"] = VoiceSpec(
                name="default",
                voice_id="default",
                language=self.active_language,
                description=f"Default ({lang_str})" if lang_str else "Default",
            )

        return list(voices_by_key.values())

    def resolve_voice(
        self,
        voice_name: str | None = None,
        language: str | None = None,
    ) -> str | None:
        """Resolve requested voice/language to a ptts voice arg (or None for default)."""
        if voice_name is not None and voice_name.strip():
            requested = voice_name.strip()
            canonical: str | None = None
            if requested in self._voice_exact:
                canonical = self._voice_exact[requested]
            elif requested.lower() in self._voice_lower:
                canonical = self._voice_lower[requested.lower()]

            if canonical is not None:
                if canonical == "default":
                    return None
                return self._voice_paths.get(canonical, canonical)

            _LOGGER.warning(
                "Requested voice %r not found; falling back to default",
                voice_name,
            )

        if language is not None and language.strip():
            norm_lang = normalize_language_code(language)
            for voice in self.voices:
                if (
                    voice.name != "default"
                    and normalize_language_code(voice.language) == norm_lang
                ):
                    return self._voice_paths.get(voice.name, voice.name)

        return None

    def stream_pcm(
        self,
        text: str,
        voice_name: str | None = None,
        language: str | None = None,
    ) -> Iterator[bytes]:
        """Synthesize `text` and yield signed 16-bit PCM byte chunks."""
        if not text or not text.strip():
            return

        resolved_voice = self.resolve_voice(voice_name=voice_name, language=language)
        with self._lock:
            stream_kwargs: dict[str, Any] = {}
            if resolved_voice is not None:
                stream_kwargs["voice"] = resolved_voice
            if self._conditions_supported and abs(self._duration_delta) > 1e-6:
                stream_kwargs["conditions"] = {"duration_delta": self._duration_delta}

            try:
                stream_ctx = self._tts.stream(text, **stream_kwargs)
            except TypeError:
                if "conditions" not in stream_kwargs:
                    raise
                _LOGGER.warning(
                    "Installed ptts does not support 'conditions' parameter; "
                    "ignoring speech_speed"
                )
                self._conditions_supported = False
                stream_kwargs.pop("conditions", None)
                stream_ctx = self._tts.stream(text, **stream_kwargs)

            with stream_ctx as audio:
                for samples in audio:
                    pcm = float32_to_pcm16(samples)
                    if pcm:
                        yield pcm
