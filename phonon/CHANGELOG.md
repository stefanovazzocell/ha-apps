# Changelog

## 0.1.0

- Initial release with Gradium Phonon TTS (`phonon-31m-en` and gated `phonon-40m-*` models) over the Wyoming protocol.
- Supports both standard `Synthesize` and streaming `SynthesizeStart`/`SynthesizeChunk`/`SynthesizeStop` synthesis for low-latency LLM/Assist playback.
- Supports `q8`, `q4k`, and `f32` quantizations, automatic Supervisor discovery, and hardened non-root execution under AppArmor.
