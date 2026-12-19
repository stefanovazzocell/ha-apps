# Home Assistant App: Phonon Text-to-Speech

Fast, streaming, on-device text-to-speech powered by [Gradium's Phonon][phonon] models (`ptts`) and the [Wyoming Protocol][wyoming].

## Features

- **Streaming & standard TTS**: Supports both Wyoming `Synthesize` and streaming `SynthesizeStart` / `SynthesizeChunk` / `SynthesizeStop` events so Assist / LLM responses begin speaking as soon as the first sentence is ready.
- **Lightweight on-device inference**: Powered by `ptts` (Rust/candle GGUF runtime, no PyTorch) with `q8` and `q4k` quantized weights for Raspberry Pi (`aarch64`) and `amd64` (AVX2 required on `x86_64`).
- **Offline after initial download**: Missing model and voice files are downloaded once at startup into `/data` and served locally with zero per-request network calls.
- **Hardened runtime**: Runs the TTS service as an unprivileged `phonon` user inside a multi-stage container confined by a custom AppArmor profile. Port `10200/tcp` speaks unauthenticated Wyoming Protocol and should only be exposed on trusted local/LAN networks.

## Model Licenses & Gated Access

- **Apache 2.0 (Default)**: `phonon-31m-en` (`gradium/phonon-31m-en`) and the voice presets (`gradium/phonon-voices`) are licensed under **Apache 2.0**. Commercial and personal use are permitted, and no Hugging Face token is required.
- **CC BY-NC 4.0 (Gated 40M Models)**: `phonon-40m-multilingual` and all single-language `phonon-40m-*` models (`en`, `fr`, `de`, `es`, `pt`, `ar`, `nl`, `fi`, `hi`, `it`, `ja`, `ko`, `no`, `pl`, `sv`) are licensed under **CC BY-NC 4.0** (**non-commercial use only**). These repositories are gated on Hugging Face:
  1. Visit the model page on Hugging Face and accept the license terms.
  2. Create a read-only Hugging Face access token.
  3. Paste it into the `hf_token` option in this app's configuration (it is passed via `HF_TOKEN` environment variable and never logged).

## Raspberry Pi 4 / 5 Tuning

- **Quantization (`quantization`)**:
  - `q8` (default): Best balance of quality and speed on Raspberry Pi 5 and `amd64`.
  - `q4k`: Nearly indistinguishable for Home Assistant announcements, with a smaller memory footprint and faster inference on Raspberry Pi 4 or when sharing RAM with other apps.
  - `f32`: Full-precision weights; significantly larger and slower, mainly for `amd64` hosts with ample RAM.
- **CPU threads (`cpu_threads`)**:
  - `0` (default) lets the runtime choose automatically.
  - On a Raspberry Pi 4/5 (4 cores), setting `2` or `3` keeps Home Assistant Core responsive while synthesizing.

## Curated Voices

The default English setup includes `default` plus up to 6 curated voices per language from [`gradium/phonon-voices`][voices] (Apache 2.0) — for English, selected from voices such as:

| Voice | Locale | Description |
| --- | --- | --- |
| `default` | `en` | Built-in model default voice |
| `Freya` | `en-GB` | Glossy, confident, high-energy young British female voice with bright resonance |
| `Maeve` | `en-GB` | Proactive, clear adult British female voice suited for voice assistants |
| `Pippa` | `en-GB` | Bright, welcoming adult British female voice with front-line support warmth |
| `Zoey` | `en-US` | Playful, upbeat, Gen Z energy with a standard American accent |
| `Juniper` | `en-US` | Cheerful presence with real resonance, personable and decisive |
| `Everly` | `en-US` | Rounded, soft-edged American female tone with a relaxed delivery |
| `Harper` | `en-US` | Modern, confident, and friendly American female voice |

When using a multilingual or per-language `phonon-40m-*` model, the app automatically pulls up to 6 curated voices for the active language from `gradium/phonon-voices`.

## Configuration

### `model`

- `phonon-31m-en` (default, Apache 2.0, English)
- `phonon-40m-multilingual` (CC BY-NC 4.0, gated)
- `phonon-40m-en`, `phonon-40m-fr`, `phonon-40m-de`, `phonon-40m-es`, `phonon-40m-pt`, `phonon-40m-ar`, `phonon-40m-nl`, `phonon-40m-fi`, `phonon-40m-hi`, `phonon-40m-it`, `phonon-40m-ja`, `phonon-40m-ko`, `phonon-40m-no`, `phonon-40m-pl`, `phonon-40m-sv` (CC BY-NC 4.0, gated)

### `language`

Default language code (`auto`, `en`, `fr`, `de`, `es`, `pt`, `ar`, `nl`, `fi`, `hi`, `it`, `ja`, `ko`, `no`, `pl`, `sv`). `auto` uses the model's primary language (defaulting to `en` for `phonon-40m-multilingual`).

### `quantization`

Weight quantization format: `q8` (default), `q4k` (great for lower RAM / Pi 4 with nearly indistinguishable announcement quality), or `f32`.

### `speech_speed`

Speaking rate multiplier from `0.5` to `1.5` (default: `1.0`). Values `> 1.0` speak faster; values `< 1.0` speak slower.

### `hf_token`

Optional read-only Hugging Face token required only when using gated `phonon-40m-*` models.

### `cpu_threads`

Number of CPU threads for inference (`0` = automatic, max `16`).

### `debug_logging`

Logs detailed synthesis timing and streaming chunk events.

[phonon]: https://huggingface.co/gradium/phonon-31m-en
[voices]: https://huggingface.co/gradium/phonon-voices
[wyoming]: https://github.com/OHF-Voice/wyoming
