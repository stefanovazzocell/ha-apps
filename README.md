# Stefano's Home Assistant Apps

A Home Assistant app repository providing fast, streaming, on-device voice services over the [Wyoming Protocol][wyoming].

## Apps

- **Phonon Text-to-Speech** ([`phonon/`](phonon/)) - Wyoming TTS powered by [Gradium's Phonon][phonon] models and `ptts`. See [`phonon/DOCS.md`](phonon/DOCS.md) for configuration options, Raspberry Pi 4/5 tuning, and streaming TTS details.
- **asr4all Speech-to-Text** ([`asr4all/`](asr4all/)) - Wyoming STT powered by [FUTO's `asr4all`][asr4all] ONNX models. See [`asr4all/DOCS.md`](asr4all/DOCS.md) for configuration options.

## Installation

[![Open your Home Assistant instance and show the add app repository dialog with a specific repository URL pre-filled.](https://my.home-assistant.io/badges/supervisor_add_addon_repository.svg)](https://my.home-assistant.io/redirect/supervisor_add_addon_repository/?repository_url=https%3A%2F%2Fgithub.com%2Fstefanovazzocell%2Fha-apps)

Or add the repository manually:

1. In Home Assistant, go to **Settings -> Apps -> App Store -> ⋮ (3 dots) -> Repositories**.
2. Add `https://github.com/stefanovazzocell/ha-apps`.
3. Install **Phonon Text-to-Speech**, **asr4all Speech-to-Text**, or both.
4. Start the installed app(s). Home Assistant will automatically discover them via the Wyoming integration.

## Model Licenses & Gated Models

Applies to **Phonon Text-to-Speech**:

- **Default (`phonon-31m-en`) & Voices (`gradium/phonon-voices`)**: Licensed under **Apache 2.0** (permissive, commercial use allowed, no Hugging Face token required).
- **40M Models (`phonon-40m-*`)**: Licensed under **CC BY-NC 4.0** (non-commercial use only). These models are gated on Hugging Face: you must accept the model license on Hugging Face and provide a read-only `hf_token` in the app configuration to download them.

## Local Build & Testing

Build container images locally:

```sh
podman build -t local/ha-apps-phonon phonon
podman build -t local/ha-apps-asr4all asr4all
```

Run unit tests:

```sh
pytest -c phonon/pyproject.toml phonon/tests
pytest -c asr4all/pyproject.toml asr4all/tests
```

### Releases

Each app is released independently using prefixed Git tags:

- Phonon TTS: `phonon-v<version>` (must match `phonon/config.yaml`)
- asr4all STT: `asr4all-v<version>` (must match `asr4all/config.yaml`)

[phonon]: https://huggingface.co/gradium/phonon-31m-en
[asr4all]: https://huggingface.co/futo-org/asr4all-s
[wyoming]: https://github.com/OHF-Voice/wyoming
