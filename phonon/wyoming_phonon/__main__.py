"""CLI entrypoint for the wyoming-phonon server."""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
import signal
from functools import partial
from pathlib import Path

from wyoming.server import AsyncServer

from . import __version__
from .catalog import MODELS, VALID_QUANTIZATIONS, get_model_spec, resolve_language
from .download import ensure_model_downloaded
from .engine import PhononEngine
from .handler import PhononEventHandler

_LOGGER = logging.getLogger(__name__)


def _validated_cpu_threads(value: str) -> int:
    parsed = int(value)
    if not (0 <= parsed <= 16):
        raise argparse.ArgumentTypeError(
            f"--cpu-threads must be between 0 and 16, got {parsed}"
        )
    return parsed


def _validated_max_sessions(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError(
            f"--max-sessions must be >= 1, got {parsed}"
        )
    return parsed


def _validated_speech_speed(value: str) -> float:
    parsed = float(value)
    if not (0.5 <= parsed <= 1.5):
        raise argparse.ArgumentTypeError(
            f"--speech-speed must be between 0.5 and 1.5, got {parsed}"
        )
    return parsed


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="wyoming-phonon",
        description="Wyoming protocol TTS server for Gradium Phonon models",
    )
    parser.add_argument(
        "--uri",
        default="tcp://0.0.0.0:10200",
        help="unix:// or tcp:// server URI (default: tcp://0.0.0.0:10200)",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("/data"),
        help="Directory for cached offline models (default: /data)",
    )
    parser.add_argument(
        "--model",
        default="phonon-31m-en",
        choices=list(MODELS.keys()),
        help="Phonon model to load (default: phonon-31m-en)",
    )
    parser.add_argument(
        "--language",
        default="auto",
        help="Active language code or 'auto' (default: auto)",
    )
    parser.add_argument(
        "--quantization",
        default="q8",
        choices=list(VALID_QUANTIZATIONS),
        help="Model quantization format (default: q8)",
    )
    parser.add_argument(
        "--cpu-threads",
        type=_validated_cpu_threads,
        default=0,
        help="Rayon CPU threads for inference, 0 = auto (0..16, default: 0)",
    )
    parser.add_argument(
        "--max-sessions",
        type=_validated_max_sessions,
        default=4,
        help="Maximum concurrent TTS sessions (>= 1, default: 4)",
    )
    parser.add_argument(
        "--speech-speed",
        type=_validated_speech_speed,
        default=1.0,
        help="Speech speed multiplier (0.5..1.5, default: 1.0)",
    )
    parser.add_argument(
        "--zeroconf",
        nargs="?",
        const="phonon",
        default=None,
        help="Enable mDNS/Zeroconf advertisement with optional service name",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable debug logging",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=__version__,
    )
    return parser.parse_args(argv)


def configure_runtime_env(cpu_threads: int) -> int:
    """Configure RAYON_NUM_THREADS before importing/initializing ptts."""
    resolved_threads = (
        cpu_threads if cpu_threads > 0 else min(os.cpu_count() or 1, 4)
    )
    os.environ["RAYON_NUM_THREADS"] = str(resolved_threads)
    return resolved_threads


async def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.debug else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    try:
        model_spec = get_model_spec(args.model)
        active_language = resolve_language(model_spec, args.language)
        threads = configure_runtime_env(args.cpu_threads)

        _LOGGER.info(
            "Starting wyoming-phonon v%s "
            "(model=%s, language=%s, quant=%s, speech_speed=%.2f, cpu_threads=%d, max_sessions=%d, data_dir=%s)",
            __version__,
            model_spec.id,
            active_language,
            args.quantization,
            args.speech_speed,
            threads,
            args.max_sessions,
            args.data_dir,
        )

        hf_token = os.environ.get("HF_TOKEN", "").strip()
        try:
            model_dir = ensure_model_downloaded(
                model_spec.id,
                args.data_dir,
                quant=args.quantization,
                hf_token=hf_token or None,
            )
        finally:
            os.environ.pop("HF_TOKEN", None)

        # Enforce 100% offline operation before importing/initializing ptts.
        os.environ["HF_HUB_OFFLINE"] = "1"
        engine = PhononEngine(
            model_spec=model_spec,
            model_dir=model_dir,
            active_language=active_language,
            quant=args.quantization,
            speech_speed=args.speech_speed,
        )
    except (ValueError, RuntimeError) as err:
        _LOGGER.error("%s", err)
        raise SystemExit(1) from err

    server = AsyncServer.from_uri(args.uri)
    session_semaphore = asyncio.Semaphore(args.max_sessions)
    synthesis_lock = asyncio.Lock()

    if args.zeroconf:
        try:
            from wyoming.zeroconf import HomeAssistantZeroconf
        except ImportError as err:
            raise SystemExit(
                "Zeroconf support requires the optional 'zeroconf' extra "
                "(install with: pip install 'wyoming-phonon[zeroconf]')."
            ) from err

        host = getattr(server, "host", None)
        port = getattr(server, "port", None)
        if port is not None:
            zeroconf = HomeAssistantZeroconf(
                name=args.zeroconf,
                port=port,
                host=host,
            )
            await zeroconf.register_server()
            _LOGGER.info("Registered Zeroconf service %r on port %s", args.zeroconf, port)

    _LOGGER.info("Ready and listening on %s", args.uri)
    server_task = asyncio.create_task(
        server.run(
            partial(
                PhononEventHandler,
                engine,
                session_semaphore=session_semaphore,
                synthesis_lock=synthesis_lock,
            )
        )
    )

    loop = asyncio.get_running_loop()

    def _handle_signal(sig: signal.Signals) -> None:
        _LOGGER.info("Received %s, shutting down...", sig.name)
        if not server_task.done():
            server_task.cancel()

    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            loop.add_signal_handler(sig, _handle_signal, sig)
        except NotImplementedError:
            pass

    try:
        await server_task
    except asyncio.CancelledError:
        pass
    finally:
        stop_fn = getattr(server, "stop", None)
        if callable(stop_fn):
            try:
                await stop_fn()
            except Exception:
                _LOGGER.debug("Error stopping Wyoming server", exc_info=True)
        _LOGGER.info("Shutdown complete")


def run() -> None:
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    run()
