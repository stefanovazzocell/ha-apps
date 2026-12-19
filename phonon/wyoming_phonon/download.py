"""Model resolution, integrity verification, and offline downloader for Phonon TTS."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from . import __version__
from .catalog import (
    MAX_CURATED_VOICES_PER_LANG,
    VOICES_REPO_ID,
    ModelSpec,
    VoiceSpec,
    get_model_spec,
    normalize_language_code,
    quant_weight_filename,
)

_LOGGER = logging.getLogger(__name__)

HF_BASE_URL = "https://huggingface.co"
HF_API_BASE_URL = "https://huggingface.co/api/models"
DOWNLOAD_CHUNK_SIZE = 64 * 1024  # 64 KiB
DOWNLOAD_TIMEOUT_SECONDS = 60.0
MAX_TREE_JSON_BYTES = 2 * 1024 * 1024  # 2 MiB
MAX_VOICES_JSONL_BYTES = 5 * 1024 * 1024  # 5 MiB
USER_AGENT = f"wyoming-phonon/{__version__}"


def _validate_single_segment(name: str, label: str = "filename") -> str:
    """Validate that `name` is a single safe path segment without traversal."""
    if (
        not isinstance(name, str)
        or not name
        or "\x00" in name
        or "/" in name
        or "\\" in name
        or name in (".", "..")
        or Path(name).name != name
    ):
        raise ValueError(f"Invalid {label} {name!r}")
    return name


def _safe_dest_path(base_dir: Path, filename: str) -> Path:
    """Resolve `filename` inside `base_dir`, rejecting traversal or symlink escapes."""
    validated = _validate_single_segment(filename)
    base_resolved = base_dir.resolve()
    candidate = base_dir / validated
    if candidate.is_symlink():
        raise ValueError(f"Refusing symlink destination {candidate}")
    resolved = candidate.resolve()
    if not resolved.is_relative_to(base_resolved) or resolved == base_resolved:
        raise ValueError(f"Path {filename!r} escapes target directory {base_dir}")
    return candidate


def _extract_sha256_etag(headers: object | None) -> str | None:
    """Return a 64-hex SHA-256 digest from HF's X-Linked-Etag header, if present."""
    if headers is None or not hasattr(headers, "get"):
        return None
    raw = headers.get("X-Linked-Etag")
    if not isinstance(raw, str):
        return None
    cleaned = raw.strip().strip('"').lower()
    if len(cleaned) == 64 and all(ch in "0123456789abcdef" for ch in cleaned):
        return cleaned
    return None


def _strip_auth_headers(req: urllib.request.Request) -> None:
    """Remove Authorization headers from a urllib Request (case-insensitive)."""
    for header_dict in (req.headers, req.unredirected_hdrs):
        for key in list(header_dict.keys()):
            if key.lower() == "authorization":
                del header_dict[key]


class _SafeHuggingFaceRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Capture X-Linked-Etag on redirects, enforce HTTPS, and strip auth cross-host."""

    def __init__(self) -> None:
        super().__init__()
        self.linked_sha256: str | None = None

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        parsed_new = urllib.parse.urlsplit(newurl)
        if parsed_new.scheme.lower() != "https" or not parsed_new.netloc:
            raise urllib.error.URLError(
                f"Refusing non-HTTPS redirect to {parsed_new.scheme!r}"
            )

        if self.linked_sha256 is None:
            self.linked_sha256 = _extract_sha256_etag(headers)

        new_req = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new_req is not None:
            orig_host = (urllib.parse.urlsplit(req.full_url).hostname or "").lower()
            new_host = (parsed_new.hostname or "").lower()
            if orig_host != new_host:
                _strip_auth_headers(new_req)
        return new_req


def _open_url(
    req: urllib.request.Request,
    timeout: float,
    redirect_handler: _SafeHuggingFaceRedirectHandler,
):
    opener = urllib.request.build_opener(redirect_handler)
    return opener.open(req, timeout=timeout)


def _build_request(url: str, hf_token: str | None = None) -> urllib.request.Request:
    """Build an HTTPS request, attaching Bearer auth only for huggingface.co."""
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme.lower() != "https":
        raise ValueError(f"Only HTTPS URLs are supported, got {parsed.scheme!r}")

    headers: dict[str, str] = {"User-Agent": USER_AGENT}
    token = (hf_token or "").strip()
    if token and (parsed.hostname or "").lower() == "huggingface.co":
        headers["Authorization"] = f"Bearer {token}"
    return urllib.request.Request(url, headers=headers)


def _format_auth_error(model_spec: ModelSpec, status: int) -> RuntimeError:
    """Return an actionable, token-free error for HTTP 401/403 from Hugging Face."""
    if status == 401:
        return RuntimeError(
            f"Hugging Face returned HTTP 401 Unauthorized for {model_spec.repo_id}. "
            "Check that HF_TOKEN / hf_token is valid, or switch to the ungated "
            "Apache-2.0 default model 'phonon-31m-en'."
        )
    return RuntimeError(
        f"Hugging Face returned HTTP 403 Forbidden for {model_spec.repo_id} "
        f"({model_spec.license}). Accept the model license terms at "
        f"https://huggingface.co/{model_spec.repo_id} and ensure your HF_TOKEN / "
        "hf_token is configured, or switch to the ungated Apache-2.0 model "
        "'phonon-31m-en'."
    )


def _atomic_write_bytes(dest: Path, data: bytes) -> None:
    """Write bytes atomically using a temporary file, fsync, and os.replace."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_dest = dest.with_name(f".{dest.name}.tmp")
    try:
        with tmp_dest.open("wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_dest, dest)
    except BaseException:
        tmp_dest.unlink(missing_ok=True)
        raise


def _download_single_file(
    url: str,
    dest: Path,
    *,
    hf_token: str | None = None,
    timeout: float = DOWNLOAD_TIMEOUT_SECONDS,
    expected_sha256: str | None = None,
    model_spec: ModelSpec | None = None,
) -> None:
    """Stream a file from HTTPS to a temp file, verify size/SHA-256, and replace."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = _build_request(url, hf_token=hf_token)
    tmp_dest = dest.with_name(f".{dest.name}.tmp")
    redirect_handler = _SafeHuggingFaceRedirectHandler()

    try:
        try:
            resp_ctx = _open_url(req, timeout=timeout, redirect_handler=redirect_handler)
        except urllib.error.HTTPError as err:
            if err.code in (401, 403) and model_spec is not None:
                raise _format_auth_error(model_spec, err.code) from err
            raise RuntimeError(
                f"HTTP {err.code} downloading {url}: {err.reason}"
            ) from err

        with resp_ctx as resp:
            status = getattr(resp, "status", None)
            if status is None and hasattr(resp, "getcode"):
                status = resp.getcode()
            if status is not None and status != 200:
                raise RuntimeError(f"Unexpected HTTP status {status} downloading {url}")

            expected_length: int | None = None
            headers = getattr(resp, "headers", None)
            if headers is not None:
                raw_length = headers.get("Content-Length")
                if raw_length is not None:
                    try:
                        parsed = int(raw_length)
                        if parsed >= 0:
                            expected_length = parsed
                    except ValueError:
                        expected_length = None

            normalized_expected = (
                expected_sha256.strip().lower()
                if expected_sha256 is not None
                else None
            )
            resolved_sha256 = (
                normalized_expected
                or redirect_handler.linked_sha256
                or _extract_sha256_etag(headers)
            )
            hasher = hashlib.sha256() if resolved_sha256 is not None else None

            bytes_written = 0
            with tmp_dest.open("wb") as fh:
                while True:
                    chunk = resp.read(DOWNLOAD_CHUNK_SIZE)
                    if not chunk:
                        break
                    fh.write(chunk)
                    if hasher is not None:
                        hasher.update(chunk)
                    bytes_written += len(chunk)
                fh.flush()
                os.fsync(fh.fileno())

            if expected_length is not None and bytes_written != expected_length:
                raise RuntimeError(
                    f"Incomplete download for {url}: "
                    f"expected {expected_length} bytes, got {bytes_written}"
                )

            if hasher is not None and resolved_sha256 is not None:
                actual_sha256 = hasher.hexdigest()
                if actual_sha256 != resolved_sha256:
                    raise RuntimeError(
                        f"SHA-256 mismatch for {url}: "
                        f"expected {resolved_sha256}, got {actual_sha256}"
                    )

        os.replace(tmp_dest, dest)
    except BaseException:
        tmp_dest.unlink(missing_ok=True)
        raise


def _read_bounded(resp: object, max_bytes: int, url: str) -> bytes:
    """Read up to `max_bytes` from an HTTP response, failing closed if exceeded."""
    data = resp.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise RuntimeError(
            f"Response from {url} exceeds maximum allowed size of {max_bytes} bytes"
        )
    return data


def _fetch_json(
    url: str,
    *,
    hf_token: str | None = None,
    timeout: float = DOWNLOAD_TIMEOUT_SECONDS,
    model_spec: ModelSpec | None = None,
    max_bytes: int = MAX_TREE_JSON_BYTES,
) -> object:
    """Fetch and parse a JSON payload over HTTPS."""
    req = _build_request(url, hf_token=hf_token)
    redirect_handler = _SafeHuggingFaceRedirectHandler()
    try:
        with _open_url(req, timeout=timeout, redirect_handler=redirect_handler) as resp:
            raw = _read_bounded(resp, max_bytes, url).decode("utf-8")
    except urllib.error.HTTPError as err:
        if err.code in (401, 403) and model_spec is not None:
            raise _format_auth_error(model_spec, err.code) from err
        raise RuntimeError(f"HTTP {err.code} fetching {url}: {err.reason}") from err
    return json.loads(raw)


def _fetch_text(
    url: str,
    *,
    timeout: float = DOWNLOAD_TIMEOUT_SECONDS,
    max_bytes: int = MAX_VOICES_JSONL_BYTES,
) -> str:
    """Fetch a UTF-8 text payload over HTTPS without auth headers."""
    req = _build_request(url, hf_token=None)
    redirect_handler = _SafeHuggingFaceRedirectHandler()
    with _open_url(req, timeout=timeout, redirect_handler=redirect_handler) as resp:
        return _read_bounded(resp, max_bytes, url).decode("utf-8")


def _select_repo_files(tree_entries: object, weight_file: str) -> list[str]:
    """Select required and optional model files from a HF tree API response."""
    if not isinstance(tree_entries, list):
        raise RuntimeError("Unexpected Hugging Face tree API response format")

    available: set[str] = set()
    for entry in tree_entries:
        if not isinstance(entry, dict) or entry.get("type") != "file":
            continue
        path = entry.get("path")
        if not isinstance(path, str) or "/" in path or "\\" in path:
            continue
        _validate_single_segment(path, label="repo file")
        available.add(path)

    required = [weight_file, "config.json", "default-voice.safetensors"]
    missing_required = [name for name in required if name not in available]
    if missing_required:
        raise RuntimeError(
            f"Repository is missing required file(s): {', '.join(missing_required)}"
        )

    selected = list(required)
    for optional in ("generation_config.json", "processor_config.json"):
        if optional in available and optional not in selected:
            selected.append(optional)

    for name in sorted(available):
        if name.startswith("tokenizer") and (
            name.endswith(".json") or name.endswith(".model")
        ):
            if name not in selected:
                selected.append(name)

    return selected


def _parse_voices_jsonl(
    raw_jsonl: str,
    target_languages: tuple[str, ...],
) -> list[VoiceSpec]:
    """Parse `voices.jsonl` and select up to MAX_CURATED_VOICES_PER_LANG per language."""
    target_set = set(target_languages)
    per_lang_counts: dict[str, int] = {lang: 0 for lang in target_languages}
    selected: list[VoiceSpec] = []
    seen_names: set[str] = set()

    for line in raw_jsonl.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        try:
            entry = json.loads(stripped)
        except json.JSONDecodeError:
            continue
        if not isinstance(entry, dict):
            continue

        raw_name = entry.get("name") or entry.get("voice_name")
        raw_id = entry.get("id") or entry.get("voice_id")
        raw_lang = entry.get("language") or entry.get("lang") or ""
        if not isinstance(raw_name, str) or not isinstance(raw_id, str):
            continue
        if not isinstance(raw_lang, str) or not raw_lang.strip():
            continue

        norm_lang = normalize_language_code(raw_lang)
        if norm_lang not in target_set:
            continue
        if per_lang_counts[norm_lang] >= MAX_CURATED_VOICES_PER_LANG:
            continue

        try:
            name = _validate_single_segment(raw_name.strip(), label="voice name")
            voice_id = _validate_single_segment(raw_id.strip(), label="voice id")
        except ValueError:
            continue

        if name.lower() in seen_names or name.lower() == "default":
            continue

        lang_label = raw_lang.strip()
        description = f"{name} ({lang_label})" if lang_label else name

        selected.append(
            VoiceSpec(
                name=name,
                voice_id=voice_id,
                language=raw_lang.strip(),
                description=description,
            )
        )
        seen_names.add(name.lower())
        per_lang_counts[norm_lang] += 1

    return selected


def _download_curated_voices(model_spec: ModelSpec, model_dir: Path) -> None:
    """Download curated Apache-2.0 voices from gradium/phonon-voices best-effort."""
    voices_marker = model_dir / ".voices_complete"
    if voices_marker.is_file():
        return

    voices_dir = model_dir / "voices"
    manifest_path = voices_dir / "manifest.json"

    try:
        voices_jsonl_url = f"{HF_BASE_URL}/{VOICES_REPO_ID}/resolve/main/voices.jsonl"
        raw_jsonl = _fetch_text(voices_jsonl_url)
        curated = _parse_voices_jsonl(raw_jsonl, model_spec.languages)
        if not curated:
            _LOGGER.info(
                "No curated voices matched languages %s in %s; using default voice",
                list(model_spec.languages),
                VOICES_REPO_ID,
            )
            _atomic_write_bytes(voices_marker, b"ok\n")
            return

        voices_dir.mkdir(parents=True, exist_ok=True)
        manifest_entries: list[dict[str, str]] = []
        for voice in curated:
            filename = f"{voice.name}.safetensors"
            dest = _safe_dest_path(voices_dir, filename)
            if not dest.is_file():
                voice_url = (
                    f"{HF_BASE_URL}/{VOICES_REPO_ID}/resolve/main/"
                    f"voices/{voice.voice_id}.safetensors"
                )
                _download_single_file(voice_url, dest)
            manifest_entries.append(
                {
                    "name": voice.name,
                    "voice_id": voice.voice_id,
                    "language": voice.language,
                    "description": voice.description,
                    "file": filename,
                }
            )

        _atomic_write_bytes(
            manifest_path,
            json.dumps(manifest_entries, indent=2).encode("utf-8"),
        )
        _atomic_write_bytes(voices_marker, b"ok\n")
        _LOGGER.info(
            "Downloaded %d curated voice(s) for %s",
            len(manifest_entries),
            model_spec.id,
        )
    except Exception as err:
        _LOGGER.warning(
            "Failed to fetch curated voices from %s (%s); continuing with default voice",
            VOICES_REPO_ID,
            err,
        )


def _is_model_cached(model_dir: Path, weight_file: str, quant: str) -> bool:
    """Return True if all required model files and completion marker exist locally."""
    marker = model_dir / f".download_complete_{quant}"
    return (
        marker.is_file()
        and (model_dir / weight_file).is_file()
        and (model_dir / "config.json").is_file()
        and (model_dir / "default-voice.safetensors").is_file()
    )


def ensure_model_downloaded(
    model_id: str,
    data_dir: Path,
    *,
    quant: str = "q8",
    hf_token: str | None = None,
) -> Path:
    """Ensure model weights, config, and voices are cached locally under `data_dir`.

    Returns immediately with zero network calls when already cached.
    """
    model_spec = get_model_spec(model_id)
    weight_file = quant_weight_filename(quant)
    model_dir = data_dir / model_spec.id

    if _is_model_cached(model_dir, weight_file, quant):
        _LOGGER.info(
            "Model %s (%s) already cached in %s; skipping model download",
            model_spec.id,
            quant,
            model_dir,
        )
        if not (model_dir / ".voices_complete").is_file():
            _download_curated_voices(model_spec, model_dir)
        return model_dir

    token = (hf_token or "").strip() or None
    if model_spec.gated and token is None:
        raise RuntimeError(
            f"Model '{model_spec.id}' is gated under {model_spec.license} "
            f"(non-commercial). Accept the license at "
            f"https://huggingface.co/{model_spec.repo_id} and set HF_TOKEN / "
            "hf_token, or switch to the ungated Apache-2.0 model 'phonon-31m-en'."
        )

    tree_url = f"{HF_API_BASE_URL}/{model_spec.repo_id}/tree/{model_spec.revision}"
    _LOGGER.info(
        "Fetching file list for %s (%s@%s)",
        model_spec.id,
        model_spec.repo_id,
        model_spec.revision,
    )
    tree_entries = _fetch_json(tree_url, hf_token=token, model_spec=model_spec)
    files_to_download = _select_repo_files(tree_entries, weight_file)

    model_dir.mkdir(parents=True, exist_ok=True)
    for filename in files_to_download:
        dest = _safe_dest_path(model_dir, filename)
        if dest.is_file():
            continue
        file_url = (
            f"{HF_BASE_URL}/{model_spec.repo_id}/resolve/"
            f"{model_spec.revision}/{filename}"
        )
        _LOGGER.info("Downloading %s/%s", model_spec.id, filename)
        _download_single_file(
            file_url,
            dest,
            hf_token=token,
            model_spec=model_spec,
        )

    _download_curated_voices(model_spec, model_dir)

    marker_path = model_dir / f".download_complete_{quant}"
    _atomic_write_bytes(marker_path, b"ok\n")
    _LOGGER.info("Model %s (%s) ready in %s", model_spec.id, quant, model_dir)
    return model_dir
