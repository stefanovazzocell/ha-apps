"""Tests for model download, integrity verification, redirect security, and offline cache."""

from __future__ import annotations

import hashlib
import json
import urllib.error
import urllib.request
from email.message import Message
from pathlib import Path
from unittest.mock import patch

import pytest

from wyoming_phonon.download import (
    _SafeHuggingFaceRedirectHandler,
    _build_request,
    _download_single_file,
    _parse_voices_jsonl,
    _safe_dest_path,
    _select_repo_files,
    _validate_single_segment,
    ensure_model_downloaded,
)


class _FakeHTTPResponse:
    """Minimal context-manager mock for HTTP responses."""

    def __init__(
        self,
        chunks: list[bytes],
        *,
        status: int = 200,
        content_length: int | None = None,
        linked_etag: str | None = None,
        fail_after: int | None = None,
    ) -> None:
        self._chunks = list(chunks)
        self.status = status
        self._fail_after = fail_after
        self._reads = 0
        self.headers: dict[str, str] = {}
        if content_length is not None:
            self.headers["Content-Length"] = str(content_length)
        if linked_etag is not None:
            self.headers["X-Linked-Etag"] = linked_etag

    def read(self, _size: int = -1) -> bytes:
        if self._fail_after is not None and self._reads >= self._fail_after:
            raise OSError("simulated connection reset")
        self._reads += 1
        if not self._chunks:
            return b""
        return self._chunks.pop(0)

    def __enter__(self) -> _FakeHTTPResponse:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        return None


@pytest.mark.parametrize(
    "bad_name",
    [
        "",
        ".",
        "..",
        "a/b",
        "a\\b",
        "/etc/passwd",
        "../secret",
        "foo\x00bar",
    ],
)
def test_path_traversal_rejected(tmp_path: Path, bad_name: str) -> None:
    with pytest.raises(ValueError):
        _validate_single_segment(bad_name)
    with pytest.raises(ValueError):
        _safe_dest_path(tmp_path, bad_name)


def test_symlink_escape_rejected(tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    target = outside / "secret.bin"
    target.write_bytes(b"secret")

    base_dir = tmp_path / "model"
    base_dir.mkdir()
    symlink_dest = base_dir / "model.q8.gguf"
    symlink_dest.symlink_to(target)

    with pytest.raises(ValueError, match="Refusing symlink destination"):
        _safe_dest_path(base_dir, "model.q8.gguf")


def test_redirect_handler_captures_etag_strips_auth_and_rejects_http() -> None:
    handler = _SafeHuggingFaceRedirectHandler()
    req = _build_request(
        "https://huggingface.co/gradium/phonon-40m-fr/resolve/main/model.q8.gguf",
        hf_token="hf_super_secret_token",
    )
    assert req.get_header("Authorization") == "Bearer hf_super_secret_token"

    digest = "a" * 64
    headers = Message()
    headers["X-Linked-Etag"] = f'"{digest}"'

    # Cross-host HTTPS redirect strips Authorization and captures X-Linked-Etag.
    redirected = handler.redirect_request(
        req,
        None,
        302,
        "Found",
        headers,
        "https://cdn-lfs-us-1.hf.co/objects/model.q8.gguf",
    )
    assert redirected is not None
    assert handler.linked_sha256 == digest
    assert redirected.get_header("Authorization") is None
    assert "Authorization" not in {k.title() for k in redirected.unredirected_hdrs}

    # Same-host HTTPS redirect preserves Authorization.
    same_host_handler = _SafeHuggingFaceRedirectHandler()
    same_host_req = same_host_handler.redirect_request(
        req,
        None,
        302,
        "Found",
        Message(),
        "https://huggingface.co/gradium/phonon-40m-fr/resolve/rev2/model.q8.gguf",
    )
    assert same_host_req is not None
    assert same_host_req.get_header("Authorization") == "Bearer hf_super_secret_token"

    # Non-HTTPS redirect is rejected.
    with pytest.raises(urllib.error.URLError, match="non-HTTPS redirect"):
        handler.redirect_request(
            req,
            None,
            302,
            "Found",
            Message(),
            "http://evil.example.com/model.q8.gguf",
        )


def test_build_request_auth_only_for_huggingface_host() -> None:
    hf_req = _build_request("https://huggingface.co/foo", hf_token="hf_secret")
    assert hf_req.get_header("Authorization") == "Bearer hf_secret"

    other_req = _build_request("https://example.com/foo", hf_token="hf_secret")
    assert other_req.get_header("Authorization") is None

    with pytest.raises(ValueError, match="Only HTTPS"):
        _build_request("http://huggingface.co/foo", hf_token="hf_secret")


def test_sha256_verification_pass_and_fail_closed(tmp_path: Path) -> None:
    payload = b"phonon-gguf-payload"
    good_sha = hashlib.sha256(payload).hexdigest()
    dest_ok = tmp_path / "good.gguf"

    def fake_open_ok(req, timeout=None, redirect_handler=None):
        return _FakeHTTPResponse(
            [payload[:6], payload[6:]],
            content_length=len(payload),
            linked_etag=f'"{good_sha}"',
        )

    with patch("wyoming_phonon.download._open_url", side_effect=fake_open_ok):
        _download_single_file("https://huggingface.co/a/b", dest_ok)

    assert dest_ok.read_bytes() == payload
    assert not (tmp_path / ".good.gguf.tmp").exists()

    # Mismatch must fail closed and clean up .tmp
    dest_bad = tmp_path / "bad.gguf"

    def fake_open_bad(req, timeout=None, redirect_handler=None):
        return _FakeHTTPResponse(
            [payload],
            content_length=len(payload),
            linked_etag=f'"{"0" * 64}"',
        )

    with patch("wyoming_phonon.download._open_url", side_effect=fake_open_bad):
        with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
            _download_single_file("https://huggingface.co/a/b", dest_bad)

    assert not dest_bad.exists()
    assert not (tmp_path / ".bad.gguf.tmp").exists()


def test_content_length_mismatch_cleans_up_tmp(tmp_path: Path) -> None:
    dest = tmp_path / "truncated.gguf"

    def fake_open(req, timeout=None, redirect_handler=None):
        return _FakeHTTPResponse([b"short"], content_length=100)

    with patch("wyoming_phonon.download._open_url", side_effect=fake_open):
        with pytest.raises(RuntimeError, match="Incomplete download"):
            _download_single_file("https://huggingface.co/a/b", dest)

    assert not dest.exists()
    assert not (tmp_path / ".truncated.gguf.tmp").exists()


def test_gated_model_requires_token_and_http_401_403_do_not_leak_token(
    tmp_path: Path,
) -> None:
    with patch("wyoming_phonon.download._open_url") as mock_open:
        with pytest.raises(RuntimeError, match="HF_TOKEN"):
            ensure_model_downloaded("phonon-40m-fr", tmp_path, quant="q8", hf_token=None)
    mock_open.assert_not_called()

    secret = "hf_super_secret_value_12345"
    for status_code, msg in ((401, "Unauthorized"), (403, "Forbidden")):
        http_err = urllib.error.HTTPError(
            url="https://huggingface.co/api/models/gradium/phonon-40m-fr/tree/main",
            code=status_code,
            msg=msg,
            hdrs=Message(),
            fp=None,
        )
        with patch("wyoming_phonon.download._open_url", side_effect=http_err):
            with pytest.raises(RuntimeError) as exc_info:
                ensure_model_downloaded(
                    "phonon-40m-fr", tmp_path, quant="q8", hf_token=secret
                )
        err_text = str(exc_info.value)
        assert str(status_code) in err_text
        assert secret not in err_text
        assert "phonon-31m-en" in err_text


def test_offline_cache_short_circuit_zero_network_calls(tmp_path: Path) -> None:
    model_dir = tmp_path / "phonon-31m-en"
    model_dir.mkdir(parents=True)
    (model_dir / "model.q8.gguf").write_bytes(b"weights")
    (model_dir / "config.json").write_bytes(b"{}")
    (model_dir / "default-voice.safetensors").write_bytes(b"voice")
    (model_dir / ".download_complete_q8").write_text("ok\n", encoding="utf-8")
    (model_dir / ".voices_complete").write_text("ok\n", encoding="utf-8")

    with patch("wyoming_phonon.download._open_url") as mock_open:
        result = ensure_model_downloaded("phonon-31m-en", tmp_path, quant="q8")

    assert result == model_dir
    mock_open.assert_not_called()

    # Different quantization is not cached yet and attempts network lookup.
    with patch(
        "wyoming_phonon.download._open_url",
        side_effect=RuntimeError("network called"),
    ):
        with pytest.raises(RuntimeError, match="network called"):
            ensure_model_downloaded("phonon-31m-en", tmp_path, quant="q4k")


def test_offline_cache_retries_voices_if_voices_marker_missing(tmp_path: Path) -> None:
    model_dir = tmp_path / "phonon-31m-en"
    model_dir.mkdir(parents=True)
    (model_dir / "model.q8.gguf").write_bytes(b"weights")
    (model_dir / "config.json").write_bytes(b"{}")
    (model_dir / "default-voice.safetensors").write_bytes(b"voice")
    (model_dir / ".download_complete_q8").write_text("ok\n", encoding="utf-8")

    seen_urls: list[str] = []

    def fake_open(req, timeout=None, redirect_handler=None):
        seen_urls.append(req.full_url)
        if "voices.jsonl" in req.full_url:
            return _FakeHTTPResponse([b""], content_length=0)
        raise AssertionError(f"Unexpected model download URL: {req.full_url}")

    with patch("wyoming_phonon.download._open_url", side_effect=fake_open):
        result = ensure_model_downloaded("phonon-31m-en", tmp_path, quant="q8")

    assert result == model_dir
    assert len(seen_urls) == 1
    assert "voices.jsonl" in seen_urls[0]


def test_ensure_model_downloaded_with_curated_voices(tmp_path: Path) -> None:
    tree_payload = json.dumps(
        [
            {"type": "file", "path": "model.q8.gguf"},
            {"type": "file", "path": "config.json"},
            {"type": "file", "path": "default-voice.safetensors"},
            {"type": "file", "path": "tokenizer.json"},
            {"type": "file", "path": "subdir/ignored.txt"},
        ]
    ).encode("utf-8")

    voices_jsonl = "\n".join(
        [
            json.dumps(
                {
                    "name": "Freya",
                    "id": "GgfEkEJtxZR7gnpy",
                    "language": "en-GB",
                    "description": "Freya (UK)",
                }
            ),
            json.dumps(
                {
                    "name": "Camille",
                    "id": "fr_voice_1",
                    "language": "fr-FR",
                    "description": "Camille (FR)",
                }
            ),
            json.dumps(
                {
                    "name": "../evil",
                    "id": "bad",
                    "language": "en-US",
                }
            ),
        ]
    ).encode("utf-8")

    files: dict[str, bytes] = {
        "https://huggingface.co/api/models/gradium/phonon-31m-en/tree/main": tree_payload,
        "https://huggingface.co/gradium/phonon-31m-en/resolve/main/model.q8.gguf": b"gguf",
        "https://huggingface.co/gradium/phonon-31m-en/resolve/main/config.json": b"{}",
        "https://huggingface.co/gradium/phonon-31m-en/resolve/main/default-voice.safetensors": b"defv",
        "https://huggingface.co/gradium/phonon-31m-en/resolve/main/tokenizer.json": b"{}",
        "https://huggingface.co/gradium/phonon-voices/resolve/main/voices.jsonl": voices_jsonl,
        "https://huggingface.co/gradium/phonon-voices/resolve/main/voices/GgfEkEJtxZR7gnpy.safetensors": b"freya-bytes",
    }

    def fake_open(req, timeout=None, redirect_handler=None):
        body = files[req.full_url]
        return _FakeHTTPResponse(
            [body],
            content_length=len(body),
            linked_etag=f'"{hashlib.sha256(body).hexdigest()}"',
        )

    with patch("wyoming_phonon.download._open_url", side_effect=fake_open):
        model_dir = ensure_model_downloaded("phonon-31m-en", tmp_path, quant="q8")

    assert (model_dir / "model.q8.gguf").read_bytes() == b"gguf"
    assert (model_dir / "tokenizer.json").read_bytes() == b"{}"
    assert (model_dir / ".download_complete_q8").is_file()
    assert (model_dir / "voices" / "Freya.safetensors").read_bytes() == b"freya-bytes"
    assert not (model_dir / "voices" / "Camille.safetensors").exists()

    manifest = json.loads((model_dir / "voices" / "manifest.json").read_text("utf-8"))
    assert len(manifest) == 1
    assert manifest[0]["name"] == "Freya"
    assert manifest[0]["voice_id"] == "GgfEkEJtxZR7gnpy"
    assert manifest[0]["language"] == "en-GB"
    assert manifest[0]["description"] == "Freya (en-GB)"


def test_curated_voices_failure_falls_back_gracefully(tmp_path: Path) -> None:
    tree_payload = json.dumps(
        [
            {"type": "file", "path": "model.q8.gguf"},
            {"type": "file", "path": "config.json"},
            {"type": "file", "path": "default-voice.safetensors"},
        ]
    ).encode("utf-8")

    files: dict[str, bytes] = {
        "https://huggingface.co/api/models/gradium/phonon-31m-en/tree/main": tree_payload,
        "https://huggingface.co/gradium/phonon-31m-en/resolve/main/model.q8.gguf": b"gguf",
        "https://huggingface.co/gradium/phonon-31m-en/resolve/main/config.json": b"{}",
        "https://huggingface.co/gradium/phonon-31m-en/resolve/main/default-voice.safetensors": b"defv",
    }

    def fake_open(req, timeout=None, redirect_handler=None):
        if "phonon-voices" in req.full_url:
            raise urllib.error.URLError("voices repo unavailable")
        body = files[req.full_url]
        return _FakeHTTPResponse([body], content_length=len(body))

    with patch("wyoming_phonon.download._open_url", side_effect=fake_open):
        model_dir = ensure_model_downloaded("phonon-31m-en", tmp_path, quant="q8")

    assert (model_dir / "default-voice.safetensors").is_file()
    assert (model_dir / ".download_complete_q8").is_file()
    assert not (model_dir / "voices" / "manifest.json").exists()


def test_select_repo_files_and_parse_voices_jsonl_edge_cases() -> None:
    with pytest.raises(RuntimeError, match="missing required file"):
        _select_repo_files([{"type": "file", "path": "config.json"}], "model.q8.gguf")

    lines = "\n".join(
        json.dumps({"name": f"Voice{i}", "id": f"id{i}", "language": "en-US"})
        for i in range(10)
    )
    parsed = _parse_voices_jsonl(lines, ("en",))
    assert len(parsed) == 6  # MAX_CURATED_VOICES_PER_LANG
