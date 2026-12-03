"""UrsaHarborAgent._stage_uv_binary retries transient download failures
(offline: urlopen is faked)."""

from pathlib import Path

import pytest

from ursa.integrations import harbor as harbor_integration
from ursa.integrations.harbor import UrsaHarborAgent


def _uv_release(tmp_path: Path) -> tuple[bytes, str]:
    import hashlib
    import io
    import tarfile

    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as bundle:
        payload = b"#!/bin/sh\necho uv\n"
        info = tarfile.TarInfo("uv-x86_64-unknown-linux-musl/uv")
        info.size, info.mode = len(payload), 0o755
        bundle.addfile(info, io.BytesIO(payload))
    archive = buffer.getvalue()
    return archive, hashlib.sha256(archive).hexdigest()


class _FlakyResponse:
    """A response whose body breaks off after ``fail_after`` bytes."""

    def __init__(self, body: bytes, fail_after: int | None = None):
        self._body, self._fail_after, self._pos = body, fail_after, 0

    def read(self, n: int = -1) -> bytes:
        import ssl

        if self._fail_after is not None and self._pos >= self._fail_after:
            raise ssl.SSLEOFError(8, "EOF occurred in violation of protocol")
        end = len(self._body) if n < 0 else self._pos + n
        if self._fail_after is not None:
            end = min(end, self._fail_after)
        chunk, self._pos = self._body[self._pos : end], end
        return chunk

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def test_uv_download_retries_dropped_connections(tmp_path, monkeypatch):
    import urllib.error

    archive, sha = _uv_release(tmp_path)
    name = "uv-x86_64-unknown-linux-musl.tar.gz"
    calls: list[str] = []
    failures = iter([
        urllib.error.URLError("[SSL: UNEXPECTED_EOF_WHILE_READING]"),  # .sha256
        None,  # .sha256 succeeds
        "truncate",  # archive: breaks off mid-body
        urllib.error.HTTPError("u", 503, "busy", {}, None),  # archive
    ])

    def fake_urlopen(request, timeout):
        calls.append(request.full_url)
        failure = next(failures, None)
        if isinstance(failure, Exception):
            raise failure
        if request.full_url.endswith(".sha256"):
            return _FlakyResponse(f"{sha}  {name}\n".encode())
        if failure == "truncate":
            return _FlakyResponse(archive, fail_after=len(archive) // 2)
        return _FlakyResponse(archive)

    monkeypatch.setattr(
        harbor_integration.urllib.request, "urlopen", fake_urlopen
    )
    monkeypatch.setattr(harbor_integration.time, "sleep", lambda s: None)
    destination = tmp_path / "uv"
    UrsaHarborAgent._stage_uv_binary("x86_64", destination)
    assert destination.read_bytes() == b"#!/bin/sh\necho uv\n"
    assert [u.endswith(".sha256") for u in calls] == [
        True,
        True,
        False,
        False,
        False,
    ]


def test_uv_download_gives_up_and_does_not_retry_client_errors(
    tmp_path, monkeypatch
):
    import urllib.error

    calls: list[str] = []

    def not_found(request, timeout):
        calls.append(request.full_url)
        raise urllib.error.HTTPError(request.full_url, 404, "missing", {}, None)

    monkeypatch.setattr(harbor_integration.urllib.request, "urlopen", not_found)
    monkeypatch.setattr(harbor_integration.time, "sleep", lambda s: None)
    with pytest.raises(urllib.error.HTTPError):
        UrsaHarborAgent._stage_uv_binary("x86_64", tmp_path / "uv")
    assert len(calls) == 1

    def always_drops(request, timeout):
        calls.append(request.full_url)
        raise urllib.error.URLError("connection reset")

    calls.clear()
    monkeypatch.setattr(
        harbor_integration.urllib.request, "urlopen", always_drops
    )
    with pytest.raises(urllib.error.URLError):
        UrsaHarborAgent._stage_uv_binary("x86_64", tmp_path / "uv")
    assert len(calls) == UrsaHarborAgent._UV_DOWNLOAD_ATTEMPTS
