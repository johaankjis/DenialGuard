"""Bounded HTTPS download of pinned public archives."""

import hashlib
import os
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from tempfile import mkstemp
from urllib.parse import urlsplit

USER_AGENT = "python-urllib (public data ingestion)"
CHUNK_BYTES = 1 << 20


@dataclass(frozen=True)
class Archive:
    """One pinned source archive. Size and SHA-256 identify the accepted bytes."""

    claim_type: str
    url: str
    filename: str
    size: int
    sha256: str


def file_sha256(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def verify_archive(path: Path, archive: Archive) -> None:
    """Reject a local archive that is not byte-identical to the pinned release file."""
    size = path.stat().st_size
    if size != archive.size:
        raise ValueError(f"{path.name} has {size} bytes, expected {archive.size}")
    digest = file_sha256(path)
    if digest != archive.sha256:
        raise ValueError(f"{path.name} has SHA-256 {digest}, expected {archive.sha256}")


def _check_url(url: str, host: str) -> None:
    parts = urlsplit(url)
    if parts.scheme != "https" or parts.hostname != host or parts.port not in (None, 443):
        raise ValueError(f"Refusing a URL outside https://{host}")


class _SameHostRedirects(urllib.request.HTTPRedirectHandler):
    def __init__(self, host: str) -> None:
        self._host = host

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        _check_url(newurl, self._host)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _open(url: str, host: str, timeout: float):
    opener = urllib.request.build_opener(_SameHostRedirects(host))
    return opener.open(
        urllib.request.Request(url, headers={"User-Agent": USER_AGENT}), timeout=timeout
    )


def download(
    archive: Archive, directory: Path, *, host: str, timeout: float = 60.0, open_url=_open
) -> dict:
    """Download one archive, or verify the retained copy, and return its receipt.

    The read stops at the pinned size plus one byte. The file appears under its
    final name only after its size and SHA-256 match.
    """
    _check_url(archive.url, host)
    target = directory / archive.filename
    if target.exists():
        verify_archive(target, archive)
        return {"status": "already_present", "bytes_transferred": 0}

    directory.mkdir(parents=True, exist_ok=True)
    descriptor, name = mkstemp(prefix=".download-", suffix=".part", dir=directory)
    partial = Path(name)
    try:
        received = 0
        with os.fdopen(descriptor, "wb") as output:
            with open_url(archive.url, host, timeout) as response:
                declared = response.headers.get("Content-Length")
                if declared is not None and int(declared) != archive.size:
                    raise ValueError(
                        f"{archive.filename} declares {declared} bytes, expected {archive.size}"
                    )
                last_modified = response.headers.get("Last-Modified")
                while chunk := response.read(min(CHUNK_BYTES, archive.size + 1 - received)):
                    received += len(chunk)
                    if received > archive.size:
                        raise ValueError(f"{archive.filename} exceeds {archive.size} bytes")
                    output.write(chunk)
        verify_archive(partial, archive)
        os.replace(partial, target)
    finally:
        partial.unlink(missing_ok=True)
    return {
        "status": "downloaded",
        "bytes_transferred": received,
        "http_last_modified": last_modified,
    }
