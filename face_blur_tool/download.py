"""Download the YuNet model with SHA-256 verification."""
from __future__ import annotations

import hashlib
import urllib.request
from pathlib import Path

from .core import MODEL_SHA256, MODEL_URL


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_model(dest: Path, url: str = MODEL_URL,
                   expected_sha256: str = MODEL_SHA256) -> Path:
    dest = Path(dest)
    if dest.is_file() and sha256_of(dest) == expected_sha256:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"Downloading {url}")
    urllib.request.urlretrieve(url, tmp)
    digest = sha256_of(tmp)
    if digest != expected_sha256:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(
            f"SHA-256 mismatch: got {digest}, expected {expected_sha256}. "
            "Refusing to use the downloaded file.")
    tmp.replace(dest)
    print(f"Saved {dest} (SHA-256 verified)")
    return dest
