"""Pinned acquisition and integrity verification for the Silero model."""

from __future__ import annotations

import hashlib
import os
import urllib.request
from pathlib import Path

SILERO_VAD_VERSION = "6.2.1"
SILERO_VAD_URL = (
    "https://raw.githubusercontent.com/snakers4/silero-vad/"
    "v6.2.1/src/silero_vad/data/silero_vad.onnx"
)
SILERO_VAD_SHA256 = "1a153a22f4509e292a94e67d6f9b85e8deb25b4988682b7e174c65279d8788e3"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def default_model_path() -> Path:
    cache_root = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    return cache_root / "open-voice-agent" / "models" / SILERO_VAD_VERSION / "silero_vad.onnx"


def ensure_silero_model(
    destination: Path | None = None,
    *,
    url: str = SILERO_VAD_URL,
    expected_sha256: str = SILERO_VAD_SHA256,
) -> Path:
    """Return a verified model, downloading atomically when absent."""
    target = destination or default_model_path()
    if target.exists():
        actual = sha256_file(target)
        if actual != expected_sha256:
            raise RuntimeError(f"model checksum mismatch: expected {expected_sha256}, got {actual}")
        return target

    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(f"{target.suffix}.part")
    try:
        urllib.request.urlretrieve(url, temporary)  # noqa: S310
        actual = sha256_file(temporary)
        if actual != expected_sha256:
            raise RuntimeError(f"model checksum mismatch: expected {expected_sha256}, got {actual}")
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)
    return target
