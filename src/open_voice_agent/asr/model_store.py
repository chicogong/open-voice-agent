"""Pinned acquisition and integrity verification for the local X-ASR model."""

from __future__ import annotations

import os
import shutil
import tarfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from open_voice_agent.vad.model_store import sha256_file

X_ASR_VERSION = "x-asr-zh-en-punct-int8-160ms-2026-06-05"
X_ASR_ARCHIVE_ROOT = "sherpa-onnx-x-asr-160ms-streaming-zipformer-transducer-zh-en-punct-int8-2026-06-05"
X_ASR_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/"
    f"{X_ASR_ARCHIVE_ROOT}.tar.bz2"
)
X_ASR_ARCHIVE_SHA256 = "8a6fca056e1a342546edd78be4d50274e2c01898e7b8ae8fc336f6410319c399"
X_ASR_FILE_SHA256 = {
    "encoder.int8.onnx": "68633dced8b8891be5b9309496cd939bbeba9188f1c1774957196f11a491aa25",
    "decoder.onnx": "a1cbc9eac2d5e3fb6617a218c67ad6daaa7f4e0fd225f08b2c22ab0413c8c257",
    "joiner.int8.onnx": "aedb7fa697b2ab43f20499826fff7c997eea7d67db77be97769aeeeb726e63b3",
    "tokens.txt": "b818a60878b9aae978cbb8ad594acbd403d76d1af2e31ef4197c84e2dbdba27c",
    "bpe.model": "f87a38025a5fdd1e4e9591f6a44bb81295097ce0b80df6f4ab9f44e52c64ca5f",
}


@dataclass(frozen=True, slots=True)
class XAsrModelFiles:
    encoder: Path
    decoder: Path
    joiner: Path
    tokens: Path
    bpe: Path

    @classmethod
    def from_directory(cls, directory: Path) -> XAsrModelFiles:
        files = cls(
            encoder=directory / "encoder.int8.onnx",
            decoder=directory / "decoder.onnx",
            joiner=directory / "joiner.int8.onnx",
            tokens=directory / "tokens.txt",
            bpe=directory / "bpe.model",
        )
        missing = [path.name for path in files.paths if not path.is_file()]
        if missing:
            raise FileNotFoundError(f"ASR model directory is missing: {', '.join(missing)}")
        return files

    @property
    def paths(self) -> tuple[Path, ...]:
        return (self.encoder, self.decoder, self.joiner, self.tokens, self.bpe)


def default_x_asr_model_dir() -> Path:
    cache_root = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    return cache_root / "open-voice-agent" / "models" / "asr" / X_ASR_VERSION


def ensure_x_asr_model(
    destination: Path | None = None,
    *,
    url: str = X_ASR_URL,
    archive_sha256: str = X_ASR_ARCHIVE_SHA256,
    file_sha256: dict[str, str] = X_ASR_FILE_SHA256,
    archive_root: str = X_ASR_ARCHIVE_ROOT,
) -> Path:
    """Return a verified model directory, downloading and extracting atomically."""
    target = destination or default_x_asr_model_dir()
    if target.exists():
        _verify_model_directory(target, file_sha256)
        return target

    target.parent.mkdir(parents=True, exist_ok=True)
    archive_path = target.parent / f".{target.name}.tar.bz2.part"
    staging = target.parent / f".{target.name}.extracting"
    try:
        urllib.request.urlretrieve(url, archive_path)  # noqa: S310
        actual_archive_sha = sha256_file(archive_path)
        if actual_archive_sha != archive_sha256:
            raise RuntimeError(f"ASR archive checksum mismatch: expected {archive_sha256}, got {actual_archive_sha}")
        staging.mkdir()
        with tarfile.open(archive_path, "r:bz2") as archive:
            for filename in file_sha256:
                member = archive.getmember(f"{archive_root}/{filename}")
                if not member.isfile():
                    raise RuntimeError(f"ASR archive member is not a file: {filename}")
                source = archive.extractfile(member)
                if source is None:
                    raise RuntimeError(f"ASR archive member cannot be read: {filename}")
                with source, (staging / filename).open("wb") as output:
                    shutil.copyfileobj(source, output)
        _verify_model_directory(staging, file_sha256)
        staging.replace(target)
    finally:
        archive_path.unlink(missing_ok=True)
        if staging.exists():
            shutil.rmtree(staging)
    return target


def _verify_model_directory(directory: Path, checksums: dict[str, str]) -> None:
    for filename, expected in checksums.items():
        path = directory / filename
        if not path.is_file():
            raise RuntimeError(f"ASR model file is missing: {filename}")
        actual = sha256_file(path)
        if actual != expected:
            raise RuntimeError(f"ASR model checksum mismatch for {filename}: expected {expected}, got {actual}")
