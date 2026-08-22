"""Pinned acquisition and integrity verification for Kokoro TTS."""

from __future__ import annotations

import os
import shutil
import tarfile
import time
import urllib.request
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from open_voice_agent.vad.model_store import sha256_file

KOKORO_VERSION = "kokoro-int8-multi-lang-v1_1"
KOKORO_ARCHIVE_ROOT = KOKORO_VERSION
KOKORO_URL = f"https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/{KOKORO_VERSION}.tar.bz2"
KOKORO_ARCHIVE_SHA256 = "a1e94694776049035c4f2c6529f003aaece993c76aae9a78995831c3c4dcafc6"
KOKORO_FILE_SHA256 = {
    "model.int8.onnx": "bda15858163726a492d02a9a727bc263551b86ac77f90812c4b30ff41d380e26",
    "voices.bin": "e64a5a581d8c2a350d848f51c3121657cd83aa07ed6109172177345874a7244c",
    "tokens.txt": "931ab2df2400cd65d580a22402024c2347ced8ae9ea300e545144b1aacc48e14",
    "lexicon-us-en.txt": "7daaab53a181be9885b853a8582bf1838186317e5dadacbcef9c426d6fa0da14",
    "lexicon-zh.txt": "11111d8cd695fba2ace1367a1d0a708b586e6ef5c1f9be91da5d7eef129b651c",
    "phone-zh.fst": "1ac2b6fa56b1442320c4de7db08353bab8963a2b57f365eebcdd3a2d3562f8d7",
    "date-zh.fst": "eb8aa079ae3cb81d8f4404992f39d61a0cb990947512b5b8d1e54d1f6980e718",
    "number-zh.fst": "743f402181fcfebf76cc2f0546b71fa26476e626fbe4e460fb7b4c3a7a8bd5bd",
}


@dataclass(frozen=True, slots=True)
class KokoroModelFiles:
    model: Path
    voices: Path
    tokens: Path
    data_dir: Path
    lexicon_us: Path
    lexicon_zh: Path
    rule_fsts: tuple[Path, ...]

    @classmethod
    def from_directory(cls, directory: Path) -> KokoroModelFiles:
        files = cls(
            model=directory / "model.int8.onnx",
            voices=directory / "voices.bin",
            tokens=directory / "tokens.txt",
            data_dir=directory / "espeak-ng-data",
            lexicon_us=directory / "lexicon-us-en.txt",
            lexicon_zh=directory / "lexicon-zh.txt",
            rule_fsts=(directory / "phone-zh.fst", directory / "date-zh.fst", directory / "number-zh.fst"),
        )
        missing = [path.name for path in files.paths if not path.is_file()]
        if not files.data_dir.is_dir():
            missing.append(files.data_dir.name)
        if missing:
            raise FileNotFoundError(f"TTS model directory is missing: {', '.join(missing)}")
        return files

    @property
    def paths(self) -> tuple[Path, ...]:
        return (self.model, self.voices, self.tokens, self.lexicon_us, self.lexicon_zh, *self.rule_fsts)


def default_kokoro_model_dir() -> Path:
    cache_root = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    return cache_root / "open-voice-agent" / "models" / "tts" / KOKORO_VERSION


def ensure_kokoro_model(
    destination: Path | None = None,
    *,
    url: str = KOKORO_URL,
    archive_sha256: str = KOKORO_ARCHIVE_SHA256,
    file_sha256: dict[str, str] = KOKORO_FILE_SHA256,
    archive_root: str = KOKORO_ARCHIVE_ROOT,
) -> Path:
    """Return a verified model directory, downloading and extracting atomically."""
    target = destination or default_kokoro_model_dir()
    target.parent.mkdir(parents=True, exist_ok=True)
    with _model_lock(target):
        if target.exists():
            return verify_kokoro_model(target, file_sha256=file_sha256)
        archive_path = target.parent / f".{target.name}.tar.bz2.part"
        staging = target.parent / f".{target.name}.extracting"
        try:
            urllib.request.urlretrieve(url, archive_path)  # noqa: S310
            actual_archive_sha = sha256_file(archive_path)
            if actual_archive_sha != archive_sha256:
                message = f"TTS archive checksum mismatch: expected {archive_sha256}, got {actual_archive_sha}"
                raise RuntimeError(message)
            staging.mkdir()
            with tarfile.open(archive_path, "r:bz2") as archive:
                _extract_verified_root(archive, staging, archive_root)
            _verify_model_directory(staging, file_sha256)
            staging.replace(target)
        finally:
            archive_path.unlink(missing_ok=True)
            if staging.exists():
                shutil.rmtree(staging)
    return target


def verify_kokoro_model(
    destination: Path | None = None,
    *,
    file_sha256: dict[str, str] = KOKORO_FILE_SHA256,
) -> Path:
    """Verify an existing model directory without locks, downloads, or writes."""
    target = destination or default_kokoro_model_dir()
    _verify_model_directory(target, file_sha256)
    return target


@contextmanager
def _model_lock(target: Path, *, timeout_s: float = 600.0) -> Iterator[None]:
    lock = target.parent / f".{target.name}.lock"
    started = time.monotonic()
    while True:
        try:
            lock.mkdir()
            break
        except FileExistsError:
            if time.monotonic() - started >= timeout_s:
                raise TimeoutError(f"timed out waiting for TTS model lock: {lock}") from None
            time.sleep(0.05)
    try:
        yield
    finally:
        lock.rmdir()


def _extract_verified_root(archive: tarfile.TarFile, staging: Path, archive_root: str) -> None:
    prefix = PurePosixPath(archive_root)
    extracted_files = 0
    for member in archive.getmembers():
        member_path = PurePosixPath(member.name)
        if not member_path.is_relative_to(prefix) or member_path == prefix:
            continue
        relative = member_path.relative_to(prefix)
        if relative.is_absolute() or ".." in relative.parts:
            raise RuntimeError(f"unsafe TTS archive member: {member.name}")
        destination = staging.joinpath(*relative.parts)
        if member.isdir():
            destination.mkdir(parents=True, exist_ok=True)
            continue
        if not member.isfile():
            raise RuntimeError(f"unsupported TTS archive member: {member.name}")
        source = archive.extractfile(member)
        if source is None:
            raise RuntimeError(f"TTS archive member cannot be read: {member.name}")
        destination.parent.mkdir(parents=True, exist_ok=True)
        with source, destination.open("wb") as output:
            shutil.copyfileobj(source, output)
        extracted_files += 1
    if extracted_files == 0:
        raise RuntimeError("TTS archive did not contain model files")


def _verify_model_directory(directory: Path, checksums: dict[str, str]) -> None:
    files = KokoroModelFiles.from_directory(directory)
    for path in files.paths:
        expected = checksums[path.name]
        actual = sha256_file(path)
        if actual != expected:
            raise RuntimeError(f"TTS model checksum mismatch for {path.name}: expected {expected}, got {actual}")
