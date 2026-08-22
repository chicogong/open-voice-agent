import hashlib
import io
import tarfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from open_voice_agent.tts.model_store import (
    KokoroModelFiles,
    ensure_kokoro_model,
    verify_kokoro_model,
)

FILENAMES = (
    "model.int8.onnx",
    "voices.bin",
    "tokens.txt",
    "lexicon-us-en.txt",
    "lexicon-zh.txt",
    "phone-zh.fst",
    "date-zh.fst",
    "number-zh.fst",
)


def _archive(path: Path, root: str, contents: dict[str, bytes]) -> str:
    with tarfile.open(path, "w:bz2") as archive:
        for filename, data in contents.items():
            info = tarfile.TarInfo(f"{root}/{filename}")
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_tts_model_download_extracts_and_verifies_model_root(tmp_path: Path) -> None:
    root = "kokoro"
    contents = {name: f"content-{name}".encode() for name in FILENAMES}
    contents["espeak-ng-data/phontab"] = b"phoneme data"
    checksums = {name: hashlib.sha256(contents[name]).hexdigest() for name in FILENAMES}
    archive = tmp_path / "model.tar.bz2"
    archive_sha = _archive(archive, root, contents)
    target = tmp_path / "cache" / "model"

    result = ensure_kokoro_model(
        target,
        url=archive.as_uri(),
        archive_sha256=archive_sha,
        file_sha256=checksums,
        archive_root=root,
    )

    assert result == target
    assert KokoroModelFiles.from_directory(target).model == target / "model.int8.onnx"
    assert (target / "espeak-ng-data/phontab").read_bytes() == b"phoneme data"
    assert ensure_kokoro_model(target, url="unused", file_sha256=checksums) == target
    assert verify_kokoro_model(target, file_sha256=checksums) == target


def test_tts_model_rejects_bad_archive_and_missing_files(tmp_path: Path) -> None:
    archive = tmp_path / "model.tar.bz2"
    _archive(archive, "root", {"file": b"bad"})
    target = tmp_path / "model"

    with pytest.raises(RuntimeError, match="archive checksum mismatch"):
        ensure_kokoro_model(
            target,
            url=archive.as_uri(),
            archive_sha256="0" * 64,
            file_sha256={},
            archive_root="root",
        )
    assert not target.exists()

    with pytest.raises(FileNotFoundError, match="model.int8.onnx"):
        KokoroModelFiles.from_directory(tmp_path)


def test_tts_model_rejects_corrupt_existing_file(tmp_path: Path) -> None:
    target = tmp_path / "model"
    target.mkdir()
    for filename in FILENAMES:
        (target / filename).write_bytes(b"corrupt")
    (target / "espeak-ng-data").mkdir()
    checksums = {name: "0" * 64 for name in FILENAMES}

    with pytest.raises(RuntimeError, match="checksum mismatch"):
        ensure_kokoro_model(target, file_sha256=checksums)


def test_tts_archive_requires_files_inside_expected_root(tmp_path: Path) -> None:
    archive = tmp_path / "empty.tar.bz2"
    checksum = _archive(archive, "other", {"file": b"data"})

    with pytest.raises(RuntimeError, match="did not contain"):
        ensure_kokoro_model(
            tmp_path / "target",
            url=archive.as_uri(),
            archive_sha256=checksum,
            file_sha256={},
            archive_root="expected",
        )


def test_tts_model_concurrent_downloads_share_one_atomic_result(tmp_path: Path) -> None:
    contents = {name: f"content-{name}".encode() for name in FILENAMES}
    contents["espeak-ng-data/phontab"] = b"phoneme data"
    checksums = {name: hashlib.sha256(contents[name]).hexdigest() for name in FILENAMES}
    archive = tmp_path / "model.tar.bz2"
    archive_sha = _archive(archive, "root", contents)
    target = tmp_path / "cache" / "model"

    def ensure() -> Path:
        return ensure_kokoro_model(
            target,
            url=archive.as_uri(),
            archive_sha256=archive_sha,
            file_sha256=checksums,
            archive_root="root",
        )

    with ThreadPoolExecutor(max_workers=2) as executor:
        results = list(executor.map(lambda _: ensure(), range(2)))

    assert results == [target, target]
    assert not list(target.parent.glob(".*.part"))
    assert not list(target.parent.glob("*.lock"))
