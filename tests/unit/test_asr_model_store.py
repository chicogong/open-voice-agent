import hashlib
import io
import tarfile
from pathlib import Path

import pytest

from open_voice_agent.asr.model_store import XAsrModelFiles, ensure_x_asr_model


def _archive(path: Path, root: str, contents: dict[str, bytes]) -> str:
    with tarfile.open(path, "w:bz2") as archive:
        for filename, data in contents.items():
            info = tarfile.TarInfo(f"{root}/{filename}")
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_asr_model_download_extracts_only_verified_files(tmp_path: Path) -> None:
    root = "model-root"
    contents = {name: f"contents-{name}".encode() for name in (
        "encoder.int8.onnx",
        "decoder.onnx",
        "joiner.int8.onnx",
        "tokens.txt",
        "bpe.model",
    )}
    checksums = {name: hashlib.sha256(data).hexdigest() for name, data in contents.items()}
    archive = tmp_path / "model.tar.bz2"
    archive_checksum = _archive(archive, root, contents | {"ignored.txt": b"do not extract"})
    target = tmp_path / "cache" / "model"

    result = ensure_x_asr_model(
        target,
        url=archive.as_uri(),
        archive_sha256=archive_checksum,
        file_sha256=checksums,
        archive_root=root,
    )

    assert result == target
    assert {path.name for path in target.iterdir()} == set(contents)
    assert XAsrModelFiles.from_directory(target).encoder == target / "encoder.int8.onnx"
    assert ensure_x_asr_model(target, url="unused", file_sha256=checksums) == target


def test_asr_model_rejects_corrupt_archive_without_partial_output(tmp_path: Path) -> None:
    archive = tmp_path / "model.tar.bz2"
    _archive(archive, "root", {"encoder.int8.onnx": b"wrong"})
    target = tmp_path / "model"

    with pytest.raises(RuntimeError, match="archive checksum mismatch"):
        ensure_x_asr_model(
            target,
            url=archive.as_uri(),
            archive_sha256="0" * 64,
            file_sha256={"encoder.int8.onnx": "0" * 64},
            archive_root="root",
        )

    assert target.exists() is False
    assert list(tmp_path.glob(".*.part")) == []


def test_asr_model_rejects_corrupt_existing_file(tmp_path: Path) -> None:
    target = tmp_path / "model"
    target.mkdir()
    (target / "encoder.int8.onnx").write_bytes(b"corrupt")

    with pytest.raises(RuntimeError, match="checksum mismatch"):
        ensure_x_asr_model(target, file_sha256={"encoder.int8.onnx": "0" * 64})


def test_asr_model_files_report_missing_components(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="encoder.int8.onnx"):
        XAsrModelFiles.from_directory(tmp_path)
