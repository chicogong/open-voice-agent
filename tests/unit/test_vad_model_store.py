import hashlib
from pathlib import Path

import pytest

from open_voice_agent.vad.model_store import ensure_silero_model, sha256_file


def test_model_download_is_atomic_and_checksum_verified(tmp_path: Path) -> None:
    source = tmp_path / "source.onnx"
    source.write_bytes(b"model-contents")
    checksum = hashlib.sha256(source.read_bytes()).hexdigest()
    target = tmp_path / "cache" / "model.onnx"

    result = ensure_silero_model(target, url=source.as_uri(), expected_sha256=checksum)

    assert result == target
    assert target.read_bytes() == b"model-contents"
    assert sha256_file(target) == checksum
    assert ensure_silero_model(target, url="not-used", expected_sha256=checksum) == target


def test_existing_corrupt_model_is_rejected(tmp_path: Path) -> None:
    target = tmp_path / "model.onnx"
    target.write_bytes(b"corrupt")

    with pytest.raises(RuntimeError, match="checksum mismatch"):
        ensure_silero_model(target, expected_sha256="0" * 64)


def test_download_with_wrong_checksum_does_not_leave_partial_file(tmp_path: Path) -> None:
    source = tmp_path / "source.onnx"
    source.write_bytes(b"wrong")
    target = tmp_path / "cache" / "model.onnx"

    with pytest.raises(RuntimeError, match="checksum mismatch"):
        ensure_silero_model(target, url=source.as_uri(), expected_sha256="0" * 64)

    assert target.exists() is False
    assert target.with_suffix(".onnx.part").exists() is False
