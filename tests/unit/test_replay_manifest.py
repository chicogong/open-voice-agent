import hashlib
import json
from pathlib import Path

import pytest

from open_voice_agent.evaluation import (
    REPLAY_MANIFEST_SCHEMA_VERSION,
    ReplayManifestError,
    load_replay_manifest,
    verify_replay_audio,
)


def manifest_payload(checksum: str) -> dict[str, object]:
    return {
        "schema_version": 1,
        "corpus": {
            "name": "public-controls",
            "version": "2026.08",
            "license": "CC0-1.0",
            "source": "project-generated deterministic controls",
        },
        "cases": [
            {
                "id": "clean-short-zh",
                "audio": {
                    "path": "audio/clean-short-zh.wav",
                    "sha256": checksum,
                    "license": "CC0-1.0",
                    "source": "synthetic control generated for this corpus",
                    "classification": "synthetic",
                    "redistribution_allowed": True,
                    "language": "zh-CN",
                },
                "tags": ["clean", "short"],
                "expected": {
                    "outcome": "completed",
                    "transcript_contains": ["你好"],
                    "min_speech_segments": 1,
                },
            }
        ],
    }


def write_manifest(path: Path, payload: dict[str, object]) -> None:
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_replay_manifest_loads_provenance_and_verifies_audio(tmp_path: Path) -> None:
    audio = tmp_path / "audio" / "clean-short-zh.wav"
    audio.parent.mkdir()
    audio.write_bytes(b"deterministic pcm fixture")
    checksum = hashlib.sha256(audio.read_bytes()).hexdigest()
    manifest_path = tmp_path / "manifest.json"
    write_manifest(manifest_path, manifest_payload(checksum))

    manifest = load_replay_manifest(manifest_path)

    assert manifest.schema_version == REPLAY_MANIFEST_SCHEMA_VERSION
    assert manifest.corpus.license == "CC0-1.0"
    assert manifest.cases[0].tags == ("clean", "short")
    assert manifest.cases[0].audio.classification == "synthetic"
    assert manifest.cases[0].audio.redistribution_allowed is True
    assert manifest.cases[0].expected.transcript_contains == ("你好",)
    assert verify_replay_audio(manifest_path, manifest.cases[0].audio) == audio


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (("schema_version", 2), "unsupported replay manifest"),
        (("audio.path", "../private.wav"), "stay relative"),
        (("audio.sha256", "ABC"), "64 lowercase"),
        (("audio.classification", "unknown"), "classification"),
        (("audio.classification", "private"), "private audio cannot be marked"),
        (("audio.source", ""), "source must be non-empty"),
        (("expected.outcome", "maybe"), "unsupported replay outcome"),
    ],
)
def test_replay_manifest_rejects_unsafe_or_unverifiable_fields(
    tmp_path: Path,
    change: tuple[str, object],
    message: str,
) -> None:
    payload = manifest_payload("0" * 64)
    path, value = change
    if path == "schema_version":
        payload[path] = value
    else:
        section, key = path.split(".")
        case = payload["cases"][0]  # type: ignore[index]
        case[section][key] = value  # type: ignore[index]
    manifest_path = tmp_path / "manifest.json"
    write_manifest(manifest_path, payload)

    with pytest.raises(ReplayManifestError, match=message):
        load_replay_manifest(manifest_path)


def test_replay_manifest_rejects_duplicate_ids_and_checksum_drift(tmp_path: Path) -> None:
    audio = tmp_path / "audio" / "clean-short-zh.wav"
    audio.parent.mkdir()
    audio.write_bytes(b"changed")
    payload = manifest_payload("0" * 64)
    payload["cases"].append(payload["cases"][0])  # type: ignore[union-attr,index]
    duplicate_path = tmp_path / "duplicates.json"
    write_manifest(duplicate_path, payload)
    with pytest.raises(ReplayManifestError, match="case ids must be unique"):
        load_replay_manifest(duplicate_path)

    payload["cases"] = [payload["cases"][0]]  # type: ignore[index]
    manifest_path = tmp_path / "manifest.json"
    write_manifest(manifest_path, payload)
    manifest = load_replay_manifest(manifest_path)
    with pytest.raises(ReplayManifestError, match="checksum mismatch"):
        verify_replay_audio(manifest_path, manifest.cases[0].audio)
