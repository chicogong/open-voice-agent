"""Versioned, portable replay-corpus manifest with provenance checks."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Literal, cast

REPLAY_MANIFEST_SCHEMA_VERSION = 1
SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")

DataClassification = Literal["public", "synthetic", "private"]
ReplayOutcome = Literal["completed", "interrupted", "no_speech", "failure"]


class ReplayManifestError(ValueError):
    """The replay manifest is invalid, unsafe, or does not match its audio."""


@dataclass(frozen=True, slots=True)
class CorpusMetadata:
    name: str
    version: str
    license: str
    source: str


@dataclass(frozen=True, slots=True)
class ReplayAudioSource:
    path: PurePosixPath
    sha256: str
    license: str
    source: str
    classification: DataClassification
    redistribution_allowed: bool
    language: str


@dataclass(frozen=True, slots=True)
class SpeechInterval:
    """Human-reviewed half-open speech interval in source-audio milliseconds."""

    start_ms: int
    end_ms: int


@dataclass(frozen=True, slots=True)
class ReplayExpectation:
    outcome: ReplayOutcome
    transcript_contains: tuple[str, ...] = ()
    min_speech_segments: int = 0
    speech_intervals_ms: tuple[SpeechInterval, ...] | None = None


@dataclass(frozen=True, slots=True)
class ReplayCase:
    id: str
    audio: ReplayAudioSource
    tags: tuple[str, ...]
    expected: ReplayExpectation


@dataclass(frozen=True, slots=True)
class ReplayManifest:
    schema_version: int
    corpus: CorpusMetadata
    cases: tuple[ReplayCase, ...]


def load_replay_manifest(path: Path) -> ReplayManifest:
    """Load and validate a replay manifest without reading its audio files."""
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ReplayManifestError(f"cannot read replay manifest: {error}") from error
    root = _object(raw, "manifest")
    schema_version = _integer(root, "schema_version")
    if schema_version != REPLAY_MANIFEST_SCHEMA_VERSION:
        raise ReplayManifestError(
            f"unsupported replay manifest schema_version: {schema_version}"
        )

    corpus_raw = _object(root.get("corpus"), "corpus")
    corpus = CorpusMetadata(
        name=_text(corpus_raw, "name"),
        version=_text(corpus_raw, "version"),
        license=_text(corpus_raw, "license"),
        source=_text(corpus_raw, "source"),
    )
    cases_raw = root.get("cases")
    if not isinstance(cases_raw, list) or not cases_raw:
        raise ReplayManifestError("cases must be a non-empty array")
    cases = tuple(_parse_case(item, index) for index, item in enumerate(cases_raw))
    ids = [case.id for case in cases]
    if len(ids) != len(set(ids)):
        raise ReplayManifestError("case ids must be unique")
    return ReplayManifest(schema_version, corpus, cases)


def verify_replay_audio(manifest_path: Path, audio: ReplayAudioSource) -> Path:
    """Resolve one safe relative audio path and verify its declared SHA-256."""
    resolved = manifest_path.parent.joinpath(*audio.path.parts).resolve()
    corpus_root = manifest_path.parent.resolve()
    if not resolved.is_relative_to(corpus_root):  # defense in depth after parser checks
        raise ReplayManifestError(f"audio path escapes corpus root: {audio.path}")
    digest_builder = hashlib.sha256()
    try:
        with resolved.open("rb") as source:
            while chunk := source.read(1024 * 1024):
                digest_builder.update(chunk)
    except OSError as error:
        raise ReplayManifestError(f"cannot read replay audio {audio.path}: {error}") from error
    digest = digest_builder.hexdigest()
    if digest != audio.sha256:
        raise ReplayManifestError(
            f"audio checksum mismatch for {audio.path}: expected {audio.sha256}, got {digest}"
        )
    return resolved


def _parse_case(value: object, index: int) -> ReplayCase:
    item = _object(value, f"cases[{index}]")
    audio_raw = _object(item.get("audio"), f"cases[{index}].audio")
    raw_path = _text(audio_raw, "path")
    audio_path = PurePosixPath(raw_path)
    if audio_path.is_absolute() or not audio_path.parts or ".." in audio_path.parts:
        raise ReplayManifestError(f"audio path must stay relative to the corpus: {raw_path}")
    checksum = _text(audio_raw, "sha256")
    if SHA256_PATTERN.fullmatch(checksum) is None:
        raise ReplayManifestError("audio sha256 must be 64 lowercase hexadecimal characters")
    classification = _text(audio_raw, "classification")
    if classification not in {"public", "synthetic", "private"}:
        raise ReplayManifestError(
            "audio classification must be public, synthetic, or private"
        )
    redistribution_allowed = _boolean(audio_raw, "redistribution_allowed")
    if classification == "private" and redistribution_allowed:
        raise ReplayManifestError("private audio cannot be marked redistribution_allowed")
    tags_raw = item.get("tags")
    if not isinstance(tags_raw, list) or not tags_raw:
        raise ReplayManifestError(f"cases[{index}].tags must be a non-empty array")
    tags = tuple(_plain_text(value, f"cases[{index}].tags") for value in tags_raw)
    expected_raw = _object(item.get("expected"), f"cases[{index}].expected")
    outcome = _text(expected_raw, "outcome")
    if outcome not in {"completed", "interrupted", "no_speech", "failure"}:
        raise ReplayManifestError(f"unsupported replay outcome: {outcome}")
    transcript_raw = expected_raw.get("transcript_contains", [])
    if not isinstance(transcript_raw, list):
        raise ReplayManifestError("transcript_contains must be an array")
    transcript_contains = tuple(
        _plain_text(value, "transcript_contains") for value in transcript_raw
    )
    min_segments = expected_raw.get("min_speech_segments", 0)
    if isinstance(min_segments, bool) or not isinstance(min_segments, int) or min_segments < 0:
        raise ReplayManifestError("min_speech_segments must be a non-negative integer")
    speech_intervals = _parse_speech_intervals(expected_raw, index)

    audio = ReplayAudioSource(
        path=audio_path,
        sha256=checksum,
        license=_text(audio_raw, "license"),
        source=_text(audio_raw, "source"),
        classification=cast(DataClassification, classification),
        redistribution_allowed=redistribution_allowed,
        language=_text(audio_raw, "language"),
    )
    expected = ReplayExpectation(
        outcome=cast(ReplayOutcome, outcome),
        transcript_contains=transcript_contains,
        min_speech_segments=min_segments,
        speech_intervals_ms=speech_intervals,
    )
    return ReplayCase(
        id=_text(item, "id"),
        audio=audio,
        tags=tags,
        expected=expected,
    )


def _parse_speech_intervals(
    expected: Mapping[str, object], case_index: int
) -> tuple[SpeechInterval, ...] | None:
    raw = expected.get("speech_intervals_ms")
    if raw is None:
        return None
    if not isinstance(raw, list):
        raise ReplayManifestError("speech_intervals_ms must be an array")
    intervals: list[SpeechInterval] = []
    previous_end = 0
    for interval_index, value in enumerate(raw):
        label = f"cases[{case_index}].expected.speech_intervals_ms[{interval_index}]"
        item = _object(value, label)
        start_ms = _integer(item, "start_ms")
        end_ms = _integer(item, "end_ms")
        if start_ms < 0 or end_ms <= start_ms:
            raise ReplayManifestError(f"{label} must satisfy 0 <= start_ms < end_ms")
        if intervals and start_ms < previous_end:
            raise ReplayManifestError("speech_intervals_ms must be sorted and non-overlapping")
        intervals.append(SpeechInterval(start_ms=start_ms, end_ms=end_ms))
        previous_end = end_ms
    return tuple(intervals)


def _object(value: object, label: str) -> Mapping[str, object]:
    if not isinstance(value, dict) or not all(isinstance(key, str) for key in value):
        raise ReplayManifestError(f"{label} must be an object")
    return cast(Mapping[str, object], value)


def _text(value: Mapping[str, object], key: str) -> str:
    if key not in value:
        raise ReplayManifestError(f"missing required field: {key}")
    return _plain_text(value[key], key)


def _plain_text(value: object, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ReplayManifestError(f"{label} must be non-empty text")
    return value


def _integer(value: Mapping[str, object], key: str) -> int:
    item = value.get(key)
    if isinstance(item, bool) or not isinstance(item, int):
        raise ReplayManifestError(f"{key} must be an integer")
    return item


def _boolean(value: Mapping[str, object], key: str) -> bool:
    item = value.get(key)
    if not isinstance(item, bool):
        raise ReplayManifestError(f"{key} must be a boolean")
    return item
