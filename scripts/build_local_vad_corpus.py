#!/usr/bin/env python3
"""Build a local-only deterministic VAD control corpus with macOS voices."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import shutil
import subprocess
import tempfile
import wave
from array import array
from dataclasses import dataclass
from pathlib import Path

SAMPLE_RATE = 16_000


@dataclass(frozen=True, slots=True)
class SpeechSource:
    name: str
    voice: str
    language: str
    text: str


@dataclass(frozen=True, slots=True)
class Scenario:
    case_id: str
    source: str | None
    tags: tuple[str, ...]
    gain: float = 1.0
    noise_peak: int = 0
    echo: bool = False
    duration_ms: int = 3_000


SOURCES = (
    SpeechSource(
        "zh-long",
        "Tingting",
        "zh-CN",
        "你好，我是开放语音助手。现在正在测试语音活动检测和自然停顿。",
    ),
    SpeechSource("zh-short", "Tingting", "zh-CN", "好的。"),
    SpeechSource("zh-backchannel", "Tingting", "zh-CN", "嗯。"),
    SpeechSource(
        "en-long",
        "Samantha",
        "en-US",
        "Hello, this is a deterministic local voice activity detection control.",
    ),
)

SCENARIOS = (
    Scenario("clean-zh", "zh-long", ("clean", "zh-CN")),
    Scenario("short-zh", "zh-short", ("clean", "short", "zh-CN")),
    Scenario("backchannel-zh", "zh-backchannel", ("clean", "backchannel", "short", "zh-CN")),
    Scenario("quiet-zh", "zh-long", ("quiet", "zh-CN"), gain=0.08),
    Scenario("noisy-zh", "zh-long", ("noisy", "zh-CN"), gain=0.65, noise_peak=1_600),
    Scenario(
        "simulated-far-field-zh",
        "zh-long",
        ("simulated-far-field", "echo", "zh-CN"),
        gain=0.22,
        noise_peak=300,
        echo=True,
    ),
    Scenario("clean-en", "en-long", ("clean", "en-US")),
    Scenario("silence", None, ("no-speech", "silence")),
    Scenario("broadband-noise", None, ("no-speech", "noise"), noise_peak=5_000),
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    require_command("say")
    require_command("ffmpeg")
    build_corpus(args.output.resolve())
    print(args.output.resolve() / "manifest.json")


def build_corpus(output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    audio_dir = output / "audio"
    audio_dir.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="ova-vad-sources-") as temporary:
        source_dir = Path(temporary)
        speech = {item.name: synthesize(item, source_dir) for item in SOURCES}
        source_by_name = {item.name: item for item in SOURCES}
        cases = []
        for scenario_index, scenario in enumerate(SCENARIOS):
            path = audio_dir / f"{scenario.case_id}.wav"
            intervals = write_scenario(
                path,
                speech.get(scenario.source) if scenario.source is not None else None,
                scenario,
                seed=20260812 + scenario_index,
            )
            language = (
                source_by_name[scenario.source].language
                if scenario.source is not None
                else "und"
            )
            cases.append(manifest_case(path, output, scenario, language, intervals))
    manifest = {
        "schema_version": 1,
        "corpus": {
            "name": "local-synthetic-vad-controls",
            "version": "2026.08.12",
            "license": "local-only",
            "source": "generated locally with macOS system voices and deterministic PCM transforms",
        },
        "cases": cases,
    }
    (output / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def synthesize(source: SpeechSource, directory: Path) -> array[int]:
    aiff = directory / f"{source.name}.aiff"
    wav_path = directory / f"{source.name}.wav"
    subprocess.run(
        ["say", "-v", source.voice, "-o", str(aiff), source.text],
        check=True,
    )
    subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(aiff),
            "-af",
            (
                "silenceremove=start_periods=1:start_duration=0.02:start_threshold=-45dB:"
                "stop_periods=-1:stop_duration=0.04:stop_threshold=-45dB,"
                "aresample=16000,aformat=sample_fmts=s16:channel_layouts=mono"
            ),
            str(wav_path),
        ],
        check=True,
    )
    with wave.open(str(wav_path), "rb") as wav_file:
        if wav_file.getparams()[:3] != (1, 2, SAMPLE_RATE):
            raise RuntimeError(f"unexpected synthesized WAV format: {wav_file.getparams()}")
        samples = array("h")
        samples.frombytes(wav_file.readframes(wav_file.getnframes()))
    if not samples:
        raise RuntimeError(f"system voice {source.voice!r} produced no speech")
    return samples


def write_scenario(
    path: Path,
    source: array[int] | None,
    scenario: Scenario,
    *,
    seed: int,
) -> list[dict[str, int]]:
    randomizer = random.Random(seed)
    if source is None:
        samples = array("h", [0] * milliseconds_to_samples(scenario.duration_ms))
        add_noise(samples, scenario.noise_peak, randomizer)
        intervals: list[dict[str, int]] = []
    else:
        leading_ms = 400
        trailing_ms = 900
        speech = apply_gain(source, scenario.gain)
        if scenario.echo:
            speech = add_echo(speech)
        samples = array(
            "h",
            [0]
            * (milliseconds_to_samples(leading_ms) + len(speech) + milliseconds_to_samples(trailing_ms)),
        )
        offset = milliseconds_to_samples(leading_ms)
        for index, value in enumerate(speech):
            samples[offset + index] = value
        add_noise(samples, scenario.noise_peak, randomizer)
        source_duration_ms = samples_to_milliseconds(len(source))
        intervals = [{"start_ms": leading_ms, "end_ms": leading_ms + source_duration_ms}]
    with wave.open(str(path), "wb") as destination:
        destination.setnchannels(1)
        destination.setsampwidth(2)
        destination.setframerate(SAMPLE_RATE)
        destination.writeframes(samples.tobytes())
    return intervals


def apply_gain(samples: array[int], gain: float) -> array[int]:
    return array("h", (clip(round(sample * gain)) for sample in samples))


def add_echo(samples: array[int]) -> array[int]:
    taps = ((milliseconds_to_samples(55), 0.28), (milliseconds_to_samples(125), 0.13))
    result = array("h", [0] * (len(samples) + taps[-1][0]))
    for index, sample in enumerate(samples):
        result[index] = clip(result[index] + sample)
        for delay, gain in taps:
            result[index + delay] = clip(result[index + delay] + round(sample * gain))
    return result


def add_noise(samples: array[int], peak: int, randomizer: random.Random) -> None:
    if peak <= 0:
        return
    for index, sample in enumerate(samples):
        samples[index] = clip(sample + randomizer.randint(-peak, peak))


def manifest_case(
    path: Path,
    corpus_root: Path,
    scenario: Scenario,
    language: str,
    intervals: list[dict[str, int]],
) -> dict[str, object]:
    return {
        "id": scenario.case_id,
        "audio": {
            "path": path.relative_to(corpus_root).as_posix(),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "license": "local-only",
            "source": "generated by scripts/build_local_vad_corpus.py",
            "classification": "private",
            "redistribution_allowed": False,
            "language": language,
        },
        "tags": list(scenario.tags),
        "expected": {
            "outcome": "no_speech" if not intervals else "completed",
            "speech_intervals_ms": intervals,
        },
    }


def milliseconds_to_samples(milliseconds: int) -> int:
    return round(milliseconds * SAMPLE_RATE / 1000)


def samples_to_milliseconds(samples: int) -> int:
    return math.ceil(samples * 1000 / SAMPLE_RATE)


def clip(value: int) -> int:
    return min(32_767, max(-32_768, value))


def require_command(name: str) -> None:
    if shutil.which(name) is None:
        raise RuntimeError(f"required command is unavailable: {name}")


if __name__ == "__main__":
    main()
