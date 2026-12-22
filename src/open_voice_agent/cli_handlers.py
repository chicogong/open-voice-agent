"""CLI execution handlers for validation, demo, golden run, and browser commands."""

from __future__ import annotations

import asyncio
import os
import signal
import subprocess
import sys
import time
import wave
from pathlib import Path
from typing import Any

from open_voice_agent.evaluation import (
    load_replay_manifest,
    verify_replay_audio,
)
from open_voice_agent.runtime.events import RoundState
from open_voice_agent.runtime.session import SessionRuntime
from open_voice_agent.testing import CollectingAudioSink, FakeASR, FakeLLM, FakeTTS
from open_voice_agent.transport.config import BrowserServerConfig
from open_voice_agent.vad import (
    SileroVadOnnx,
    VadModelSpec,
    VadProcessor,
    compare_vad,
    ensure_silero_model,
    get_vad_profile,
    validate_wave,
)


def _terminate_worker_tree(process: subprocess.Popen[str]) -> None:
    """Stop the bounded Golden Run worker and any processes it started."""

    if os.name == "posix":
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            return
        try:
            process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            pass
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        if process.poll() is None:
            process.wait()
        return
    if process.poll() is not None:
        return
    if os.name == "nt":
        try:
            subprocess.run(
                ["taskkill", "/PID", str(process.pid), "/T", "/F"],
                check=False,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=5,
            )
        except (OSError, subprocess.TimeoutExpired):
            process.kill()
        process.wait()
        return
    process.kill()
    process.wait()


def run_bounded_golden_worker(
    *,
    audio_path: Path,
    output_path: Path,
    timeout: float,
    terminate_fn: Any = None,
) -> str:
    """Execute model loading and the software cascade inside one bounded process tree."""

    popen_options: dict[str, Any] = {
        "stdout": subprocess.PIPE,
        "stderr": subprocess.PIPE,
        "text": True,
    }
    if os.name == "posix":
        popen_options["start_new_session"] = True
    elif os.name == "nt":
        popen_options["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    process = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "open_voice_agent._golden_worker",
            "--audio",
            str(audio_path),
            "--output",
            str(output_path),
        ],
        **popen_options,
    )
    try:
        stdout, stderr = process.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        (terminate_fn or _terminate_worker_tree)(process)
        raise
    stdout_text = str(stdout)
    stderr_text = str(stderr)
    if process.returncode != 0:
        raise RuntimeError(stderr_text.strip() or stdout_text.strip() or "Golden Run worker failed")
    return stdout_text


async def run_demo() -> dict[str, Any]:
    """Interrupt three rounds, then prove a fourth can complete cleanly."""
    llm = FakeLLM(["The fourth ", "round is clean."], delay_s=0.02)
    sink = CollectingAudioSink()
    runtime = SessionRuntime(
        "demo-session",
        asr=FakeASR("continue"),
        llm=llm,
        tts=FakeTTS(duration_ms=120),
        audio_sink=sink,
    )

    interrupted: list[str] = []
    for index in range(1, 4):
        round_id = f"round-{index}"
        task = runtime.start_round(round_id, b"demo-pcm")
        while runtime.controller.active_round is not None:
            if runtime.controller.active_round.state is RoundState.THINKING:
                break
            await asyncio.sleep(0)
        # THINKING is published before the inner provider task is assigned.
        # Yield once so the demo always interrupts that task, not the wrapper.
        await asyncio.sleep(0)
        await runtime.interrupt_active(reason="demo_barge_in")
        try:
            await task
        except asyncio.CancelledError:
            pass
        interrupted.append(round_id)

    llm.delay_s = 0
    result = await runtime.start_round("round-4", b"demo-pcm")
    for frame in sink.frames:
        runtime.acknowledge_played(frame.round_id, frame.frame_id)
    playback = runtime.playback.snapshot("round-4")
    return {
        "interrupted_rounds": interrupted,
        "completed_round": result.round_id,
        "response_text": result.response_text,
        "sent_frames": playback.sent_frames,
        "played_frames": playback.played_frames,
        "stale_events": runtime.controller.stale_event_count,
    }


def run_vad_validation(wav_path: Path, model_path: Path | None = None) -> dict[str, Any]:
    verified_model = ensure_silero_model(model_path)
    processor = VadProcessor(SileroVadOnnx(verified_model))
    return validate_wave(wav_path, processor).as_dict()


def parse_vad_model_spec(value: str) -> VadModelSpec:
    label, separator, raw_path = value.partition("=")
    if not separator or not label or not raw_path:
        raise ValueError("model must use LABEL=PATH")
    return VadModelSpec(label=label, path=Path(raw_path))


def run_vad_comparison(wav_path: Path, model_values: list[str]) -> list[dict[str, Any]]:
    if model_values:
        models = tuple(parse_vad_model_spec(value) for value in model_values)
    else:
        models = (VadModelSpec(label="official-v6.2.1", path=ensure_silero_model()),)
    return [result.as_dict() for result in compare_vad(wav_path, models)]


def run_vad_benchmark(
    manifest_path: Path,
    model_path: Path | None,
    profile_name: str,
    output_dir: Path | None,
) -> dict[str, Any]:
    from open_voice_agent.evaluation.vad_corpus import (
        VadCorpusRunner,
        vad_corpus_report_html,
        vad_corpus_report_json,
        vad_corpus_report_junit,
    )
    from open_voice_agent.vad.model_store import sha256_file

    manifest = load_replay_manifest(manifest_path)
    verified_model = ensure_silero_model(model_path)
    profile = get_vad_profile(profile_name)
    processor = VadProcessor(SileroVadOnnx(verified_model), profile.build_policy())
    report = VadCorpusRunner(
        manifest_path,
        manifest,
        processor,
        environment={
            "model": str(verified_model),
            "model_sha256": sha256_file(verified_model),
            "profile": profile.name,
        },
    ).run()
    result = report.as_dict()
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        artifacts = {
            "json": output_dir / "vad-report.json",
            "junit": output_dir / "vad-report.xml",
            "html": output_dir / "vad-report.html",
        }
        artifacts["json"].write_text(vad_corpus_report_json(report), encoding="utf-8")
        artifacts["junit"].write_text(vad_corpus_report_junit(report), encoding="utf-8")
        artifacts["html"].write_text(vad_corpus_report_html(report), encoding="utf-8")
        result["artifacts"] = {name: str(path) for name, path in artifacts.items()}
    return result


def run_browser(config: BrowserServerConfig) -> None:
    from open_voice_agent.transport import run_browser_server

    run_browser_server(config)


async def run_llm_validation(prompt: str, ollama_url: str, model: str) -> dict[str, Any]:
    from open_voice_agent.llm import OllamaStreamingLlm

    provider = OllamaStreamingLlm(base_url=ollama_url, model=model)
    started = time.perf_counter()
    first_chunk_at: float | None = None
    chunks: list[str] = []
    async for chunk in provider.stream(prompt):
        if first_chunk_at is None:
            first_chunk_at = time.perf_counter()
        chunks.append(chunk)
    finished = time.perf_counter()
    metrics = provider.last_metrics
    return {
        "model": model,
        "response": "".join(chunks),
        "chunks": len(chunks),
        "first_chunk_ms": round((first_chunk_at - started) * 1000, 1) if first_chunk_at is not None else None,
        "total_ms": round((finished - started) * 1000, 1),
        "prompt_tokens": metrics.prompt_tokens if metrics is not None else None,
        "completion_tokens": metrics.completion_tokens if metrics is not None else None,
        "tokens_per_second": round(metrics.tokens_per_second, 2)
        if metrics is not None and metrics.tokens_per_second is not None
        else None,
    }


async def run_tts_validation(
    text: str,
    model_dir: Path | None,
    speaker: int,
    speed: float,
    output: Path,
) -> dict[str, Any]:
    from open_voice_agent.tts import KokoroStreamingTts, ensure_kokoro_model

    verified_dir = ensure_kokoro_model(model_dir)
    started_load = time.perf_counter()
    provider = KokoroStreamingTts.from_model_dir(verified_dir, speaker_id=speaker, speed=speed)
    loaded = time.perf_counter()
    frames = []
    first_frame_at: float | None = None
    async for frame in provider.synthesize(text, round_id="validation"):
        if first_frame_at is None:
            first_frame_at = time.perf_counter()
        frames.append(frame)
    finished = time.perf_counter()
    output.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(output), "wb") as destination:
        destination.setnchannels(1)
        destination.setsampwidth(2)
        destination.setframerate(provider.sample_rate)
        destination.writeframes(b"".join(frame.payload for frame in frames))
    audio_ms = sum(frame.duration_ms for frame in frames)
    synthesis_ms = (finished - loaded) * 1000
    return {
        "model_dir": str(verified_dir),
        "speaker": speaker,
        "sample_rate": provider.sample_rate,
        "frames": len(frames),
        "audio_ms": audio_ms,
        "model_load_ms": round((loaded - started_load) * 1000, 1),
        "first_audio_ms": round((first_frame_at - loaded) * 1000, 1) if first_frame_at is not None else None,
        "synthesis_ms": round(synthesis_ms, 1),
        "realtime_factor": round(synthesis_ms / audio_ms, 4) if audio_ms else None,
        "output": str(output),
    }


async def run_streaming_tts_validation(
    text: str,
    *,
    url: str,
    protocol: str,
    sample_rate: int,
    voice: str | None,
    model: str | None,
    api_key: str | None,
    output: Path,
) -> dict[str, Any]:
    from typing import cast

    from open_voice_agent.tts import (
        StreamingInputTTSConfig,
        StreamingTtsProtocol,
        WebSocketStreamingTTSProvider,
    )

    provider = WebSocketStreamingTTSProvider(
        StreamingInputTTSConfig(
            url=url,
            protocol=cast(StreamingTtsProtocol, protocol),
            sample_rate=sample_rate,
            api_key=api_key,
            voice=voice,
            model=model,
        )
    )
    frames = []
    started = time.perf_counter()
    first_frame_at: float | None = None
    try:
        stream = await provider.open_stream(round_id="validation")
        try:
            async def _sender() -> None:
                await stream.send_text(text)
                await stream.flush()

            sender_task = asyncio.create_task(_sender())
            async for frame in stream.frames():
                if first_frame_at is None:
                    first_frame_at = time.perf_counter()
                frames.append(frame)
            await sender_task
        finally:
            await stream.aclose()
    finally:
        await provider.aclose()
    finished = time.perf_counter()
    output.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(output), "wb") as destination:
        destination.setnchannels(1)
        destination.setsampwidth(2)
        destination.setframerate(sample_rate)
        destination.writeframes(b"".join(frame.payload for frame in frames))
    audio_ms = sum(frame.duration_ms for frame in frames)
    synthesis_ms = (finished - started) * 1000
    return {
        "provider": "streaming",
        "protocol": protocol,
        "url": url,
        "sample_rate": sample_rate,
        "frames": len(frames),
        "audio_ms": audio_ms,
        "first_audio_ms": round((first_frame_at - started) * 1000, 1) if first_frame_at is not None else None,
        "synthesis_ms": round(synthesis_ms, 1),
        "realtime_factor": round(synthesis_ms / audio_ms, 4) if audio_ms else None,
        "output": str(output),
    }


def run_asr_validation(
    wav_path: Path,
    model_dir: Path | None,
    *,
    provider_name: str = "x-asr",
    model_path: Path | None = None,
    realtime: bool = False,
) -> dict[str, Any]:
    from open_voice_agent.asr.evaluation import validate_asr_wave, validate_realtime_asr_wave
    from open_voice_agent.asr.model import StreamingAsr

    recognizer: StreamingAsr
    if provider_name == "x-asr":
        from open_voice_agent.asr.model_store import ensure_x_asr_model
        from open_voice_agent.asr.sherpa import SherpaOnnxRecognizer

        recognizer = SherpaOnnxRecognizer.from_model_dir(ensure_x_asr_model(model_dir)).create_stream()
    else:
        if model_path is None:
            raise ValueError("--model-path is required for ffvoice providers")
        from open_voice_agent.asr.ffvoice import FfVoiceBufferedAsr, FfVoiceLiveAsr

        provider_type = FfVoiceLiveAsr if provider_name == "ffvoice-live" else FfVoiceBufferedAsr
        recognizer = provider_type.from_model_path(model_path).create_stream()

    validator = validate_realtime_asr_wave if realtime else validate_asr_wave
    return validator(wav_path, recognizer).as_dict()


def run_replay_manifest_check(manifest_path: Path) -> dict[str, Any]:
    manifest = load_replay_manifest(manifest_path)
    for case in manifest.cases:
        verify_replay_audio(manifest_path, case.audio)
    return {
        "schema_version": manifest.schema_version,
        "corpus": {"name": manifest.corpus.name, "version": manifest.corpus.version},
        "cases": len(manifest.cases),
        "private_cases": sum(case.audio.classification == "private" for case in manifest.cases),
        "verified": True,
    }
