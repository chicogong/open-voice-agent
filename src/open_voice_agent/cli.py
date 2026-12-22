"""Command-line entry point."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
import wave
from pathlib import Path
from typing import Any

from open_voice_agent import __version__
from open_voice_agent.diagnostics import (
    RECOMMENDED_HOST,
    RECOMMENDED_LLM_MODEL,
    RECOMMENDED_OLLAMA_URL,
    RECOMMENDED_PORT,
    RECOMMENDED_TTS_SPEAKER,
    RECOMMENDED_TTS_SPEED,
    doctor_json,
    format_doctor_report,
    run_local_doctor,
)
from open_voice_agent.evaluation import (
    ScenarioBenchmarkConfig,
    format_benchmark_json,
    format_benchmark_markdown,
    format_four_way_json,
    format_four_way_markdown,
    load_replay_manifest,
    run_four_way_benchmark,
    run_scenario_benchmark,
    verify_replay_audio,
)
from open_voice_agent.runtime.events import RoundState
from open_voice_agent.runtime.session import SessionRuntime
from open_voice_agent.testing import CollectingAudioSink, FakeASR, FakeLLM, FakeTTS
from open_voice_agent.transport.config import BrowserServerConfig
from open_voice_agent.vad import (
    COMPARISON_PROFILES,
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


def run_bounded_golden_worker(*, audio_path: Path, output_path: Path, timeout: float) -> str:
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
        _terminate_worker_tree(process)
        raise
    stdout_text = str(stdout)
    stderr_text = str(stderr)
    if process.returncode != 0:
        raise RuntimeError(stderr_text.strip() or stdout_text.strip() or "Golden Run worker failed")
    return stdout_text


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ova", description="Open Voice Agent development tools")
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("info", help="show the local runtime status")
    subparsers.add_parser("demo", help="run the deterministic interruption demo")
    doctor_parser = subparsers.add_parser("doctor", help="check the recommended local voice setup")
    doctor_parser.add_argument("--json", action="store_true", help="emit a machine-readable report")
    subparsers.add_parser("start", help="start the recommended local ASR + LLM + TTS conversation")
    quickstart_parser = subparsers.add_parser(
        "quickstart",
        help="run a machine-verifiable ASR + LLM + TTS Golden Run",
    )
    quickstart_parser.add_argument("--golden-run", action="store_true", required=True)
    quickstart_parser.add_argument("--json", action="store_true", help="emit only machine-readable evidence")
    quickstart_parser.add_argument("--audio", type=Path, help="override the bundled PCM WAV input")
    quickstart_parser.add_argument("--output-dir", type=Path, help="directory for generated evidence")
    quickstart_parser.add_argument("--timeout", type=float, default=60.0)
    browser_parser = subparsers.add_parser("browser", help="run the local microphone and VAD diagnostics UI")
    browser_parser.add_argument("--host", default="127.0.0.1")
    browser_parser.add_argument("--port", type=int, default=8765)
    browser_parser.add_argument(
        "--mock",
        "--demo",
        dest="mock",
        action="store_true",
        help="run an explicit zero-download demo without credentials or external APIs",
    )
    browser_parser.add_argument("--model", type=Path)
    browser_parser.add_argument("--asr", action="store_true", help="enable the pinned local streaming ASR model")
    browser_parser.add_argument("--asr-model-dir", type=Path)
    browser_parser.add_argument("--llm", action="store_true", help="enable streaming LLM responses")
    browser_parser.add_argument(
        "--llm-provider",
        choices=("ollama", "openai"),
        default="ollama",
        help="LLM backend: local Ollama or any OpenAI-compatible SSE endpoint",
    )
    browser_parser.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    browser_parser.add_argument("--llm-base-url", help="base URL for --llm-provider openai")
    browser_parser.add_argument("--llm-api-key", help="API key for --llm-provider openai (defaults to env)")
    browser_parser.add_argument("--llm-model", default="qwen3:4b-instruct")
    browser_parser.add_argument("--tts", action="store_true", help="enable TTS synthesis and browser playback")
    browser_parser.add_argument(
        "--tts-provider",
        choices=("kokoro", "streaming"),
        default="kokoro",
        help="TTS backend: local Kokoro or bidirectional WebSocket streaming TTS",
    )
    browser_parser.add_argument("--tts-model-dir", type=Path)
    browser_parser.add_argument("--tts-speaker", type=int, default=30)
    browser_parser.add_argument("--tts-speed", type=float, default=1.0)
    browser_parser.add_argument("--tts-url", help="WebSocket URL for --tts-provider streaming")
    browser_parser.add_argument(
        "--tts-protocol",
        choices=("json-pcm", "cosyvoice", "cartesia", "elevenlabs"),
        default="cosyvoice",
        help="Wire protocol for --tts-provider streaming",
    )
    browser_parser.add_argument("--tts-voice", help="Voice ID for --tts-provider streaming")
    browser_parser.add_argument("--tts-model", help="Model ID for --tts-provider streaming")
    browser_parser.add_argument("--tts-api-key", help="API key for --tts-provider streaming")
    browser_parser.add_argument("--tts-sample-rate", type=int, default=24_000)
    browser_parser.add_argument(
        "--no-smart-turn",
        dest="smart_turn",
        action="store_false",
        default=True,
        help="disable TurnDecisionEngine backchannel/barge-in gating during assistant playback",
    )
    asr_parser = subparsers.add_parser("asr", help="download and validate a streaming ASR model")
    asr_commands = asr_parser.add_subparsers(dest="asr_command", required=True)
    asr_download = asr_commands.add_parser("download", help="download the pinned X-ASR model")
    asr_download.add_argument("--destination", type=Path)
    asr_validate = asr_commands.add_parser("validate", help="stream a PCM WAV through the local ASR model")
    asr_validate.add_argument("wav", type=Path)
    asr_validate.add_argument(
        "--provider",
        choices=("x-asr", "ffvoice-buffered", "ffvoice-live"),
        default="x-asr",
    )
    asr_validate.add_argument("--model-dir", type=Path)
    asr_validate.add_argument("--model-path", type=Path, help="Whisper ggml model for an ffvoice provider")
    asr_validate.add_argument(
        "--realtime",
        action="store_true",
        help="pace frames like live audio and report first-partial and finalization latency",
    )
    llm_parser = subparsers.add_parser("llm", help="validate a streaming Ollama model")
    llm_commands = llm_parser.add_subparsers(dest="llm_command", required=True)
    llm_validate = llm_commands.add_parser("validate", help="stream one prompt and report latency")
    llm_validate.add_argument("prompt")
    llm_validate.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    llm_validate.add_argument("--model", default="qwen3:4b-instruct")
    tts_parser = subparsers.add_parser("tts", help="download and validate the local Kokoro TTS model")
    tts_commands = tts_parser.add_subparsers(dest="tts_command", required=True)
    tts_download = tts_commands.add_parser("download", help="download the pinned Kokoro int8 model")
    tts_download.add_argument("--destination", type=Path)
    tts_validate = tts_commands.add_parser("validate", help="synthesize text and report streaming latency")
    tts_validate.add_argument("text")
    tts_validate.add_argument(
        "--provider",
        choices=("kokoro", "streaming"),
        default="kokoro",
    )
    tts_validate.add_argument("--model-dir", type=Path)
    tts_validate.add_argument("--speaker", type=int, default=30)
    tts_validate.add_argument("--speed", type=float, default=1.0)
    tts_validate.add_argument("--url", help="WebSocket URL for --provider streaming")
    tts_validate.add_argument(
        "--protocol",
        choices=("json-pcm", "cosyvoice", "cartesia", "elevenlabs"),
        default="cosyvoice",
    )
    tts_validate.add_argument("--voice", help="Voice ID for --provider streaming")
    tts_validate.add_argument("--model", help="Model ID for --provider streaming")
    tts_validate.add_argument("--api-key", help="API key for --provider streaming")
    tts_validate.add_argument("--sample-rate", type=int, default=24_000)
    tts_validate.add_argument("--output", type=Path, default=Path("/tmp/open-voice-agent-tts.wav"))
    vad_parser = subparsers.add_parser("vad", help="download and validate the VAD model")
    vad_commands = vad_parser.add_subparsers(dest="vad_command", required=True)
    download_parser = vad_commands.add_parser("download", help="download the pinned Silero ONNX model")
    download_parser.add_argument("--destination", type=Path)
    validate_parser = vad_commands.add_parser("validate", help="replay a canonical PCM WAV through the model")
    validate_parser.add_argument("wav", type=Path)
    validate_parser.add_argument("--model", type=Path)
    compare_parser = vad_commands.add_parser("compare", help="compare VAD models and endpoint profiles")
    compare_parser.add_argument("wav", type=Path)
    compare_parser.add_argument(
        "--model",
        action="append",
        default=[],
        metavar="LABEL=PATH",
        help="model label and local ONNX path; repeat for multiple models",
    )
    benchmark_parser = vad_commands.add_parser(
        "benchmark", help="measure a labeled replay corpus with one VAD profile"
    )
    benchmark_parser.add_argument("manifest", type=Path)
    benchmark_parser.add_argument("--model", type=Path)
    benchmark_parser.add_argument(
        "--profile",
        choices=[profile.name for profile in COMPARISON_PROFILES],
        default="responsive",
    )
    benchmark_parser.add_argument(
        "--output-dir",
        type=Path,
        help="write vad-report.json, vad-report.xml, and vad-report.html",
    )
    replay_parser = subparsers.add_parser("replay", help="validate replay corpora and reports")
    replay_commands = replay_parser.add_subparsers(dest="replay_command", required=True)
    replay_check = replay_commands.add_parser(
        "check", help="validate manifest provenance and every audio checksum"
    )
    replay_check.add_argument("manifest", type=Path)
    bench_parser = subparsers.add_parser(
        "bench",
        help="run multi-turn barge-in, backchannel, and fault-injection benchmarks",
    )
    bench_parser.add_argument(
        "--suite",
        choices=("default", "barge-in-stress", "barge-in-800ms", "fault-injection"),
        default="default",
    )
    bench_parser.add_argument(
        "--four-way",
        action="store_true",
        help="run neutral 4-way architecture comparison (local, overseas, cn-cloud, native-s2s)",
    )
    bench_parser.add_argument("--runs", type=int, default=3)
    bench_parser.add_argument(
        "--tts-mode",
        choices=("sentence", "streaming"),
        default="sentence",
    )
    bench_parser.add_argument(
        "--turn-engine",
        choices=("rule", "smart-turn"),
        default="rule",
        help="turn decision engine: zero-dep local rule or EOT-backed smart-turn",
    )
    bench_parser.add_argument(
        "--provider",
        choices=("mock", "ollama"),
        default="mock",
    )
    bench_parser.add_argument("--ollama-url", default=RECOMMENDED_OLLAMA_URL)
    bench_parser.add_argument("--llm-model", default=RECOMMENDED_LLM_MODEL)
    bench_parser.add_argument("--tts-url", help="WebSocket URL for real --tts-mode streaming benchmarks")
    bench_parser.add_argument(
        "--tts-protocol",
        choices=("json-pcm", "cosyvoice", "cartesia", "elevenlabs"),
        default="cosyvoice",
    )
    bench_parser.add_argument("--tts-voice", help="Voice ID for streaming TTS benchmark")
    bench_parser.add_argument("--tts-model", help="Model ID for streaming TTS benchmark")
    bench_parser.add_argument("--tts-api-key", help="API key for streaming TTS benchmark")
    bench_parser.add_argument("--tts-sample-rate", type=int, default=24_000)
    bench_parser.add_argument("--llm-chunk-delay-ms", type=int, default=8)
    bench_parser.add_argument("--tts-frame-delay-ms", type=int, default=12)
    bench_parser.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    bench_parser.add_argument("--output", type=Path, help="optional file path to write the report")
    return parser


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


def main() -> None:
    args = build_parser().parse_args()
    if args.command == "info":
        print(f"Open Voice Agent {__version__} — v0.1 Correct Turns")
    elif args.command == "demo":
        print(json.dumps(asyncio.run(run_demo()), indent=2))
    elif args.command == "doctor":
        report = run_local_doctor()
        print(doctor_json(report) if args.json else format_doctor_report(report))
        if not report.ready:
            raise SystemExit(1)
    elif args.command == "start":
        report = run_local_doctor()
        print(format_doctor_report(report))
        if not report.ready:
            raise SystemExit(1)
        print(f"Open http://{RECOMMENDED_HOST}:{RECOMMENDED_PORT} and select Start listening.")
        run_browser(
            BrowserServerConfig(
                host=RECOMMENDED_HOST,
                port=RECOMMENDED_PORT,
                enable_asr=True,
                enable_llm=True,
                ollama_url=RECOMMENDED_OLLAMA_URL,
                llm_model=RECOMMENDED_LLM_MODEL,
                enable_tts=True,
                tts_speaker=RECOMMENDED_TTS_SPEAKER,
                tts_speed=RECOMMENDED_TTS_SPEED,
                smart_turn=True,
            )
        )
    elif args.command == "quickstart":
        from open_voice_agent.golden_run import bundled_sample_path

        if args.timeout <= 0:
            raise SystemExit("--timeout must be positive")
        audio_path = args.audio or bundled_sample_path()
        if not audio_path.is_file():
            raise SystemExit(f"Golden Run audio does not exist: {audio_path}")
        output_dir = args.output_dir or Path(tempfile.mkdtemp(prefix="open-voice-agent-golden-run-"))
        try:
            payload = run_bounded_golden_worker(
                audio_path=audio_path,
                output_path=output_dir / "assistant.wav",
                timeout=args.timeout,
            )
        except subprocess.TimeoutExpired as error:
            raise SystemExit(f"Golden Run exceeded {args.timeout:g} seconds") from error
        except RuntimeError as error:
            raise SystemExit(str(error)) from error
        if args.json:
            print(payload, end="" if payload.endswith("\n") else "\n")
        else:
            print(f"Open Voice Agent Golden Run: PASS\n{payload}", end="" if payload.endswith("\n") else "\n")
    elif args.command == "browser":
        if args.mock and any(
            (
                args.model is not None,
                args.asr,
                args.asr_model_dir is not None,
                args.llm,
                args.tts,
                args.tts_model_dir is not None,
                args.tts_url is not None,
            )
        ):
            raise SystemExit("--mock cannot be combined with model or provider options")
        run_browser(
            BrowserServerConfig(
                host=args.host,
                port=args.port,
                model_path=args.model,
                asr_model_dir=args.asr_model_dir,
                enable_asr=args.asr,
                enable_llm=args.llm,
                llm_provider=args.llm_provider,
                ollama_url=args.ollama_url,
                llm_base_url=args.llm_base_url,
                llm_api_key=args.llm_api_key,
                llm_model=args.llm_model,
                enable_tts=args.tts,
                tts_provider=args.tts_provider,
                tts_model_dir=args.tts_model_dir,
                tts_speaker=args.tts_speaker,
                tts_speed=args.tts_speed,
                tts_url=args.tts_url,
                tts_protocol=args.tts_protocol,
                tts_voice=args.tts_voice,
                tts_model=args.tts_model,
                tts_api_key=args.tts_api_key,
                tts_sample_rate=args.tts_sample_rate,
                smart_turn=args.smart_turn,
                demo_mode=args.mock,
            )
        )
    elif args.command == "asr" and args.asr_command == "download":
        from open_voice_agent.asr.model_store import ensure_x_asr_model

        print(ensure_x_asr_model(args.destination))
    elif args.command == "asr" and args.asr_command == "validate":
        try:
            asr_report = run_asr_validation(
                args.wav,
                args.model_dir,
                provider_name=args.provider,
                model_path=args.model_path,
                realtime=args.realtime,
            )
        except ValueError as error:
            raise SystemExit(str(error)) from error
        print(json.dumps(asr_report, ensure_ascii=False, indent=2))
    elif args.command == "llm" and args.llm_command == "validate":
        result = asyncio.run(run_llm_validation(args.prompt, args.ollama_url, args.model))
        print(json.dumps(result, ensure_ascii=False, indent=2))
    elif args.command == "tts" and args.tts_command == "download":
        from open_voice_agent.tts import ensure_kokoro_model

        print(ensure_kokoro_model(args.destination))
    elif args.command == "tts" and args.tts_command == "validate":
        if args.provider == "streaming":
            if not args.url:
                raise SystemExit("--url is required for --provider streaming")
            result = asyncio.run(
                run_streaming_tts_validation(
                    args.text,
                    url=args.url,
                    protocol=args.protocol,
                    sample_rate=args.sample_rate,
                    voice=args.voice,
                    model=args.model,
                    api_key=args.api_key,
                    output=args.output,
                )
            )
        else:
            result = asyncio.run(
                run_tts_validation(args.text, args.model_dir, args.speaker, args.speed, args.output)
            )
        print(json.dumps(result, ensure_ascii=False, indent=2))
    elif args.command == "vad" and args.vad_command == "download":
        print(ensure_silero_model(args.destination))
    elif args.command == "vad" and args.vad_command == "validate":
        print(json.dumps(run_vad_validation(args.wav, args.model), indent=2))
    elif args.command == "vad" and args.vad_command == "compare":
        print(json.dumps(run_vad_comparison(args.wav, args.model), indent=2))
    elif args.command == "vad" and args.vad_command == "benchmark":
        result = run_vad_benchmark(
            args.manifest,
            args.model,
            args.profile,
            args.output_dir,
        )
        print(json.dumps(result, ensure_ascii=False, indent=2))
    elif args.command == "replay" and args.replay_command == "check":
        print(json.dumps(run_replay_manifest_check(args.manifest), ensure_ascii=False, indent=2))
    elif args.command == "bench":
        if args.four_way:
            matrix = asyncio.run(
                run_four_way_benchmark(
                    suite=args.suite if args.suite != "default" else "barge-in-800ms",
                    runs=args.runs,
                    turn_engine=args.turn_engine,
                )
            )
            rendered = format_four_way_json(matrix) if args.json else format_four_way_markdown(matrix)
            if args.output is not None:
                args.output.parent.mkdir(parents=True, exist_ok=True)
                args.output.write_text(rendered, encoding="utf-8")
            print(rendered, end="")
            if not matrix.passed:
                raise SystemExit(1)
            return
        config = ScenarioBenchmarkConfig(
            suite=args.suite,
            runs=args.runs,
            tts_mode=args.tts_mode,
            turn_engine=args.turn_engine,
            llm_chunk_delay_ms=args.llm_chunk_delay_ms,
            tts_frame_delay_ms=args.tts_frame_delay_ms,
            provider=args.provider,
            ollama_url=args.ollama_url,
            llm_model=args.llm_model,
            tts_url=args.tts_url,
            tts_protocol=args.tts_protocol,
            tts_voice=args.tts_voice,
            tts_model=args.tts_model,
            tts_api_key=args.tts_api_key,
            tts_sample_rate=args.tts_sample_rate,
        )
        summary = asyncio.run(run_scenario_benchmark(config))
        rendered = format_benchmark_json(summary) if args.json else format_benchmark_markdown(summary)
        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(rendered, encoding="utf-8")
        print(rendered, end="")
        if not summary.passed:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
