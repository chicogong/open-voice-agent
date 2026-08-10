"""Command-line entry point."""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path
from typing import Any

from open_voice_agent import __version__
from open_voice_agent.runtime.events import RoundState
from open_voice_agent.runtime.session import SessionRuntime
from open_voice_agent.testing import CollectingAudioSink, FakeASR, FakeLLM, FakeTTS
from open_voice_agent.vad import (
    SileroVadOnnx,
    VadModelSpec,
    VadProcessor,
    compare_vad,
    ensure_silero_model,
    validate_wave,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ova", description="Open Voice Agent development tools")
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("info", help="show the local runtime status")
    subparsers.add_parser("demo", help="run the deterministic interruption demo")
    browser_parser = subparsers.add_parser("browser", help="run the local microphone and VAD diagnostics UI")
    browser_parser.add_argument("--host", default="127.0.0.1")
    browser_parser.add_argument("--port", type=int, default=8765)
    browser_parser.add_argument("--model", type=Path)
    browser_parser.add_argument("--asr", action="store_true", help="enable the pinned local streaming ASR model")
    browser_parser.add_argument("--asr-model-dir", type=Path)
    browser_parser.add_argument("--llm", action="store_true", help="enable streaming responses through local Ollama")
    browser_parser.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    browser_parser.add_argument("--llm-model", default="qwen3:4b-instruct")
    asr_parser = subparsers.add_parser("asr", help="download and validate a streaming ASR model")
    asr_commands = asr_parser.add_subparsers(dest="asr_command", required=True)
    asr_download = asr_commands.add_parser("download", help="download the pinned X-ASR model")
    asr_download.add_argument("--destination", type=Path)
    asr_validate = asr_commands.add_parser("validate", help="stream a PCM WAV through the local ASR model")
    asr_validate.add_argument("wav", type=Path)
    asr_validate.add_argument("--model-dir", type=Path)
    llm_parser = subparsers.add_parser("llm", help="validate a streaming Ollama model")
    llm_commands = llm_parser.add_subparsers(dest="llm_command", required=True)
    llm_validate = llm_commands.add_parser("validate", help="stream one prompt and report latency")
    llm_validate.add_argument("prompt")
    llm_validate.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    llm_validate.add_argument("--model", default="qwen3:4b-instruct")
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


def run_browser(
    host: str,
    port: int,
    model_path: Path | None,
    asr_model_dir: Path | None,
    enable_asr: bool,
    enable_llm: bool,
    ollama_url: str,
    llm_model: str,
) -> None:
    from open_voice_agent.transport import run_browser_server

    run_browser_server(
        host,
        port,
        model_path,
        asr_model_dir,
        enable_asr=enable_asr,
        enable_llm=enable_llm,
        ollama_url=ollama_url,
        llm_model=llm_model,
    )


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


def run_asr_validation(wav_path: Path, model_dir: Path | None) -> dict[str, Any]:
    from open_voice_agent.asr import SherpaOnnxRecognizer, ensure_x_asr_model, validate_asr_wave

    verified_dir = ensure_x_asr_model(model_dir)
    recognizer = SherpaOnnxRecognizer.from_model_dir(verified_dir)
    return validate_asr_wave(wav_path, recognizer.create_stream()).as_dict()


def main() -> None:
    args = build_parser().parse_args()
    if args.command == "info":
        print(f"Open Voice Agent {__version__} — v0.1 Correct Turns")
    elif args.command == "demo":
        print(json.dumps(asyncio.run(run_demo()), indent=2))
    elif args.command == "browser":
        run_browser(
            args.host,
            args.port,
            args.model,
            args.asr_model_dir,
            args.asr,
            args.llm,
            args.ollama_url,
            args.llm_model,
        )
    elif args.command == "asr" and args.asr_command == "download":
        from open_voice_agent.asr import ensure_x_asr_model

        print(ensure_x_asr_model(args.destination))
    elif args.command == "asr" and args.asr_command == "validate":
        print(json.dumps(run_asr_validation(args.wav, args.model_dir), ensure_ascii=False, indent=2))
    elif args.command == "llm" and args.llm_command == "validate":
        result = asyncio.run(run_llm_validation(args.prompt, args.ollama_url, args.model))
        print(json.dumps(result, ensure_ascii=False, indent=2))
    elif args.command == "vad" and args.vad_command == "download":
        print(ensure_silero_model(args.destination))
    elif args.command == "vad" and args.vad_command == "validate":
        print(json.dumps(run_vad_validation(args.wav, args.model), indent=2))
    elif args.command == "vad" and args.vad_command == "compare":
        print(json.dumps(run_vad_comparison(args.wav, args.model), indent=2))
