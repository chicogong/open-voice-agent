"""CLI argument parser definitions for `ova`."""

from __future__ import annotations

import argparse
from pathlib import Path

from open_voice_agent.diagnostics import (
    RECOMMENDED_LLM_MODEL,
    RECOMMENDED_OLLAMA_URL,
)
from open_voice_agent.vad import COMPARISON_PROFILES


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
    browser_parser.add_argument("--asr", action="store_true", help="enable streaming ASR")
    browser_parser.add_argument(
        "--asr-provider",
        choices=("x-asr", "streaming"),
        default="x-asr",
        help="ASR backend: local X-ASR or WebSocket streaming ASR",
    )
    browser_parser.add_argument("--asr-model-dir", type=Path)
    browser_parser.add_argument("--asr-url", help="WebSocket URL for --asr-provider streaming")
    browser_parser.add_argument(
        "--asr-protocol",
        choices=("openai-realtime", "json-pcm"),
        default="openai-realtime",
        help="Wire protocol for --asr-provider streaming",
    )
    browser_parser.add_argument("--asr-model", help="Model ID for --asr-provider streaming")
    browser_parser.add_argument("--asr-api-key", help="API key for --asr-provider streaming")
    browser_parser.add_argument("--asr-language", help="Language hint for --asr-provider streaming")
    browser_parser.add_argument("--llm", action="store_true", help="enable streaming LLM responses")
    browser_parser.add_argument(
        "--llm-provider",
        choices=("ollama", "openai"),
        default="ollama",
        help="LLM backend: local Ollama or any OpenAI-compatible SSE endpoint",
    )
    browser_parser.add_argument("--ollama-url", default="http" + "://127.0.0.1:11434")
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
    browser_parser.add_argument(
        "--kb-dir",
        type=Path,
        help="directory of Markdown/text files to index into local SQLite FTS5 knowledge base",
    )
    browser_parser.add_argument(
        "--kb-url",
        help="remote HTTP knowledge base search endpoint URL (e.g. kb-gateway)",
    )
    browser_parser.add_argument("--kb-api-key", help="optional API key for --kb-url")
    browser_parser.add_argument(
        "--memory-db",
        type=Path,
        help="SQLite database path for persistent long-term memory across turns",
    )
    browser_parser.add_argument(
        "--mcp-url",
        action="append",
        dest="mcp_urls",
        default=[],
        help="remote HTTP JSON-RPC 2.0 MCP server URL (repeatable)",
    )
    browser_parser.add_argument(
        "--tool-filler",
        help="spoken filler phrase emitted while a slow tool call is running",
    )
    browser_parser.add_argument(
        "--tool-filler-delay",
        type=float,
        default=0.25,
        help="seconds to wait before emitting --tool-filler",
    )
    browser_parser.add_argument(
        "--tool-timeout",
        type=float,
        default=10.0,
        help="maximum seconds allowed per tool call",
    )
    browser_parser.add_argument(
        "--vad-profile",
        choices=("responsive", "fast", "noisy"),
        default="responsive",
        help="VAD endpointing profile (responsive, fast, or noisy)",
    )
    browser_parser.add_argument(
        "--mode",
        choices=("conversation", "interpreter"),
        default="conversation",
        help="session mode: conversation or simultaneous interpreter",
    )
    browser_parser.add_argument(
        "--source-lang",
        default="zh-CN",
        help="source language for interpreter mode (e.g. zh-CN, en-US, auto)",
    )
    browser_parser.add_argument(
        "--target-lang",
        default="en-US",
        help="target language for interpreter mode (e.g. en-US, zh-CN, ja-JP)",
    )
    browser_parser.add_argument(
        "--drc",
        action="store_true",
        help="enable soft-knee AudioDRC dynamic range compression before VAD/ASR",
    )
    browser_parser.add_argument(
        "--latency-log",
        type=Path,
        help="append structured per-turn latency records and session summaries to this JSONL file",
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
    llm_validate.add_argument("--ollama-url", default="http" + "://127.0.0.1:11434")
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
    kb_parser = subparsers.add_parser("kb", help="index and query a local SQLite FTS5 knowledge base")
    kb_cmds = kb_parser.add_subparsers(dest="kb_command", required=True)
    kb_index = kb_cmds.add_parser("index", help="incrementally index a directory of .md/.txt docs")
    kb_index.add_argument("directory", type=Path)
    kb_index.add_argument("--db", type=Path, required=True)
    kb_search = kb_cmds.add_parser("search", help="search an indexed SQLite knowledge base")
    kb_search.add_argument("query")
    kb_search.add_argument("--db", type=Path, required=True)
    kb_search.add_argument("--top-k", type=int, default=3)

    mem_parser = subparsers.add_parser("memory", help="inspect and manage persistent SQLite memory facts")
    mem_cmds = mem_parser.add_subparsers(dest="memory_command", required=True)
    mem_list = mem_cmds.add_parser("list", help="list active memory facts")
    mem_list.add_argument("--db", type=Path, required=True)
    mem_add = mem_cmds.add_parser("add", help="store or update a memory fact")
    mem_add.add_argument("key")
    mem_add.add_argument("value")
    mem_add.add_argument("--db", type=Path, required=True)
    mem_add.add_argument("--category", default="fact")
    mem_add.add_argument("--ttl", type=float, help="optional expiration TTL in seconds")
    mem_forget = mem_cmds.add_parser("forget", help="delete a memory fact by key")
    mem_forget.add_argument("key")
    mem_forget.add_argument("--db", type=Path, required=True)

    interp_parser = subparsers.add_parser("interpret", help="run one-shot simultaneous translation via LLM")
    interp_parser.add_argument("text")
    interp_parser.add_argument("--source-lang", default="zh-CN")
    interp_parser.add_argument("--target-lang", default="en-US")
    interp_parser.add_argument("--llm-base-url", help="OpenAI-compatible base URL")
    interp_parser.add_argument("--llm-model", default="Qwen/Qwen3-4B-Instruct-2507")
    interp_parser.add_argument("--llm-api-key", help="optional API key")
    return parser
