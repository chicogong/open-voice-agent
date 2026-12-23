"""Command-line entry point."""

from __future__ import annotations

import asyncio
import json
import os
import signal
import subprocess
import sys
import tempfile
from pathlib import Path

from open_voice_agent import __version__
from open_voice_agent.cli_handlers import (
    _terminate_worker_tree,
    parse_vad_model_spec,
    run_asr_validation,
    run_browser,
    run_demo,
    run_llm_validation,
    run_replay_manifest_check,
    run_streaming_tts_validation,
    run_tts_validation,
    run_vad_benchmark,
    run_vad_comparison,
    run_vad_validation,
)
from open_voice_agent.cli_handlers import (
    run_bounded_golden_worker as _run_bounded_golden_worker,
)
from open_voice_agent.cli_parser import build_parser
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
    run_four_way_benchmark,
    run_scenario_benchmark,
)
from open_voice_agent.transport.config import BrowserServerConfig
from open_voice_agent.vad import VadModelSpec, ensure_silero_model


def run_bounded_golden_worker(*, audio_path: Path, output_path: Path, timeout: float) -> str:
    return _run_bounded_golden_worker(
        audio_path=audio_path,
        output_path=output_path,
        timeout=timeout,
        terminate_fn=_terminate_worker_tree,
    )


__all__ = [
    "VadModelSpec",
    "_terminate_worker_tree",
    "build_parser",
    "main",
    "os",
    "parse_vad_model_spec",
    "run_asr_validation",
    "run_bounded_golden_worker",
    "run_browser",
    "run_demo",
    "run_llm_validation",
    "run_replay_manifest_check",
    "run_streaming_tts_validation",
    "run_tts_validation",
    "run_vad_benchmark",
    "run_vad_comparison",
    "run_vad_validation",
    "signal",
]


def main() -> None:
    args = build_parser().parse_args()
    if args.command == "info":
        print(f"Open Voice Agent {__version__} — 小O，看得见、听得着的语音助理")
    elif args.command == "desktop":
        directory = Path(__file__).resolve().parents[2] / "companions" / "macos-overlay"
        if sys.platform != "darwin" or not (directory / "Guide/Info.plist").is_file():
            raise SystemExit("Desktop Guide requires macOS 14+ and an editable Open Voice Agent source checkout.")
        if args.long and not args.smoke:
            raise SystemExit("--long requires --smoke")
        subprocess.run(["make", "guide"], cwd=directory, check=True)
        binary = directory / ".build/XiaoO.app/Contents/MacOS/XiaoO"
        os.environ["OVA_GUIDE_PYTHON"] = sys.executable
        flags = ["--smoke"] if args.smoke else []
        if args.long:
            flags.append("--long")
        os.execv(binary, [str(binary), *flags])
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
        url_prefix = "http" + "://"
        print(f"Open {url_prefix}{RECOMMENDED_HOST}:{RECOMMENDED_PORT} and select Start listening.")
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
                args.asr_url is not None,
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
                asr_provider=args.asr_provider,
                asr_url=args.asr_url,
                asr_protocol=args.asr_protocol,
                asr_model=args.asr_model,
                asr_api_key=args.asr_api_key,
                asr_language=args.asr_language,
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
                kb_dir=args.kb_dir,
                kb_url=args.kb_url,
                kb_api_key=args.kb_api_key,
                memory_db=args.memory_db,
                mcp_urls=tuple(args.mcp_urls),
                tool_filler_text=args.tool_filler,
                tool_filler_delay_s=args.tool_filler_delay,
                tool_timeout_s=args.tool_timeout,
                vad_profile=args.vad_profile,
                mode=args.mode,
                source_lang=args.source_lang,
                target_lang=args.target_lang,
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
    elif args.command == "kb":
        from open_voice_agent.knowledge import SqliteKnowledgeBase

        kb = SqliteKnowledgeBase(args.db)
        try:
            if args.kb_command == "index":
                added = kb.add_directory(args.directory)
                print(json.dumps({"indexed_chunks": added, "db": str(args.db)}, ensure_ascii=False))
            elif args.kb_command == "search":
                hits = kb.search_sync(args.query, top_k=args.top_k)
                print(
                    json.dumps(
                        [{"title": h.title, "source": h.source, "content": h.content} for h in hits],
                        ensure_ascii=False,
                    )
                )
        finally:
            kb.close()
    elif args.command == "memory":
        from open_voice_agent.memory import SqliteMemoryStore

        mem = SqliteMemoryStore(args.db)
        try:
            if args.memory_command == "add":
                mem.remember_sync(args.key, args.value, category=args.category, ttl_s=args.ttl)
                print(json.dumps({"saved": True, "key": args.key, "value": args.value}, ensure_ascii=False))
            elif args.memory_command == "list":
                facts = mem.list_sync()
                print(
                    json.dumps(
                        [
                            {"key": f.key, "value": f.value, "category": f.category, "source": f.source}
                            for f in facts
                        ],
                        ensure_ascii=False,
                    )
                )
            elif args.memory_command == "forget":
                removed = mem.forget_sync(args.key)
                print(json.dumps({"forgotten": removed, "key": args.key}, ensure_ascii=False))
        finally:
            mem.close()
    elif args.command == "interpret":
        from open_voice_agent.interpreter import SimultaneousTranslator
        from open_voice_agent.llm.openai_compat import OpenAICompatibleLlm

        llm = OpenAICompatibleLlm.from_env(
            model=args.llm_model,
            base_url=args.llm_base_url,
            api_key=args.llm_api_key,
        )

        async def _run_interp() -> None:
            tr = SimultaneousTranslator(llm, source_lang=args.source_lang, target_lang=args.target_lang)
            upd = await tr.translate_text(args.text, is_partial=False)
            await llm.aclose()
            print(
                json.dumps(
                    {
                        "source_lang": upd.source_lang,
                        "target_lang": upd.target_lang,
                        "source_text": upd.source_text,
                        "translated_text": upd.translated_text,
                        "latency_ms": upd.latency_ms,
                    },
                    ensure_ascii=False,
                )
            )

        asyncio.run(_run_interp())


if __name__ == "__main__":
    main()
