"""Regression tests for P0 Chinese local-onnx latency/lexicon and P1 telemetry/model/round fixes."""

from __future__ import annotations

import asyncio
import importlib
import json
import re
import shutil
import subprocess
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

from open_voice_agent.backends import sanitize_kokoro_lexicon
from open_voice_agent.config import VoiceConfig
from open_voice_agent.llm import SentenceChunker
from open_voice_agent.server import create_app
from open_voice_agent.session import VoiceSession
from open_voice_agent.telemetry import SessionTelemetry
from open_voice_agent.vad import SileroVad


def test_kokoro_lexicon_sanitizer_removes_unknown_token(tmp_path: Path) -> None:
    tokens = tmp_path / "tokens.txt"
    tokens.write_text("ㄏ 88\nㄠ 108\n3 169\n", encoding="utf-8")

    dirty = tmp_path / "lexicon-zh.txt"
    dirty.write_text("好 ㄏ ㄠ 3\n呣 ❓\n", encoding="utf-8")
    cleaned = sanitize_kokoro_lexicon(dirty, tokens)
    assert cleaned != dirty
    content = cleaned.read_text(encoding="utf-8")
    assert "好 ㄏ ㄠ 3" in content
    assert "❓" not in content

    clean = tmp_path / "lexicon-clean.txt"
    clean.write_text("好 ㄏ ㄠ 3\n", encoding="utf-8")
    assert sanitize_kokoro_lexicon(clean, tokens) == clean


def test_local_onnx_cjk_first_clause_cap_and_english_preserved() -> None:
    zh_samples = [
        "今天上海天气晴朗微风适合外出散步，晚间降温记得添衣。",
        "这个延迟瓶颈核心在于非流式声学模型首句过长，把首句切短即可显著改善。",
        "最近忙完这一阵正好可以好好歇两天，周末打算去哪儿逛逛呀？",
    ]
    for sample in zh_samples:
        chunker = SentenceChunker(first_min_chars=2, first_max_chars=14, first_max_cjk_chars=6, next_soft_chars=24)
        first = ""
        for ch in sample:
            emitted = chunker.feed(ch)
            if emitted:
                first = emitted[0]
                break
        assert 2 <= len(first) <= 7

    en = "That makes total sense, let us break down the latency bottleneck step by step."
    en_chunker = SentenceChunker(first_min_chars=2, first_max_chars=14, first_max_cjk_chars=6, next_soft_chars=24)
    en_first = ""
    for ch in en:
        emitted = en_chunker.feed(ch)
        if emitted:
            en_first = emitted[0]
            break
    assert len(en_first) >= 10


def test_persona_switch_round_continuity_and_interrupted_metrics(tmp_path: Path) -> None:
    class _FakeAsr:
        async def send_audio(self, _pcm: bytes) -> None:
            return None

        async def finish(self) -> str:
            return ""

        async def reset(self) -> None:
            return None

        async def close(self) -> None:
            return None

    class _FakeLlm:
        async def stream_chat(self, _msgs: list[dict[str, Any]]) -> AsyncIterator[str]:
            yield "好的，第一句。第二句内容更长一些。"

        async def close(self) -> None:
            return None

    class _SlowTts:
        sample_rate = 24_000

        def __init__(self, delay_second: float = 0.0) -> None:
            self.delay_second = delay_second

        async def synthesize_stream(self, _tid: str, chunks: AsyncIterator[str]) -> AsyncIterator[bytes]:
            idx = 0
            async for _ in chunks:
                idx += 1
                if idx == 1:
                    yield b"\x01\x00" * 240
                else:
                    if self.delay_second > 0:
                        await asyncio.sleep(self.delay_second)
                    yield b"\x01\x00" * 240

        async def close(self) -> None:
            return None

    async def _run() -> None:
        events: list[dict[str, Any]] = []

        async def send_json(p: dict[str, Any]) -> None:
            events.append(p)

        async def send_bytes(_b: bytes) -> None:
            return None

        cfg = VoiceConfig(mode="local-onnx", ollama_model="qwen3:4b-instruct", vad_model_path="", enable_tools=False)
        tel = SessionTelemetry(log_dir=tmp_path)
        tts = _SlowTts(delay_second=0.0)
        sess = VoiceSession(
            cfg, send_json, send_bytes,
            vad=SileroVad(""), asr=_FakeAsr(), llm=_FakeLlm(), tts=tts, telemetry=tel, resolved_mode="local-onnx",
        )
        await sess.start()
        ready_ev = next(e for e in events if e.get("type") == "ready")
        assert ready_ev["model"] == "qwen3:4b-instruct"

        # Round 1
        await sess.handle_text("你好")
        if sess._active_task:
            await sess._active_task
        # Switch persona while idle -> must NOT bump round_id
        sess._playback_until = 0.0
        await sess.update_config(persona="tech")
        # Round 2 must be R002 (continuous, not R003!)
        await sess.handle_text("讲讲架构")
        if sess._active_task:
            await sess._active_task

        rounds = tel.get_snapshot()["rounds"]
        assert [r["round_id"] for r in rounds] == [1, 2]

        # Round 3: clear Round 2 playback timer before starting next turn, then interrupt mid-flight
        sess._playback_until = 0.0
        tts.delay_second = 0.5
        await sess.handle_text("长回复")
        for _ in range(40):
            if any(e.get("type") == "latency" and e.get("round_id") == 3 for e in events):
                break
            await asyncio.sleep(0.01)
        await sess.interrupt(reason="voice_barge_in")
        await sess.close()

        r3 = next(r for r in tel.get_snapshot()["rounds"] if r["round_id"] == 3)
        assert r3["interrupted"] is True
        assert r3["sentence_count"] >= 1
        assert r3.get("first_sentence_ms") is not None
        assert r3.get("first_audio_ms") is not None

    asyncio.run(_run())


def test_favicon_and_active_model_and_frontend_playback_start() -> None:
    cfg = VoiceConfig(mode="local-onnx", llm_model="remote-model", ollama_model="qwen3:4b-instruct")
    assert cfg.active_model("local-onnx") == "qwen3:4b-instruct"
    assert cfg.active_model("remote") == "remote-model"

    app = create_app(cfg)
    paths = {r.resource.canonical for r in app.router.routes() if r.resource is not None}
    assert "/favicon.ico" in paths

    app_js = (Path(__file__).resolve().parents[1] / "src" / "open_voice_agent" / "web" / "app.js").read_text(encoding="utf-8")
    assert 'type: "playback_start"' in app_js
    assert "msg.clear" in app_js

    pkg = importlib.import_module("open_voice_agent")
    assert pkg.__version__ == "2.0.0"


def test_frontend_pcm_stream_player_reports_playback_start_per_turn() -> None:
    app_js = (Path(__file__).resolve().parents[1] / "src" / "open_voice_agent" / "web" / "app.js").read_text(encoding="utf-8")
    m = re.search(r"const WORKLET_CODE = `([\s\S]*?)`;", app_js)
    assert m is not None, "WORKLET_CODE not found in app.js"
    worklet_code = m.group(1)

    node = shutil.which("node")
    if not node:
        assert "this.started && this.avail > 0 && this.currentTurnId > 0 && this.currentTurnId !== this.reportedTurnId" in worklet_code
        return

    harness = """
const vm = require("vm");
const workletCode = process.env.WORKLET_CODE;
const processors = {};
const events = [];
class AudioWorkletProcessor {
  constructor() {
    this.port = {
      onmessage: null,
      postMessage: (msg) => events.push(msg),
    };
  }
}
const ctx = {
  sampleRate: 48000,
  AudioWorkletProcessor,
  registerProcessor: (name, cls) => { processors[name] = cls; },
  Float32Array,
  Int16Array,
  Math,
  Number,
};
vm.runInNewContext(workletCode, ctx);
const Player = processors["pcm-stream-player"];
const player = new Player();

function makeTone(samples) {
  const arr = new Int16Array(samples);
  for (let i = 0; i < samples; i++) arr[i] = Math.round(Math.sin(i * 0.1) * 12000);
  return arr.buffer;
}

// Turn 1: push >= 60ms (1440 samples @ 24kHz) -> emits playback_start for turn 1 once
player.onMessage({ pcm: makeTone(1600), turnId: 1 });
// Additional chunk in Turn 1 -> must NOT emit duplicate playback_start
player.onMessage({ pcm: makeTone(800), turnId: 1 });
// Simulate rapid Turn 2 arriving < 0.9s later while player.started is still true
player.onMessage({ pcm: makeTone(800), turnId: 2 });
// Additional chunk in Turn 2 -> must NOT emit duplicate playback_start
player.onMessage({ pcm: makeTone(800), turnId: 2 });
// Flush and start Turn 3 (requires >= 60ms prebuffer again)
player.onMessage({ cmd: "flush" });
player.onMessage({ pcm: makeTone(400), turnId: 3 });
player.onMessage({ pcm: makeTone(1200), turnId: 3 });

const starts = events.filter((e) => e && e.event === "playback_start").map((e) => e.turnId);
process.stdout.write(JSON.stringify({ starts, started: player.started }));
"""
    proc = subprocess.run(  # noqa: S603
        [node, "-e", harness],
        env={"WORKLET_CODE": worklet_code},
        capture_output=True,
        text=True,
        check=True,
    )
    out = json.loads(proc.stdout)
    assert out["starts"] == [1, 2, 3]
    assert out["started"] is True

