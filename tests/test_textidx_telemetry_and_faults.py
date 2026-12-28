"""Tests for TextIdx 4-stage timing telemetry, playback_start feedback, and silent-drop/zero-audio fault injection."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

from open_voice_agent.config import VoiceConfig
from open_voice_agent.session import VoiceSession
from open_voice_agent.telemetry import SessionTelemetry
from open_voice_agent.vad import SileroVad


class _NoopAsr:
    async def send_audio(self, _pcm: bytes) -> None:
        pass

    async def finish(self) -> str:
        return ""

    async def reset(self) -> None:
        pass

    async def close(self) -> None:
        pass


class _ScriptedLlm:
    def __init__(self, deltas: list[str]) -> None:
        self._deltas = deltas

    async def stream_chat(self, _msgs: list[dict[str, Any]]) -> AsyncIterator[str]:
        for delta in self._deltas:
            yield delta

    async def close(self) -> None:
        pass


class _FaultInjectTts:
    """Simulates per-sentence TTS rejection (middle sentence drop or total zero-audio drop)."""

    def __init__(self, *, fail_indices: set[int]) -> None:
        self._fail_indices = set(fail_indices)
        self.last_failed_sentences: list[dict[str, Any]] = []
        self.seen: list[str] = []

    async def synthesize_stream(self, _tid: str, chunks: AsyncIterator[str]) -> AsyncIterator[bytes]:
        self.last_failed_sentences = []
        idx = 0
        async for clause in chunks:
            self.seen.append(clause)
            if idx in self._fail_indices:
                self.last_failed_sentences.append({"text_idx": idx, "error": f"mock backend rejected sentence {idx}"})
            else:
                yield b"\x01\x02" * 120
            idx += 1

    async def close(self) -> None:
        pass


def test_textidx_four_stage_telemetry_and_playback_start(tmp_path: Path) -> None:
    async def _run() -> None:
        events: list[dict[str, Any]] = []

        async def send_json(p: dict[str, Any]) -> None:
            events.append(p)

        async def send_bytes(_b: bytes) -> None:
            pass

        tel = SessionTelemetry(log_dir=tmp_path)
        cfg = VoiceConfig(vad_model_path="", log_dir=str(tmp_path))
        tts = _FaultInjectTts(fail_indices=set())
        llm = _ScriptedLlm(["第一句测试。", "第二句继续测试。", "第三句结束。"])
        sess = VoiceSession(
            cfg,
            send_json,
            send_bytes,
            vad=SileroVad(""),
            asr=_NoopAsr(),  # type: ignore[arg-type]
            llm=llm,  # type: ignore[arg-type]
            tts=tts,  # type: ignore[arg-type]
            telemetry=tel,
        )
        await sess.start()
        await sess.handle_text("测一下四段耗时")
        for _ in range(50):
            if any(e.get("type") == "assistant_done" for e in events):
                break
            await asyncio.sleep(0.01)

        # Client asynchronously reports playback_start (COSTS style)
        await sess.handle_playback_start(1, text_idx=0, client_offset_ms=145.5)
        snap = tel.get_snapshot()
        await sess.close()

        latency_ev = next(e for e in events if e.get("type") == "latency")
        assert latency_ev["text_idx"] == 0
        assert latency_ev["first_sentence_ms"] is not None
        assert latency_ev["tn_first_ms"] is not None
        assert latency_ev["first_audio_ms"] is not None

        assert len(snap["rounds"]) == 1
        r0 = snap["rounds"][0]
        assert r0["status"] == "ok"
        assert r0["sentence_count"] == 3
        assert r0["failed_sentence_count"] == 0
        assert r0["zero_audio"] is False
        assert r0["first_sentence_ms"] is not None
        assert r0["tn_first_ms"] is not None
        assert r0["first_audio_ms"] is not None
        assert r0["playback_start_ms"] == 145.5
        assert snap["stats"]["failed_sentence_count"] == 0
        assert snap["stats"]["zero_audio_round_count"] == 0

    asyncio.run(_run())


def test_fault_injection_middle_sentence_drop_reports_degraded(tmp_path: Path) -> None:
    """Fault injection 1: sentence 1 (middle) fails while sentences 0 and 2 succeed -> degraded, not silent ok."""

    async def _run() -> None:
        events: list[dict[str, Any]] = []

        async def send_json(p: dict[str, Any]) -> None:
            events.append(p)

        async def send_bytes(_b: bytes) -> None:
            pass

        tel = SessionTelemetry(log_dir=tmp_path)
        cfg = VoiceConfig(vad_model_path="", log_dir=str(tmp_path))
        tts = _FaultInjectTts(fail_indices={1})
        llm = _ScriptedLlm(["全程约三点五公里。", "从人才公园出发沿步道走。", "过桥后左转。"])
        sess = VoiceSession(
            cfg,
            send_json,
            send_bytes,
            vad=SileroVad(""),
            asr=_NoopAsr(),  # type: ignore[arg-type]
            llm=llm,  # type: ignore[arg-type]
            tts=tts,  # type: ignore[arg-type]
            telemetry=tel,
        )
        await sess.start()
        await sess.handle_text("规划路线")
        for _ in range(50):
            if any(e.get("type") == "assistant_done" for e in events):
                break
            await asyncio.sleep(0.01)
        snap = tel.get_snapshot()
        await sess.close()

        warnings = [e for e in events if e.get("type") == "warning"]
        assert any(w.get("code") == "sentence_failed" and w.get("failed_sentence_count") == 1 for w in warnings)
        r0 = snap["rounds"][0]
        assert r0["status"] == "degraded"
        assert r0["failed_sentence_count"] == 1
        assert r0["zero_audio"] is False
        assert snap["stats"]["failed_sentence_count"] == 1
        assert snap["stats"]["zero_audio_round_count"] == 0

    asyncio.run(_run())


def test_fault_injection_only_sentence_drop_reports_zero_audio_error(tmp_path: Path) -> None:
    """Fault injection 2: sole/resumed sentence fails -> zero_audio_round error, not silent ok."""

    async def _run() -> None:
        events: list[dict[str, Any]] = []

        async def send_json(p: dict[str, Any]) -> None:
            events.append(p)

        async def send_bytes(_b: bytes) -> None:
            pass

        tel = SessionTelemetry(log_dir=tmp_path)
        cfg = VoiceConfig(vad_model_path="", log_dir=str(tmp_path))
        tts = _FaultInjectTts(fail_indices={0})
        llm = _ScriptedLlm(["过桥后左转。"])
        sess = VoiceSession(
            cfg,
            send_json,
            send_bytes,
            vad=SileroVad(""),
            asr=_NoopAsr(),  # type: ignore[arg-type]
            llm=llm,  # type: ignore[arg-type]
            tts=tts,  # type: ignore[arg-type]
            telemetry=tel,
        )
        await sess.start()
        await sess.handle_text("从第三句续播")
        for _ in range(50):
            if any(e.get("type") == "assistant_done" for e in events):
                break
            await asyncio.sleep(0.01)
        snap = tel.get_snapshot()
        await sess.close()

        warnings = [e for e in events if e.get("type") == "warning"]
        assert any(w.get("code") == "zero_audio_round" for w in warnings)
        r0 = snap["rounds"][0]
        assert r0["status"] == "error"
        assert r0["zero_audio"] is True
        assert r0["failed_sentence_count"] == 1
        assert snap["stats"]["failed_sentence_count"] == 1
        assert snap["stats"]["zero_audio_round_count"] == 1

    asyncio.run(_run())
