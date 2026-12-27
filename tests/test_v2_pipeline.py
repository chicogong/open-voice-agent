"""Unit and integration tests for Open Voice Agent v2 clean streaming pipeline."""

from __future__ import annotations

import asyncio
import struct
from collections.abc import AsyncIterator

import numpy as np
from aiohttp.test_utils import TestClient, TestServer

from open_voice_agent.config import VoiceConfig
from open_voice_agent.llm import SentenceChunker, clean_for_speech
from open_voice_agent.server import create_app
from open_voice_agent.session import VoiceSession
from open_voice_agent.vad import FRAME_SAMPLES, SileroVad


def _tone_pcm(frames: int, amp: int = 12000) -> bytes:
    t = np.arange(frames * FRAME_SAMPLES, dtype=np.float32)
    wave = (amp * np.sin(2 * np.pi * 440.0 * t / 16000.0)).astype(np.int16)
    return wave.tobytes()


def _silence_pcm(frames: int) -> bytes:
    return bytes(frames * FRAME_SAMPLES * 2)


def test_sentence_chunker_eager_first_clause_and_markdown_clean() -> None:
    chunker = SentenceChunker(first_min_chars=4, next_soft_chars=20)
    out = []
    for delta in ["**你好**，", "我是", "实时语音助手。", "请问有什么", "可以帮到你的地方，", "直接说就行！"]:
        out.extend(chunker.feed(delta))
    tail = chunker.flush()
    if tail:
        out.append(tail)
    assert out[0] == "你好，"
    assert out[1] == "我是实时语音助手。"
    assert "**" not in "".join(out)
    assert clean_for_speech("## *测试* `code`") == "测试 code"


def test_vad_preroll_and_turn_boundaries() -> None:
    vad = SileroVad("", threshold=0.5, silence_ms=160, min_speech_ms=96, pre_roll_ms=128)
    evs1 = vad.process(_silence_pcm(3))
    assert all(e.kind == "silence" for e in evs1)

    evs2 = vad.process(_tone_pcm(4))
    assert evs2[0].kind == "speech_start"
    assert len(evs2[0].pcm) == 4 * FRAME_SAMPLES * 2
    assert all(e.kind == "speech_chunk" for e in evs2[1:])

    evs3 = vad.process(_silence_pcm(6))
    assert any(e.kind == "speech_end" for e in evs3)
    assert not vad.in_speech


class _FakeAsr:
    def __init__(self, final_text: str) -> None:
        self.final_text = final_text
        self.received_bytes = 0
        self.resets = 0

    async def send_audio(self, pcm: bytes) -> None:
        self.received_bytes += len(pcm)

    async def finish(self) -> str:
        return self.final_text

    async def reset(self) -> None:
        self.resets += 1

    async def close(self) -> None:
        pass


class _FakeLlm:
    def __init__(self, deltas: list[str], delay_s: float = 0.0) -> None:
        self.deltas = deltas
        self.delay_s = delay_s
        self.calls: list[list[dict[str, str]]] = []

    async def stream_chat(self, messages: list[dict[str, str]]) -> AsyncIterator[str]:
        self.calls.append(messages)
        for d in self.deltas:
            if self.delay_s:
                await asyncio.sleep(self.delay_s)
            yield d

    async def close(self) -> None:
        pass


class _FakeTts:
    def __init__(self, delay_s: float = 0.0) -> None:
        self.delay_s = delay_s
        self.seen_clauses: list[str] = []

    async def synthesize_stream(
        self,
        task_id: str,
        text_chunks: AsyncIterator[str],
    ) -> AsyncIterator[bytes]:
        async for chunk in text_chunks:
            self.seen_clauses.append(chunk)
            if self.delay_s:
                await asyncio.sleep(self.delay_s)
            yield b"\x01\x02" * 240

    async def close(self) -> None:
        pass


def test_voice_session_full_streaming_turn_and_turn_id_framing() -> None:
    async def _run() -> None:
        events: list[dict] = []
        audio_frames: list[bytes] = []

        async def send_json(payload: dict) -> None:
            events.append(payload)

        async def send_bytes(payload: bytes) -> None:
            audio_frames.append(payload)

        cfg = VoiceConfig(vad_model_path="", silence_ms=128, min_speech_ms=96, pre_roll_ms=64)
        asr = _FakeAsr("你好，介绍一下自己")
        llm = _FakeLlm(["你好呀，", "我是极简流式语音助手。"])
        tts = _FakeTts()

        session = VoiceSession(
            cfg,
            send_json,
            send_bytes,
            vad=SileroVad("", threshold=0.5, silence_ms=128, min_speech_ms=96, pre_roll_ms=64),
            asr=asr,  # type: ignore[arg-type]
            llm=llm,  # type: ignore[arg-type]
            tts=tts,  # type: ignore[arg-type]
        )
        await session.start()
        await session.handle_audio(_tone_pcm(4) + _silence_pcm(5))
        await asyncio.sleep(0.08)

        assert asr.received_bytes > 0
        assert asr.resets == 1
        assert tts.seen_clauses == ["你好呀，", "我是极简流式语音助手。"]
        assert len(audio_frames) == 2

        tid = struct.unpack("<I", audio_frames[0][:4])[0]
        assert tid == 1

        types = [e["type"] for e in events]
        assert "ready" in types
        assert "transcript" in types
        assert "latency" in types
        assert "assistant_done" in types
        await session.close()

    asyncio.run(_run())


def test_voice_session_instant_barge_in_cancels_active_turn() -> None:
    async def _run() -> None:
        events: list[dict] = []
        audio_frames: list[bytes] = []

        async def send_json(payload: dict) -> None:
            events.append(payload)

        async def send_bytes(payload: bytes) -> None:
            audio_frames.append(payload)

        cfg = VoiceConfig(vad_model_path="", barge_in_frames=2)
        session = VoiceSession(
            cfg,
            send_json,
            send_bytes,
            vad=SileroVad("", threshold=0.5, silence_ms=160, min_speech_ms=96),
            asr=_FakeAsr("打断测试"),  # type: ignore[arg-type]
            llm=_FakeLlm(["第一句，", "第二句很长很长。"], delay_s=0.15),  # type: ignore[arg-type]
            tts=_FakeTts(delay_s=0.15),  # type: ignore[arg-type]
        )
        await session.start()
        await session.handle_text("讲一个很长的故事")
        await asyncio.sleep(0.05)
        assert session.state == "thinking"

        await session.handle_audio(_tone_pcm(3))
        assert any(e["type"] == "interrupt" for e in events)
        await session.close()

    asyncio.run(_run())


def test_server_app_routes_and_health_handler() -> None:
    import json

    from aiohttp.test_utils import make_mocked_request

    async def _run() -> None:
        app = create_app(VoiceConfig(vad_model_path=""))
        paths = {r.resource.canonical for r in app.router.routes() if r.resource}
        assert {"/", "/health", "/ws"}.issubset(paths)

        req = make_mocked_request("GET", "/health", app=app)
        match = await app.router.resolve(req)
        resp = await match.handler(req)
        assert resp.status == 200
        body = json.loads(resp.text)
        assert body["status"] == "ok"
        assert body["version"] == "2.0.0"

    asyncio.run(_run())

def test_sentence_chunker_first_clause_cuts_on_enumeration_comma() -> None:
    chunker = SentenceChunker()
    out = []
    for delta in ["我是一个能帮你解答问题", "、提供信息和完成任务的语音助手。"]:
        out.extend(chunker.feed(delta))
    tail = chunker.flush()
    if tail:
        out.append(tail)
    assert out[0] == "我是一个能帮你解答问题、"
    assert "提供信息" in "".join(out[1:])


def test_sentence_chunker_first_clause_emits_before_long_unpunctuated_text() -> None:
    chunker = SentenceChunker(first_max_chars=16)
    text = "我是一个能够帮助你解答问题并且提供信息的语音助手"
    out = chunker.feed(text)
    assert out, "first clause should be emitted once it reaches first_max_chars"
    assert len(out[0]) == 16
    rest = chunker.flush()
    assert out[0] + rest == text


def test_pcm16_aligner_holds_odd_trailing_byte() -> None:
    from open_voice_agent.tts import Pcm16Aligner

    aligner = Pcm16Aligner()
    first = aligner.push(b"\x01\x02\x03")
    assert first == b"\x01\x02"
    assert len(first) % 2 == 0
    second = aligner.push(b"\x04\x05")
    assert second == b"\x03\x04"
    third = aligner.push(b"\x06")
    assert third == b"\x05\x06"
    assert aligner.flush() == b""
    leftover = Pcm16Aligner()
    assert leftover.push(b"\x07") == b""
    assert leftover.push(b"\x08\x09") == b"\x07\x08"


def test_barge_in_multi_frame_streak_actually_cancels_active_turn() -> None:
    """Regression: speech_start on frame 1 must not mask frame 2..N barge-in detection."""

    async def _run() -> None:
        events: list[dict] = []

        async def send_json(payload: dict) -> None:
            events.append(payload)

        async def send_bytes(_payload: bytes) -> None:
            pass

        cfg = VoiceConfig(vad_model_path="", barge_in_frames=3)
        session = VoiceSession(
            cfg,
            send_json,
            send_bytes,
            vad=SileroVad("", threshold=0.5, silence_ms=160, min_speech_ms=96),
            asr=_FakeAsr("新问题"),  # type: ignore[arg-type]
            llm=_FakeLlm(["第一句很长，", "第二句也很长。"], delay_s=0.2),  # type: ignore[arg-type]
            tts=_FakeTts(delay_s=0.2),  # type: ignore[arg-type]
        )
        await session.start()
        await session.handle_text("开始讲故事")
        await asyncio.sleep(0.03)
        events.clear()  # Ignore pre-turn interrupt from handle_text

        # 2 frames is below barge_in_frames=3 -> must NOT interrupt yet
        await session.handle_audio(_tone_pcm(2))
        assert not any(e["type"] == "interrupt" for e in events)
        assert session.state == "thinking"

        # 3rd speech frame reaches threshold -> MUST interrupt and switch to listening
        await session.handle_audio(_tone_pcm(1))
        assert any(e["type"] == "interrupt" for e in events)
        assert session.state == "listening"
        await session.close()

    asyncio.run(_run())


def test_short_noise_burst_aborts_and_resets_asr_and_state() -> None:
    """Regression: < min_speech_ms noise must emit speech_abort, reset ASR, and return to idle."""

    async def _run() -> None:
        events: list[dict] = []

        async def send_json(payload: dict) -> None:
            events.append(payload)

        async def send_bytes(_payload: bytes) -> None:
            pass

        asr = _FakeAsr("不应该提交")
        cfg = VoiceConfig(vad_model_path="", silence_ms=96, min_speech_ms=160)
        session = VoiceSession(
            cfg,
            send_json,
            send_bytes,
            vad=SileroVad("", threshold=0.5, silence_ms=96, min_speech_ms=160),
            asr=asr,  # type: ignore[arg-type]
            llm=_FakeLlm(["不会触发"]),  # type: ignore[arg-type]
            tts=_FakeTts(),  # type: ignore[arg-type]
        )
        await session.start()
        # 2 frames (64ms < 160ms) followed by 4 silent frames (128ms >= 96ms)
        await session.handle_audio(_tone_pcm(2) + _silence_pcm(4))
        assert asr.resets == 1
        assert session.state == "idle"
        assert not any(e["type"] == "transcript" for e in events)
        await session.close()

    asyncio.run(_run())
