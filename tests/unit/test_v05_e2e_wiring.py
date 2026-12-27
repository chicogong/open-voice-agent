"""Unit tests for v0.5 E2E wiring: TurnLatencyLogger, AudioDRC, PendingTextBuffer, and live VAD tuning."""

from __future__ import annotations

import asyncio
import json
import struct
from itertools import count
from pathlib import Path
from typing import Any

from open_voice_agent.asr.model import StreamingAsrFactoryAdapter, TranscriptUpdate
from open_voice_agent.cli_parser import build_parser
from open_voice_agent.protocol import HelloMessage
from open_voice_agent.runtime.config import TurnPolicy
from open_voice_agent.runtime.events import TurnLatencyEvent
from open_voice_agent.runtime.latency import TurnLatencyLogger
from open_voice_agent.runtime.turn_bridge import LocalRuleTurnEngine, TurnAction, TurnDirective
from open_voice_agent.testing import FakeLLM, FakeTTS
from open_voice_agent.transport.browser_vad import BrowserVadSession
from open_voice_agent.transport.browser_ws import BrowserWsContext, BrowserWsSession
from open_voice_agent.transport.config import BrowserServerConfig
from open_voice_agent.vad import AudioDRC, AudioDrcConfig
from open_voice_agent.vad.frame import PcmFrame


class _ConstantVadModel:
    def __init__(self, probs: list[float]) -> None:
        self._probs = probs
        self._idx = 0

    def reset(self) -> None:
        self._idx = 0

    def probability(self, frame: PcmFrame) -> float:
        val = self._probs[min(self._idx, len(self._probs) - 1)]
        self._idx += 1
        return val


class _ScriptedAsrStream:
    def __init__(self, outputs: list[str]) -> None:
        self._outputs = outputs

    def accept(self, frame: PcmFrame) -> TranscriptUpdate | None:
        return None

    def finish(self) -> TranscriptUpdate | None:
        text = self._outputs.pop(0) if self._outputs else ""
        return TranscriptUpdate(text=text, is_final=True)

    def reset(self) -> None:
        return None


class _ScriptedAsrProvider:
    def __init__(self, outputs: list[str]) -> None:
        self._outputs = outputs

    def create_stream(self) -> _ScriptedAsrStream:
        return _ScriptedAsrStream(self._outputs)


class _WaitThenCommitEngine(LocalRuleTurnEngine):
    name = "scripted-wait-commit"

    def __init__(self) -> None:
        super().__init__()
        self.calls = 0

    def decide(self, now_ms: int) -> TurnDirective:
        self.calls += 1
        if self.calls == 1:
            return TurnDirective(
                action=TurnAction.WAIT,
                reason="mid_thought_pause",
                decided_at_ms=now_ms,
                engine=self.name,
            )
        return TurnDirective(
            action=TurnAction.COMMIT,
            reason="semantic_complete",
            decided_at_ms=now_ms,
            engine=self.name,
        )


class _FakeWebSocket:
    def __init__(self) -> None:
        self.closed = False
        self.sent: list[dict[str, Any]] = []
        self.close_code: int | None = None

    async def send_json(self, payload: dict[str, Any]) -> None:
        self.sent.append(payload)

    async def close(self, *, code: int = 1000, message: bytes = b"") -> None:
        self.closed = True
        self.close_code = code


def _pcm_frame_bytes(amplitude: int = 800, samples: int = 512) -> bytes:
    return struct.pack(f"<{samples}h", *([amplitude] * samples))


def test_turn_latency_logger_writes_jsonl_and_summary(tmp_path: Path) -> None:
    log_path = tmp_path / "logs" / "latency.jsonl"
    logger = TurnLatencyLogger(log_path)
    assert logger.log_path == log_path
    assert logger.record_count == 0
    assert logger.write_summary(session_id="s1") is None

    ev1 = TurnLatencyEvent(
        session_id="s1",
        turn_id=1,
        round_id="browser-turn-1",
        milestones_ms={"speech_start": 0.0, "speech_end": 400.0, "asr_final": 480.0},
        durations_ms={"asr_finalize_ms": 80.0, "llm_ttft_ms": 120.0, "playback_start_ms": 340.0},
        interrupted=False,
    )
    ev2 = TurnLatencyEvent(
        session_id="s1",
        turn_id=2,
        round_id="browser-turn-2",
        milestones_ms={"speech_start": 0.0, "speech_end": 500.0, "turn_interrupted": 610.0},
        durations_ms={"asr_finalize_ms": 100.0, "llm_ttft_ms": 180.0, "playback_start_ms": 420.0},
        interrupted=True,
    )
    rec1 = logger.record(ev1, extra={"stage": "e2e"})
    assert rec1["extra"] == {"stage": "e2e"}
    logger.record(ev2)
    assert logger.record_count == 2

    summary = logger.write_summary(session_id="s1")
    assert summary is not None
    assert summary["total_turns"] == 2
    assert summary["interrupted_turns"] == 1
    assert summary["metrics"]["asr_finalize_ms"]["p50_ms"] == 80.0
    assert summary["metrics"]["asr_finalize_ms"]["p95_ms"] == 100.0
    assert summary["metrics"]["playback_start_ms"]["max_ms"] == 420.0

    lines = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 3
    assert lines[0]["event_type"] == "turn_latency"
    assert lines[2]["event_type"] == "session_summary"


def test_browser_vad_session_with_audio_drc_boosts_quiet_signal() -> None:
    observed_rms: list[float] = []

    class _RecordingModel:
        def reset(self) -> None:
            return None

        def probability(self, frame: PcmFrame) -> float:
            observed_rms.append(frame.rms_dbfs)
            return 0.05

    quiet_pcm = _pcm_frame_bytes(amplitude=300)
    plain = BrowserVadSession(_RecordingModel)
    plain.start(HelloMessage(protocol_version=1, sample_rate=16_000, channels=1, sample_width=2))
    plain.push(quiet_pcm)
    plain_rms = observed_rms[-1]

    drc_session = BrowserVadSession(
        _RecordingModel,
        drc_factory=lambda: AudioDRC(AudioDrcConfig(makeup_gain_db=9.0)),
    )
    drc_session.start(HelloMessage(protocol_version=1, sample_rate=16_000, channels=1, sample_width=2))
    drc_session.push(quiet_pcm)
    drc_rms = observed_rms[-1]

    assert drc_rms > plain_rms + 5.0


def test_cli_parser_accepts_drc_and_latency_log(tmp_path: Path) -> None:
    parser = build_parser()
    log_path = tmp_path / "e2e.jsonl"
    args = parser.parse_args(["browser", "--drc", "--latency-log", str(log_path)])
    assert args.drc is True
    assert args.latency_log == log_path
    cfg = BrowserServerConfig(enable_drc=args.drc, latency_log_path=args.latency_log)
    assert cfg.enable_drc is True
    assert cfg.latency_log_path == log_path


def test_browser_ws_session_latency_log_drc_and_pending_text_merge(tmp_path: Path) -> None:
    log_path = tmp_path / "ws-latency.jsonl"
    prompts_seen: list[str] = []

    class _CapturingLlm(FakeLLM):
        async def stream(self, prompt: str, **kwargs: Any):  # type: ignore[override]
            prompts_seen.append(prompt)
            async for chunk in super().stream(prompt):
                yield chunk

    async def _run() -> None:
        probs = ([0.95] * 6 + [0.02] * 22) * 2
        socket = _FakeWebSocket()
        latency_logger = TurnLatencyLogger(log_path)
        asr_outputs = ["我想问一下", "今天天气怎么样"]
        ctx = BrowserWsContext(
            model_factory=lambda: _ConstantVadModel(probs),
            asr_provider=StreamingAsrFactoryAdapter(lambda: _ScriptedAsrStream(asr_outputs)),
            llm_provider=_CapturingLlm(["今天晴朗，", "气温二十二度。"]),
            tts_provider=FakeTTS(duration_ms=80),
            turn_engine_factory=_WaitThenCommitEngine,
            provider_lifecycle=None,
            knowledge=None,
            memory=None,
            active_tools=[],
            turn_policy=TurnPolicy(),
            session_ids=count(1),
            vad_profile="responsive",
            mode="conversation",
            source_lang="zh-CN",
            target_lang="en-US",
            latency_logger=latency_logger,
            enable_drc=True,
        )
        session = BrowserWsSession(socket, ctx)

        await session._handle_text_message(
            json.dumps(
                {"type": "hello", "protocol_version": 1, "sample_rate": 16_000, "channels": 1, "sample_width": 2}
            )
        )
        assert any(m["type"] == "ready" for m in socket.sent)

        # Hot-update VAD config
        await session._handle_text_message(
            json.dumps(
                {
                    "type": "update_vad_config",
                    "end_silence_ms": 480,
                    "min_barge_in_frames": 3,
                    "interruptible": True,
                    "dynamic_silence": {
                        "points": [[1000, 1.0], [3000, 1.25]],
                        "min_silence_ms": 320,
                        "max_silence_ms": 1200,
                    },
                }
            )
        )
        vad_ack = next(m for m in socket.sent if m["type"] == "vad_config_updated")
        assert vad_ack["vad_updated"] is True
        assert vad_ack["min_barge_in_frames"] == 3
        assert vad_ack["dynamic_silence_enabled"] is True

        # Burst 1 -> WAIT (buffered in PendingTextBuffer), Burst 2 -> COMMIT (merged CJK!)
        speech_chunk = _pcm_frame_bytes(amplitude=4000)
        silence_chunk = _pcm_frame_bytes(amplitude=10)
        for _ in range(6):
            await session._handle_binary_message(speech_chunk)
        for _ in range(22):
            await session._handle_binary_message(silence_chunk)
        assert prompts_seen == []
        for _ in range(6):
            await session._handle_binary_message(speech_chunk)
        for _ in range(22):
            await session._handle_binary_message(silence_chunk)

        # Wait briefly for async turn to finish and emit latency + assistant final
        deadline = asyncio.get_running_loop().time() + 3.0
        while asyncio.get_running_loop().time() < deadline:
            if any(m["type"] == "assistant" and m.get("is_final") for m in socket.sent) and any(
                m["type"] == "latency" for m in socket.sent
            ):
                break
            await asyncio.sleep(0.02)

        assert any(m["type"] == "assistant" and m.get("is_final") for m in socket.sent)
        assert any(m["type"] == "latency" for m in socket.sent)

        # Simulate session teardown summary write
        assert session._agent_session is not None
        sid = session._agent_session.session_id
        await session._agent_session.close()
        latency_logger.write_summary(session_id=sid)

    asyncio.run(_run())
    assert prompts_seen == ["我想问一下今天天气怎么样"]
    records = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
    assert any(r["event_type"] == "turn_latency" for r in records)
    assert any(r["event_type"] == "session_summary" for r in records)


def test_pending_text_timeout_flush_emits_final_transcript() -> None:
    prompts_seen: list[str] = []

    class _CapturingLlm(FakeLLM):
        async def stream(self, prompt: str, **kwargs: Any):  # type: ignore[override]
            prompts_seen.append(prompt)
            async for chunk in super().stream(prompt):
                yield chunk

    async def _run() -> list[dict[str, Any]]:
        socket = _FakeWebSocket()
        ctx = BrowserWsContext(
            model_factory=lambda: _ConstantVadModel([0.0]),
            asr_provider=None,
            llm_provider=_CapturingLlm(["收到。"]),
            tts_provider=FakeTTS(duration_ms=40),
            turn_engine_factory=_WaitThenCommitEngine,
            provider_lifecycle=None,
            knowledge=None,
            memory=None,
            active_tools=[],
            turn_policy=TurnPolicy(),
            session_ids=count(1),
            vad_profile="responsive",
            mode="conversation",
            source_lang="zh-CN",
            target_lang="en-US",
        )
        session = BrowserWsSession(socket, ctx)
        session._pending_text.push("你好请介绍一下", now_ms=100, action=TurnAction.WAIT)
        session._schedule_pending_flush(utterance_id=7, at_ms=1200, delay_ms=10, observed_ns=1_000_000)

        deadline = asyncio.get_running_loop().time() + 2.0
        while asyncio.get_running_loop().time() < deadline:
            if any(m["type"] == "assistant" and m.get("is_final") for m in socket.sent):
                break
            await asyncio.sleep(0.01)

        assert session._agent_session is not None
        await session._agent_session.close()
        return socket.sent

    sent = asyncio.run(_run())
    assert prompts_seen == ["你好请介绍一下"]
    final_transcripts = [m for m in sent if m["type"] == "transcript" and m.get("is_final") is True]
    assert len(final_transcripts) == 1
    assert final_transcripts[0]["utterance_id"] == 7
    assert final_transcripts[0]["at_ms"] == 1200
    assert final_transcripts[0]["text"] == "你好请介绍一下"


def test_browser_assets_include_live_vad_tuning_controls() -> None:
    root = Path(__file__).resolve().parents[2] / "src" / "open_voice_agent" / "browser"
    html = (root / "index.html").read_text(encoding="utf-8")
    app_js = (root / "app.js").read_text(encoding="utf-8")
    handlers_js = (root / "server-handlers.js").read_text(encoding="utf-8")
    assert 'id="applyVadConfigButton"' in html
    assert 'id="vadEndSilenceInput"' in html
    assert 'type: "update_vad_config"' in app_js
    assert "const latencyHistory = new Map();" in app_js
    assert "vad_config_updated(" in handlers_js
    assert "latencyHistory.set(turnKey, e2eTotal);" in handlers_js
    assert "TRTC-AI" not in app_js
