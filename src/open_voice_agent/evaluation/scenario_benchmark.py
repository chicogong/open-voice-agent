"""Multi-turn voice runtime benchmark harness with P50/P95 and barge-in metrics."""

from __future__ import annotations

import asyncio
import json
import math
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass
from time import monotonic_ns
from typing import Any, Literal

from open_voice_agent.runtime.agent_session import AgentSession
from open_voice_agent.runtime.audio import AudioFrame
from open_voice_agent.runtime.config import AgentProviders, AgentSessionConfig, TurnPolicy
from open_voice_agent.runtime.events import RoundState, SessionEvent, TurnStateEvent
from open_voice_agent.runtime.providers import (
    CancellationMode,
    ConversationTurn,
    LLMProvider,
    ProviderCapabilities,
    ProviderStage,
    StreamingInputTTSProvider,
    TTSProvider,
)
from open_voice_agent.runtime.replay import (
    DynamicBargeIn,
    FaultProfile,
    ScenarioReport,
    ScenarioTurn,
    SessionScenarioRunner,
)
from open_voice_agent.runtime.smart_turn import SmartTurnEngine
from open_voice_agent.runtime.turn_bridge import LocalRuleTurnEngine, TurnAction, TurnDecisionEngine

TtsMode = Literal["sentence", "streaming"]
SuiteName = Literal["default", "barge-in-stress", "barge-in-800ms", "fault-injection"]
TurnEngineMode = Literal["rule", "smart-turn"]


@dataclass(frozen=True, slots=True)
class ScenarioBenchmarkConfig:
    """Configuration for running reproducible multi-turn voice runtime benchmarks."""

    suite: SuiteName = "default"
    runs: int = 3
    tts_mode: TtsMode = "sentence"
    turn_engine: TurnEngineMode = "rule"
    llm_chunk_delay_ms: int = 8
    tts_frame_delay_ms: int = 12
    provider: Literal["mock", "ollama"] = "mock"
    ollama_url: str = "http://127.0.0.1:11434"
    llm_model: str = "qwen3:4b-instruct"
    tts_url: str | None = None
    tts_protocol: Literal["json-pcm", "cosyvoice", "cartesia", "elevenlabs"] = "cosyvoice"
    tts_voice: str | None = None
    tts_model: str | None = None
    tts_api_key: str | None = None
    tts_sample_rate: int = 24_000

    def __post_init__(self) -> None:
        if self.runs <= 0:
            raise ValueError("runs must be positive")
        if self.llm_chunk_delay_ms < 0:
            raise ValueError("llm_chunk_delay_ms must be non-negative")
        if self.tts_frame_delay_ms < 0:
            raise ValueError("tts_frame_delay_ms must be non-negative")
        if self.tts_sample_rate <= 0:
            raise ValueError("tts_sample_rate must be positive")


@dataclass(frozen=True, slots=True)
class PercentileStats:
    count: int
    p50_ms: float | None
    p95_ms: float | None
    max_ms: float | None

    def as_dict(self) -> dict[str, Any]:
        return {
            "count": self.count,
            "p50_ms": self.p50_ms,
            "p95_ms": self.p95_ms,
            "max_ms": self.max_ms,
        }


@dataclass(frozen=True, slots=True)
class ScenarioBenchmarkSummary:
    """Aggregated benchmark metrics across repeated scenario runs."""

    suite: str
    provider: str
    tts_mode: str
    runs: int
    total_turns: int
    passed_runs: int
    cancel_latency: PercentileStats
    first_audio_latency: PercentileStats
    backchannel_checks: int
    backchannel_false_interrupts: int
    echo_checks: int
    echo_false_interrupts: int
    interrupted_turns: int
    reconciled_history_turns: int
    stale_events_total: int
    failures: tuple[str, ...]
    turn_engine: str = "rule"

    @property
    def passed(self) -> bool:
        return self.passed_runs == self.runs and self.stale_events_total == 0 and not self.failures

    @property
    def backchannel_false_interrupt_rate(self) -> float:
        if self.backchannel_checks == 0:
            return 0.0
        return round(self.backchannel_false_interrupts / self.backchannel_checks, 4)

    @property
    def echo_false_interrupt_rate(self) -> float:
        if self.echo_checks == 0:
            return 0.0
        return round(self.echo_false_interrupts / self.echo_checks, 4)

    @property
    def history_reconciliation_rate(self) -> float:
        if self.interrupted_turns == 0:
            return 1.0
        return round(self.reconciled_history_turns / self.interrupted_turns, 4)

    def as_dict(self) -> dict[str, Any]:
        return {
            "suite": self.suite,
            "provider": self.provider,
            "tts_mode": self.tts_mode,
            "turn_engine": self.turn_engine,
            "runs": self.runs,
            "total_turns": self.total_turns,
            "passed_runs": self.passed_runs,
            "passed": self.passed,
            "cancel_latency": self.cancel_latency.as_dict(),
            "first_audio_latency": self.first_audio_latency.as_dict(),
            "backchannel_checks": self.backchannel_checks,
            "backchannel_false_interrupts": self.backchannel_false_interrupts,
            "backchannel_false_interrupt_rate": self.backchannel_false_interrupt_rate,
            "echo_checks": self.echo_checks,
            "echo_false_interrupts": self.echo_false_interrupts,
            "echo_false_interrupt_rate": self.echo_false_interrupt_rate,
            "interrupted_turns": self.interrupted_turns,
            "reconciled_history_turns": self.reconciled_history_turns,
            "history_reconciliation_rate": self.history_reconciliation_rate,
            "stale_events_total": self.stale_events_total,
            "failures": list(self.failures),
        }


def _percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    rank = max(0, min(len(ordered) - 1, math.ceil((pct / 100.0) * len(ordered)) - 1))
    return round(ordered[rank], 3)


def _summarize_percentiles(values: list[float]) -> PercentileStats:
    if not values:
        return PercentileStats(count=0, p50_ms=None, p95_ms=None, max_ms=None)
    return PercentileStats(
        count=len(values),
        p50_ms=_percentile(values, 50.0),
        p95_ms=_percentile(values, 95.0),
        max_ms=round(max(values), 3),
    )


class _BenchmarkMockLlm:
    capabilities = ProviderCapabilities(
        stage=ProviderStage.LLM,
        streaming_input=False,
        streaming_output=True,
        cancellation=CancellationMode.COOPERATIVE,
    )

    def __init__(self, *, chunk_delay_ms: int, chunks_per_turn: int = 3) -> None:
        self._chunk_delay_s = chunk_delay_ms / 1000.0
        self._chunks_per_turn = max(3, chunks_per_turn)
        self._call = 0

    async def stream(self, transcript: str) -> AsyncIterator[str]:
        async for chunk in self.stream_conversation((), transcript):
            yield chunk

    async def stream_conversation(
        self,
        history: tuple[ConversationTurn, ...],
        transcript: str,
    ) -> AsyncIterator[str]:
        del history, transcript
        self._call += 1
        chunks = [
            f"第{self._call}轮第{idx}句播报！"
            for idx in range(1, self._chunks_per_turn + 1)
        ]
        for chunk in chunks:
            if self._chunk_delay_s > 0:
                await asyncio.sleep(self._chunk_delay_s)
            yield chunk


class _BenchmarkSentenceTts:
    capabilities = ProviderCapabilities(
        stage=ProviderStage.TTS,
        streaming_input=False,
        streaming_output=True,
        cancellation=CancellationMode.COOPERATIVE,
        sample_rates=(24_000,),
    )

    def __init__(self, *, frame_delay_ms: int) -> None:
        self._frame_delay_s = frame_delay_ms / 1000.0
        self._counter = 0

    async def synthesize(self, text: str, *, round_id: str) -> AsyncIterator[AudioFrame]:
        self._counter += 1
        if self._frame_delay_s > 0:
            await asyncio.sleep(self._frame_delay_s)
        yield AudioFrame(
            round_id=round_id,
            frame_id=f"sent-f{self._counter}",
            payload=b"\x01\x02" * 160,
            duration_ms=160,
            text=text,
        )


class _BenchmarkStreamingTtsStream:
    def __init__(self, round_id: str, *, frame_delay_s: float) -> None:
        self._round_id = round_id
        self._frame_delay_s = frame_delay_s
        self._queue: asyncio.Queue[str | None] = asyncio.Queue()
        self._cancelled = False
        self._counter = 0

    async def send_text(self, text: str) -> None:
        await self._queue.put(text)

    async def flush(self) -> None:
        await self._queue.put(None)

    async def frames(self) -> AsyncIterator[AudioFrame]:
        while not self._cancelled:
            item = await self._queue.get()
            if item is None or self._cancelled:
                break
            self._counter += 1
            if self._frame_delay_s > 0:
                await asyncio.sleep(self._frame_delay_s)
            if self._cancelled:
                break
            yield AudioFrame(
                round_id=self._round_id,
                frame_id=f"ws-f{self._counter}",
                payload=b"\x01\x02" * 160,
                duration_ms=160,
                text=item,
            )

    async def cancel(self) -> None:
        self._cancelled = True
        await self._queue.put(None)

    async def aclose(self) -> None:
        self._cancelled = True


class _BenchmarkStreamingInputTts:
    capabilities = ProviderCapabilities(
        stage=ProviderStage.TTS,
        streaming_input=True,
        streaming_output=True,
        cancellation=CancellationMode.NATIVE,
        sample_rates=(24_000,),
    )

    def __init__(self, *, frame_delay_ms: int) -> None:
        self._frame_delay_s = frame_delay_ms / 1000.0

    async def open_stream(self, *, round_id: str) -> _BenchmarkStreamingTtsStream:
        return _BenchmarkStreamingTtsStream(round_id, frame_delay_s=self._frame_delay_s)


def build_scenario_suite(suite: SuiteName) -> tuple[ScenarioTurn, ...]:
    """Return canonical multi-turn scenarios for a named benchmark suite."""
    if suite == "default":
        return (
            ScenarioTurn(
                user_transcript="请简单介绍实时语音打断的原理。",
                barge_in=DynamicBargeIn(
                    after_played_frames=1,
                    speech_ms=80,
                    transcript="嗯嗯",
                    expected_action=TurnAction.BACKCHANNEL,
                ),
            ),
            ScenarioTurn(
                user_transcript="再讲一下回声消除怎么配合状态机。",
                barge_in=DynamicBargeIn(
                    after_played_frames=1,
                    speech_ms=120,
                    transcript="回声消除",
                    echo_likely=True,
                    expected_action=TurnAction.IGNORE,
                ),
            ),
            ScenarioTurn(
                user_transcript="详细展开三步方案。",
                barge_in=DynamicBargeIn(
                    after_played_frames=1,
                    speech_ms=260,
                    transcript="停一下换个话题",
                    expected_action=TurnAction.INTERRUPT,
                ),
            ),
            ScenarioTurn(user_transcript="刚才你说到哪了，直接给我结论。"),
        )
    if suite == "barge-in-stress":
        return (
            ScenarioTurn(
                user_transcript="第一轮长回答。",
                barge_in=DynamicBargeIn(
                    after_played_frames=1,
                    speech_ms=250,
                    transcript="打断一",
                    expected_action=TurnAction.INTERRUPT,
                ),
            ),
            ScenarioTurn(
                user_transcript="第二轮配合附和。",
                barge_in=DynamicBargeIn(
                    after_played_frames=1,
                    speech_ms=70,
                    transcript="好的",
                    expected_action=TurnAction.BACKCHANNEL,
                ),
            ),
            ScenarioTurn(
                user_transcript="第三轮快速打断。",
                barge_in=DynamicBargeIn(
                    after_played_frames=1,
                    speech_ms=240,
                    transcript="等等换题",
                    expected_action=TurnAction.INTERRUPT,
                ),
            ),
            ScenarioTurn(
                user_transcript="第四轮扬声器回声。",
                barge_in=DynamicBargeIn(
                    after_played_frames=1,
                    speech_ms=300,
                    transcript="漏进来的回声",
                    echo_likely=True,
                    expected_action=TurnAction.IGNORE,
                ),
            ),
            ScenarioTurn(
                user_transcript="第五轮再次打断。",
                barge_in=DynamicBargeIn(
                    after_played_frames=1,
                    speech_ms=260,
                    transcript="直接说重点",
                    expected_action=TurnAction.INTERRUPT,
                ),
            ),
            ScenarioTurn(user_transcript="第六轮正常收尾。"),
        )
    if suite == "fault-injection":
        return (
            ScenarioTurn(
                user_transcript="弱网延迟 ACK 下附和。",
                barge_in=DynamicBargeIn(
                    after_played_frames=1,
                    speech_ms=80,
                    transcript="嗯嗯",
                    expected_action=TurnAction.BACKCHANNEL,
                ),
                faults=FaultProfile(ack_delay_ms=15),
            ),
            ScenarioTurn(
                user_transcript="弱网延迟 ACK 下真打断。",
                barge_in=DynamicBargeIn(
                    after_played_frames=1,
                    speech_ms=260,
                    transcript="先停一下",
                    expected_action=TurnAction.INTERRUPT,
                ),
                faults=FaultProfile(ack_delay_ms=15),
            ),
            ScenarioTurn(
                user_transcript="客户端丢失后续 ACK 后继续对话。",
                faults=FaultProfile(skip_ack_after_frames=1),
            ),
        )
    if suite == "barge-in-800ms":
        return (
            ScenarioTurn(
                user_transcript="开环第一轮：完整播报不打断。",
            ),
            ScenarioTurn(
                user_transcript="事件触发 +800ms 动态打断测试：请展开讲解架构设计。",
                barge_in=DynamicBargeIn(
                    after_played_frames=1,
                    after_played_ms=800,
                    speech_ms=260,
                    transcript="停一下直接说重点",
                    expected_action=TurnAction.INTERRUPT,
                ),
            ),
            ScenarioTurn(
                user_transcript="被打断后的恢复轮：刚才停在哪里？",
            ),
        )
    raise ValueError(f"unknown benchmark suite: {suite}")


def _build_providers(
    config: ScenarioBenchmarkConfig,
    *,
    llm_factory: Callable[[], LLMProvider] | None,
    tts_factory: Callable[[], TTSProvider | StreamingInputTTSProvider] | None,
) -> AgentProviders:
    llm: LLMProvider
    if llm_factory is not None:
        llm = llm_factory()
    elif config.provider == "ollama":
        from open_voice_agent.llm import OllamaStreamingLlm

        llm = OllamaStreamingLlm(base_url=config.ollama_url, model=config.llm_model)
    else:
        chunks_per_turn = 7 if config.suite == "barge-in-800ms" else 3
        llm = _BenchmarkMockLlm(
            chunk_delay_ms=config.llm_chunk_delay_ms,
            chunks_per_turn=chunks_per_turn,
        )

    tts: TTSProvider | StreamingInputTTSProvider
    if tts_factory is not None:
        tts = tts_factory()
    elif config.tts_mode == "streaming" and config.tts_url is not None:
        from open_voice_agent.tts import StreamingInputTTSConfig, WebSocketStreamingTTSProvider

        tts = WebSocketStreamingTTSProvider(
            StreamingInputTTSConfig(
                url=config.tts_url,
                protocol=config.tts_protocol,
                sample_rate=config.tts_sample_rate,
                api_key=config.tts_api_key,
                voice=config.tts_voice,
                model=config.tts_model,
            )
        )
    elif config.tts_mode == "streaming":
        tts = _BenchmarkStreamingInputTts(frame_delay_ms=config.tts_frame_delay_ms)
    else:
        tts = _BenchmarkSentenceTts(frame_delay_ms=config.tts_frame_delay_ms)

    return AgentProviders(llm=llm, tts=tts)


def _build_turn_engine(
    config: ScenarioBenchmarkConfig,
    turn_engine_factory: Callable[[], TurnDecisionEngine] | None,
) -> TurnDecisionEngine:
    if turn_engine_factory is not None:
        return turn_engine_factory()
    if config.turn_engine == "smart-turn":
        return SmartTurnEngine()
    return LocalRuleTurnEngine()


async def _run_single_benchmark(
    config: ScenarioBenchmarkConfig,
    run_index: int,
    suite_turns: tuple[ScenarioTurn, ...],
    *,
    llm_factory: Callable[[], LLMProvider] | None,
    tts_factory: Callable[[], TTSProvider | StreamingInputTTSProvider] | None,
    turn_engine_factory: Callable[[], TurnDecisionEngine] | None,
) -> tuple[ScenarioReport, list[float]]:
    audio_sink: list[AudioFrame] = []
    turn_start_ns: dict[str, int] = {}
    turn_first_audio_seen: set[str] = set()
    first_audio_latencies: list[float] = []

    async def on_event(event: SessionEvent) -> None:
        if (
            isinstance(event, TurnStateEvent)
            and event.state is RoundState.THINKING
            and event.round_id not in turn_start_ns
        ):
            turn_start_ns[event.round_id] = monotonic_ns()

    async def on_audio(frame: AudioFrame) -> None:
        if frame.round_id in turn_start_ns and frame.round_id not in turn_first_audio_seen:
            turn_first_audio_seen.add(frame.round_id)
            elapsed_ms = (monotonic_ns() - turn_start_ns[frame.round_id]) / 1_000_000.0
            first_audio_latencies.append(round(elapsed_ms, 3))
        audio_sink.append(frame)

    providers = _build_providers(config, llm_factory=llm_factory, tts_factory=tts_factory)
    session = AgentSession.from_config(
        AgentSessionConfig(
            session_id=f"bench-{config.suite}-r{run_index}",
            turn_policy=TurnPolicy(record_interrupted_played_history=True),
        ),
        providers,
        emit=on_event,
        emit_audio=on_audio,
        turn_engine=_build_turn_engine(config, turn_engine_factory),
    )
    try:
        runner = SessionScenarioRunner(session, audio_sink=audio_sink)
        report = await runner.run(suite_turns)
    finally:
        await session.close()
    return report, first_audio_latencies


async def run_scenario_benchmark(
    config: ScenarioBenchmarkConfig | None = None,
    *,
    turns: tuple[ScenarioTurn, ...] | None = None,
    llm_factory: Callable[[], LLMProvider] | None = None,
    tts_factory: Callable[[], TTSProvider | StreamingInputTTSProvider] | None = None,
    turn_engine_factory: Callable[[], TurnDecisionEngine] | None = None,
) -> ScenarioBenchmarkSummary:
    """Execute repeated multi-turn scenario runs and aggregate quantitative metrics."""
    resolved = config or ScenarioBenchmarkConfig()
    suite_turns = turns if turns is not None else build_scenario_suite(resolved.suite)
    cancel_latencies: list[float] = []
    first_audio_latencies: list[float] = []
    backchannel_checks = 0
    backchannel_false_interrupts = 0
    echo_checks = 0
    echo_false_interrupts = 0
    interrupted_turns = 0
    reconciled_history_turns = 0
    stale_events_total = 0
    passed_runs = 0
    failures: list[str] = []

    for run_index in range(1, resolved.runs + 1):
        report, run_first_audio = await _run_single_benchmark(
            resolved,
            run_index,
            suite_turns,
            llm_factory=llm_factory,
            tts_factory=tts_factory,
            turn_engine_factory=turn_engine_factory,
        )
        first_audio_latencies.extend(run_first_audio)

        stale_events_total += report.stale_event_count
        if report.passed:
            passed_runs += 1
        else:
            failures.extend(f"run {run_index}: {msg}" for msg in report.failures)

        history_by_user = {turn.user: turn.assistant for turn in report.conversation_history}
        for step, result in zip(suite_turns, report.turns, strict=True):
            if step.barge_in is not None:
                if step.barge_in.expected_action is TurnAction.BACKCHANNEL:
                    backchannel_checks += 1
                    if result.playback.interrupted:
                        backchannel_false_interrupts += 1
                elif step.barge_in.expected_action is TurnAction.IGNORE:
                    echo_checks += 1
                    if result.playback.interrupted:
                        echo_false_interrupts += 1
                elif step.barge_in.expected_action is TurnAction.INTERRUPT:
                    interrupted_turns += 1
                    if result.cancel_latency_ms is not None:
                        cancel_latencies.append(result.cancel_latency_ms)
                    recorded = history_by_user.get(step.user_transcript, "")
                    if recorded.endswith("[interrupted]"):
                        reconciled_history_turns += 1

    return ScenarioBenchmarkSummary(
        suite=resolved.suite,
        provider=resolved.provider,
        tts_mode=resolved.tts_mode,
        turn_engine=resolved.turn_engine,
        runs=resolved.runs,
        total_turns=len(suite_turns) * resolved.runs,
        passed_runs=passed_runs,
        cancel_latency=_summarize_percentiles(cancel_latencies),
        first_audio_latency=_summarize_percentiles(first_audio_latencies),
        backchannel_checks=backchannel_checks,
        backchannel_false_interrupts=backchannel_false_interrupts,
        echo_checks=echo_checks,
        echo_false_interrupts=echo_false_interrupts,
        interrupted_turns=interrupted_turns,
        reconciled_history_turns=reconciled_history_turns,
        stale_events_total=stale_events_total,
        failures=tuple(failures),
    )


def format_benchmark_markdown(summary: ScenarioBenchmarkSummary) -> str:
    """Format benchmark summary as a concise Markdown report."""
    status = "PASS" if summary.passed else "FAIL"
    fa = summary.first_audio_latency
    cl = summary.cancel_latency
    lines = [
        f"# Open Voice Agent Scenario Benchmark ({status})",
        "",
        f"- **Suite**: `{summary.suite}` | **Provider**: `{summary.provider}` "
        f"| **TTS Mode**: `{summary.tts_mode}` | **Turn Engine**: `{summary.turn_engine}`",
        f"- **Runs**: {summary.passed_runs}/{summary.runs} passed ({summary.total_turns} turns total)",
        "",
        "| Metric | Value |",
        "| :--- | :--- |",
        f"| First-Audio Latency (P50 / P95 / Max) | {fa.p50_ms} ms / {fa.p95_ms} ms / {fa.max_ms} ms |",
        f"| Barge-in Cancel Latency (P50 / P95 / Max) | {cl.p50_ms} ms / {cl.p95_ms} ms / {cl.max_ms} ms |",
        f"| Backchannel False-Interrupt Rate | {summary.backchannel_false_interrupt_rate * 100:.1f}% "
        f"({summary.backchannel_false_interrupts}/{summary.backchannel_checks}) |",
        f"| Echo False-Interrupt Rate | {summary.echo_false_interrupt_rate * 100:.1f}% "
        f"({summary.echo_false_interrupts}/{summary.echo_checks}) |",
        f"| Interrupted History Reconciliation | {summary.history_reconciliation_rate * 100:.1f}% "
        f"({summary.reconciled_history_turns}/{summary.interrupted_turns}) |",
        f"| Stale Events Total | {summary.stale_events_total} |",
    ]
    if summary.failures:
        lines.extend(["", "## Failures", *(f"- {item}" for item in summary.failures)])
    return "\n".join(lines) + "\n"


def format_benchmark_json(summary: ScenarioBenchmarkSummary) -> str:
    return json.dumps(summary.as_dict(), ensure_ascii=False, indent=2) + "\n"


@dataclass(frozen=True, slots=True)
class FourWayProfile:
    """Neutral reference profile for 4-way voice architecture comparison."""

    name: str
    architecture: str
    tts_mode: TtsMode
    llm_chunk_delay_ms: int
    tts_frame_delay_ms: int


DEFAULT_FOUR_WAY_PROFILES: tuple[FourWayProfile, ...] = (
    FourWayProfile(
        name="local-zero-cost",
        architecture="Local $0 (Silero + X-ASR + Ollama + Kokoro/CosyVoice-Turbo)",
        tts_mode="sentence",
        llm_chunk_delay_ms=25,
        tts_frame_delay_ms=45,
    ),
    FourWayProfile(
        name="overseas-cascaded",
        architecture="Overseas Cascaded (Streaming ASR + LLM + WS TTS)",
        tts_mode="streaming",
        llm_chunk_delay_ms=14,
        tts_frame_delay_ms=18,
    ),
    FourWayProfile(
        name="cn-cloud",
        architecture="CN Cloud Cascaded (Streaming ASR + LLM + CosyVoice WS)",
        tts_mode="streaming",
        llm_chunk_delay_ms=16,
        tts_frame_delay_ms=20,
    ),
    FourWayProfile(
        name="native-s2s",
        architecture="Native S2S (OpenAI Realtime / Gemini Live)",
        tts_mode="streaming",
        llm_chunk_delay_ms=8,
        tts_frame_delay_ms=10,
    ),
)


@dataclass(frozen=True, slots=True)
class FourWayBenchmarkSummary:
    """Aggregated 4-way comparison matrix across open-loop and +800ms dynamic barge-in."""

    suite: str
    runs: int
    turn_engine: str
    results: tuple[tuple[FourWayProfile, ScenarioBenchmarkSummary], ...]

    @property
    def passed(self) -> bool:
        return all(summary.passed for _, summary in self.results)

    def as_dict(self) -> dict[str, Any]:
        return {
            "suite": self.suite,
            "runs": self.runs,
            "turn_engine": self.turn_engine,
            "passed": self.passed,
            "profiles": [
                {
                    "name": profile.name,
                    "architecture": profile.architecture,
                    "tts_mode": profile.tts_mode,
                    "summary": summary.as_dict(),
                }
                for profile, summary in self.results
            ],
        }


async def run_four_way_benchmark(
    *,
    suite: SuiteName = "barge-in-800ms",
    runs: int = 3,
    turn_engine: TurnEngineMode = "smart-turn",
    profiles: tuple[FourWayProfile, ...] = DEFAULT_FOUR_WAY_PROFILES,
) -> FourWayBenchmarkSummary:
    """Run the neutral 4-way architecture comparison under identical dynamic barge-in rules."""
    collected: list[tuple[FourWayProfile, ScenarioBenchmarkSummary]] = []
    for profile in profiles:
        summary = await run_scenario_benchmark(
            ScenarioBenchmarkConfig(
                suite=suite,
                runs=runs,
                tts_mode=profile.tts_mode,
                turn_engine=turn_engine,
                llm_chunk_delay_ms=profile.llm_chunk_delay_ms,
                tts_frame_delay_ms=profile.tts_frame_delay_ms,
                provider="mock",
            )
        )
        collected.append((profile, summary))
    return FourWayBenchmarkSummary(
        suite=suite,
        runs=runs,
        turn_engine=turn_engine,
        results=tuple(collected),
    )


def format_four_way_markdown(matrix: FourWayBenchmarkSummary) -> str:
    """Render a neutral 4-way Markdown comparison table (no external commercial links)."""
    status = "PASS" if matrix.passed else "FAIL"
    lines = [
        f"# Open Voice Agent 4-Way Architecture Benchmark ({status})",
        "",
        f"- **Suite**: `{matrix.suite}` | **Runs**: {matrix.runs} | **Turn Engine**: `{matrix.turn_engine}`",
        "",
        "| Profile | TTS Mode | First-Audio P50 | Cancel P50 | History Reconciled | Stale Events |",
        "| :--- | :--- | :--- | :--- | :--- | :--- |",
    ]
    for profile, summary in matrix.results:
        fa = summary.first_audio_latency.p50_ms
        cl = summary.cancel_latency.p50_ms
        rec = f"{summary.history_reconciliation_rate * 100:.0f}%"
        lines.append(
            f"| `{profile.name}` | `{profile.tts_mode}` | {fa} ms | {cl} ms | {rec} | {summary.stale_events_total} |"
        )
    return "\n".join(lines) + "\n"


def format_four_way_json(matrix: FourWayBenchmarkSummary) -> str:
    return json.dumps(matrix.as_dict(), ensure_ascii=False, indent=2) + "\n"
