"""Unit tests for streaming LLM Function Calling, tool cancellation, and spoken length caps."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Mapping
from typing import Any

import pytest

from open_voice_agent import (
    AgentSession,
    AudioFrame,
    LocalRuleTurnEngine,
    RoundState,
    SessionEvent,
    ToolCall,
    ToolCallEvent,
    ToolDefinition,
    ToolExchange,
    ToolResultEvent,
    TurnCancelledEvent,
    TurnPolicy,
    VoiceAgent,
)
from open_voice_agent.llm.ollama import OllamaStreamingLlm
from open_voice_agent.llm.openai_compat import OpenAICompatibleLlm
from open_voice_agent.personas import list_personas
from open_voice_agent.runtime.providers import (
    CancellationMode,
    ConversationTurn,
    ProviderCapabilities,
    ProviderStage,
    ToolCallingLLMProvider,
)


class _ScriptedToolLlm:
    """Deterministic ToolCallingLLMProvider for testing multi-round tool calls."""

    capabilities = ProviderCapabilities(
        stage=ProviderStage.LLM,
        streaming_input=False,
        streaming_output=True,
        cancellation=CancellationMode.COOPERATIVE,
    )

    def __init__(self, rounds: list[list[str | ToolCall]]) -> None:
        self._rounds = rounds
        self.received_exchanges: list[tuple[ToolExchange, ...]] = []

    async def stream(self, transcript: str) -> AsyncIterator[str]:
        yield f"echo:{transcript}"

    async def stream_with_tools(
        self,
        history: tuple[ConversationTurn, ...],
        transcript: str,
        tools: tuple[ToolDefinition, ...],
        tool_exchanges: tuple[ToolExchange, ...] = (),
    ) -> AsyncIterator[str | ToolCall]:
        del history, transcript, tools
        idx = len(self.received_exchanges)
        self.received_exchanges.append(tool_exchanges)
        items = self._rounds[idx] if idx < len(self._rounds) else []
        for item in items:
            yield item


class _StubTts:
    capabilities = ProviderCapabilities(
        stage=ProviderStage.TTS,
        streaming_input=False,
        streaming_output=True,
        cancellation=CancellationMode.COOPERATIVE,
    )

    async def synthesize(self, text: str, *, round_id: str) -> AsyncIterator[AudioFrame]:
        yield AudioFrame(
            round_id=round_id,
            frame_id=f"{round_id}:f1",
            payload=b"\x00\x00" * 160,
            sample_rate=16000,
            duration_ms=20,
            text=text,
        )


class _RecordingTurnEngine(LocalRuleTurnEngine):
    def __init__(self) -> None:
        super().__init__()
        self.tool_running_observations: list[bool] = []

    def on_assistant_state(self, now_ms: int, *, speaking: bool, tool_running: bool = False) -> None:
        self.tool_running_observations.append(tool_running)
        super().on_assistant_state(now_ms, speaking=speaking, tool_running=tool_running)


def test_tool_and_policy_validation() -> None:
    tool = ToolDefinition(
        name="  get_weather ",
        description="Get weather for a city",
        parameters={"type": "object", "properties": {"city": {"type": "string"}}},
        handler=lambda args: f"Sunny in {args['city']}",
    )
    assert tool.name == "get_weather"
    schema = tool.to_openai_schema()
    assert schema["type"] == "function"
    assert schema["function"]["name"] == "get_weather"

    with pytest.raises(ValueError, match="tool name"):
        ToolDefinition(name=" ", description="desc", parameters={}, handler=lambda _: "")
    with pytest.raises(ValueError, match="tool description"):
        ToolDefinition(name="t", description=" ", parameters={}, handler=lambda _: "")
    with pytest.raises(ValueError, match="call_id"):
        ToolCall(call_id="", name="t", arguments={})
    with pytest.raises(ValueError, match="tool name"):
        ToolCall(call_id="c1", name="", arguments={})
    with pytest.raises(ValueError, match="max_tool_rounds"):
        TurnPolicy(max_tool_rounds=0)
    with pytest.raises(ValueError, match="max_response_chars"):
        TurnPolicy(max_response_chars=0)


def test_persona_and_ollama_brevity_defaults() -> None:
    assert OllamaStreamingLlm().max_tokens <= 120
    assert OpenAICompatibleLlm().max_tokens <= 180
    personas = list_personas()
    assert len(personas) == 8
    for persona in personas:
        prompt = persona.system_prompt
        if persona.default_mode == "interpreter":
            assert "Output ONLY the translation" in prompt
        else:
            assert ("60 字" in prompt) or ("35 words" in prompt) or ("1 到 2 句" in prompt)


def test_agent_session_tool_call_sync_and_async_with_tts() -> None:
    async def scenario() -> None:
        events: list[SessionEvent] = []
        audio_frames: list[AudioFrame] = []

        async def emit(event: SessionEvent) -> None:
            events.append(event)

        async def emit_audio(frame: AudioFrame) -> None:
            audio_frames.append(frame)

        async def lookup_stock(args: Mapping[str, Any]) -> str:
            return f"{args['symbol']}=188"

        tools = (
            ToolDefinition(
                name="add",
                description="Add two numbers",
                parameters={"type": "object", "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}}},
                handler=lambda args: str(int(args["a"]) + int(args["b"])),
            ),
            ToolDefinition(
                name="stock",
                description="Lookup stock price",
                parameters={"type": "object", "properties": {"symbol": {"type": "string"}}},
                handler=lookup_stock,
            ),
        )
        llm = _ScriptedToolLlm(
            [
                [ToolCall(call_id="c1", name="add", arguments={"a": 2, "b": 3})],
                [ToolCall(call_id="c2", name="stock", arguments={"symbol": "GOOG"})],
                ["结果是 5，", "GOOG 现价 188。"],
            ]
        )
        assert isinstance(llm, ToolCallingLLMProvider)

        session = AgentSession(
            "s-tools",
            llm=llm,
            tts=_StubTts(),
            emit=emit,
            emit_audio=emit_audio,
            tools=tools,
        )
        assert len(session.tools) == 2
        turn_id = await session.start_turn("算一下 2+3 并查 GOOG")
        reply = await session.wait_turn(turn_id)
        await session.wait_event_sink_idle()

        assert reply == "结果是 5，GOOG 现价 188。"
        assert not session.is_tool_running
        assert len(audio_frames) >= 1
        assert len(llm.received_exchanges) == 3
        assert llm.received_exchanges[1][0].result.output == "5"
        assert llm.received_exchanges[2][1].result.output == "GOOG=188"

        call_events = [e for e in events if isinstance(e, ToolCallEvent)]
        result_events = [e for e in events if isinstance(e, ToolResultEvent)]
        assert [e.name for e in call_events] == ["add", "stock"]
        assert [(e.name, e.output, e.is_error) for e in result_events] == [
            ("add", "5", False),
            ("stock", "GOOG=188", False),
        ]
        assert session.conversation_history[-1].assistant == reply
        await session.close()

    asyncio.run(scenario())


def test_duplicate_tool_name_rejected() -> None:
    tool = ToolDefinition(name="dup", description="desc", parameters={}, handler=lambda _: "ok")
    llm = _ScriptedToolLlm([])

    async def noop(event: SessionEvent) -> None:
        del event

    with pytest.raises(ValueError, match="duplicate tool name"):
        AgentSession("s-dup", llm=llm, emit=noop, tools=(tool, tool))


def test_tool_running_propagated_and_cancelled_on_barge_in() -> None:
    async def scenario() -> None:
        events: list[SessionEvent] = []
        tool_started = asyncio.Event()
        tool_cancelled = asyncio.Event()

        async def emit(event: SessionEvent) -> None:
            events.append(event)

        async def slow_tool(args: Mapping[str, Any]) -> str:
            del args
            tool_started.set()
            try:
                await asyncio.sleep(10)
                return "never"
            except asyncio.CancelledError:
                tool_cancelled.set()
                raise

        tool = ToolDefinition(
            name="slow_lookup",
            description="Slow external call",
            parameters={"type": "object", "properties": {}},
            handler=slow_tool,
        )
        llm = _ScriptedToolLlm(
            [
                [ToolCall(call_id="c-slow", name="slow_lookup", arguments={})],
                ["should never stream"],
            ]
        )
        engine = _RecordingTurnEngine()
        session = AgentSession("s-cancel-tool", llm=llm, emit=emit, tools=(tool,), turn_engine=engine)

        turn_id = await session.start_turn("帮我查一下")
        await asyncio.wait_for(tool_started.wait(), timeout=2.0)
        assert session.is_tool_running is True

        await session.evaluate_turn(now_ms=100, speech_active=True, transcript="等一下")
        assert True in engine.tool_running_observations

        cancelled_turn = await session.interrupt(reason="user_speech")
        await asyncio.wait_for(tool_cancelled.wait(), timeout=2.0)
        await session.wait_event_sink_idle()

        assert cancelled_turn == turn_id
        assert session.is_tool_running is False
        round_snapshot = session.controller.get_round(session.round_id_for_turn(turn_id))
        assert round_snapshot is not None
        assert round_snapshot.state is RoundState.INTERRUPTED
        assert any(isinstance(e, TurnCancelledEvent) and e.reason == "user_speech" for e in events)
        assert not any(isinstance(e, ToolResultEvent) for e in events)
        await session.close()

    asyncio.run(scenario())


def test_tool_error_isolation_unknown_tool_and_round_limit() -> None:
    async def scenario() -> None:
        events: list[SessionEvent] = []

        async def emit(event: SessionEvent) -> None:
            events.append(event)

        def broken(_: Mapping[str, Any]) -> str:
            raise RuntimeError("boom")

        tool = ToolDefinition(name="broken", description="Always fails", parameters={}, handler=broken)
        llm = _ScriptedToolLlm(
            [
                [
                    ToolCall(call_id="c1", name="broken", arguments={}),
                    ToolCall(call_id="c2", name="missing_tool", arguments={}),
                ],
                ["抱歉，工具暂时不可用。"],
            ]
        )
        session = AgentSession(
            "s-err",
            llm=llm,
            emit=emit,
            tools=(tool,),
            turn_policy=TurnPolicy(max_tool_rounds=2),
        )
        turn_id = await session.start_turn("试一下")
        reply = await session.wait_turn(turn_id)
        await session.wait_event_sink_idle()

        assert reply == "抱歉，工具暂时不可用。"
        results = [e for e in events if isinstance(e, ToolResultEvent)]
        assert len(results) == 2
        assert results[0].is_error is True and "boom" in results[0].output
        assert results[1].is_error is True and "Unknown tool: missing_tool" in results[1].output
        await session.close()

    asyncio.run(scenario())


def test_spoken_max_response_chars_guardrail() -> None:
    async def scenario() -> None:
        events: list[SessionEvent] = []

        async def emit(event: SessionEvent) -> None:
            events.append(event)

        llm = _ScriptedToolLlm([["一二三四五六七八九十", "额外很长的废话内容"]])
        tool = ToolDefinition(name="noop", description="noop", parameters={}, handler=lambda _: "ok")
        session = AgentSession(
            "s-cap",
            llm=llm,
            emit=emit,
            tools=(tool,),
            turn_policy=TurnPolicy(max_response_chars=10),
        )
        turn_id = await session.start_turn("简短回答")
        reply = await session.wait_turn(turn_id)
        assert reply == "一二三四五六七八九十"
        await session.close()

    asyncio.run(scenario())


def test_openai_compatible_stream_with_tools_sse() -> None:
    async def scenario() -> None:
        captured_bodies: list[dict[str, Any]] = []

        async def fake_transport(
            url: str,
            headers: dict[str, str],
            body: dict[str, Any],
            timeout_s: float,
        ) -> AsyncIterator[bytes]:
            del url, headers, timeout_s
            captured_bodies.append(body)
            if len(captured_bodies) == 1:
                chunks = [
                    {
                        "choices": [
                            {
                                "delta": {
                                    "tool_calls": [
                                        {
                                            "index": 0,
                                            "id": "call_abc",
                                            "function": {"name": "get_time", "arguments": '{"tz":'},
                                        }
                                    ]
                                }
                            }
                        ]
                    },
                    {
                        "choices": [
                            {
                                "delta": {
                                    "tool_calls": [
                                        {
                                            "index": 0,
                                            "function": {"arguments": '"Asia/Shanghai"}'},
                                        }
                                    ]
                                }
                            }
                        ]
                    },
                ]
                for chunk in chunks:
                    yield f"data: {json.dumps(chunk)}\n".encode()
                yield b"data: [DONE]\n"
            else:
                yield f'data: {json.dumps({"choices": [{"delta": {"content": "现在是 10 点。"}}]})}\n'.encode()
                yield b"data: [DONE]\n"

        tool = ToolDefinition(
            name="get_time",
            description="Get current time",
            parameters={"type": "object", "properties": {"tz": {"type": "string"}}},
            handler=lambda args: f"10:00 ({args['tz']})",
        )
        llm = OpenAICompatibleLlm(
            model="gpt-4o-mini",
            base_url=f"{'https'}://api.example.test/v1",
            line_transport=fake_transport,
        )
        async with VoiceAgent(llm=llm, tools=(tool,)) as agent:
            reply = await agent.ask("现在几点？")

        assert reply.assistant_text == "现在是 10 点。"
        assert len(captured_bodies) == 2
        assert captured_bodies[0]["tools"][0]["function"]["name"] == "get_time"
        second_messages = captured_bodies[1]["messages"]
        assert any(m.get("role") == "tool" and m.get("tool_call_id") == "call_abc" for m in second_messages)

    asyncio.run(scenario())


def test_ollama_stream_with_tools_ndjson_server() -> None:
    pytest.importorskip("aiohttp")
    from aiohttp import web

    async def scenario() -> None:
        received_payloads: list[dict[str, Any]] = []

        async def handle_chat(request: web.Request) -> web.StreamResponse:
            body = await request.json()
            if body.get("stream") is False:
                return web.json_response({"done": True})
            received_payloads.append(body)
            resp = web.StreamResponse(status=200, headers={"Content-Type": "application/x-ndjson"})
            await resp.prepare(request)
            if len(received_payloads) == 1:
                line = {
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {"function": {"name": "calc", "arguments": {"expr": "6*7"}}}
                        ],
                    },
                    "done": True,
                    "prompt_eval_count": 20,
                    "eval_count": 10,
                }
                await resp.write((json.dumps(line) + "\n").encode("utf-8"))
            else:
                line = {
                    "message": {"role": "assistant", "content": "六乘以七等于四十二。"},
                    "done": True,
                    "prompt_eval_count": 30,
                    "eval_count": 8,
                }
                await resp.write((json.dumps(line) + "\n").encode("utf-8"))
            await resp.write_eof()
            return resp

        app = web.Application()
        app.router.add_post("/api/chat", handle_chat)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        try:
            sockets = site._server.sockets  # type: ignore[union-attr]
            port = sockets[0].getsockname()[1]
            base_url = f"{'http'}://127.0.0.1:{port}"
            llm = OllamaStreamingLlm(base_url=base_url, model="qwen3:4b-instruct")
            tool = ToolDefinition(
                name="calc",
                description="Evaluate math",
                parameters={"type": "object", "properties": {"expr": {"type": "string"}}},
                handler=lambda args: "42" if args["expr"] == "6*7" else "0",
            )
            async with VoiceAgent(llm=llm, tools=(tool,)) as agent:
                reply = await agent.ask("六乘以七是多少")
            assert reply.assistant_text == "六乘以七等于四十二。"
            assert len(received_payloads) == 2
            assert received_payloads[0]["tools"][0]["function"]["name"] == "calc"
            assert any(m.get("role") == "tool" and m.get("content") == "42" for m in received_payloads[1]["messages"])
        finally:
            await runner.cleanup()

    asyncio.run(scenario())
