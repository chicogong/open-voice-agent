"""Unit tests for OpenAICompatibleLlm, TurnDecisionMessage, and VoiceAgent facade."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from typing import Any

import pytest

from open_voice_agent import (
    AgentTurnReply,
    TurnAction,
    TurnDecisionEvent,
    VoiceAgent,
)
from open_voice_agent.llm import (
    OllamaStreamingLlm,
    OpenAICompatibleLlm,
    parse_sse_data_line,
)
from open_voice_agent.protocol import TurnDecisionMessage, session_event_to_browser_message
from open_voice_agent.runtime.providers import ConversationTurn


def test_parse_sse_data_line_handles_chunks_comments_and_done() -> None:
    assert parse_sse_data_line(b"\n") == (False, None)
    assert parse_sse_data_line(b": keep-alive\n") == (False, None)
    assert parse_sse_data_line(b"event: message\n") == (False, None)
    assert parse_sse_data_line(b"data: [DONE]\n") == (True, None)

    done, payload = parse_sse_data_line(b'data: {"choices":[{"delta":{"content":"hello"}}]}\n')
    assert not done
    assert payload is not None
    assert payload["choices"][0]["delta"]["content"] == "hello"

    with pytest.raises(RuntimeError, match="malformed JSON"):
        parse_sse_data_line(b"data: {bad-json}\n")


def test_openai_compatible_llm_streams_conversation_and_metrics() -> None:
    captured: dict[str, Any] = {}

    async def fake_transport(
        url: str,
        headers: dict[str, str],
        body: dict[str, Any],
        timeout_s: float,
    ) -> AsyncIterator[bytes]:
        captured["url"] = url
        captured["headers"] = headers
        captured["body"] = body
        captured["timeout_s"] = timeout_s
        for line in (
            b": ping\n",
            b'data: {"choices":[{"delta":{"role":"assistant"}}]}\n',
            b'data: {"choices":[{"delta":{"content":"Hello "}}]}\n',
            b'data: {"choices":[{"delta":{"content":"world!"}}]}\n',
            b'data: {"choices":[],"usage":{"prompt_tokens":18,"completion_tokens":4}}\n',
            b"data: [DONE]\n",
        ):
            yield line

    llm = OpenAICompatibleLlm(
        model="deepseek-chat",
        base_url="https://api.deepseek.com/v1",
        api_key="sk-test-key",
        line_transport=fake_transport,
    )

    async def run() -> str:
        chunks = [
            chunk
            async for chunk in llm.stream_conversation(
                (ConversationTurn("Hi", "Hello!"),),
                "How are you?",
            )
        ]
        return "".join(chunks)

    result = asyncio.run(run())
    assert result == "Hello world!"
    assert captured["url"] == "https://api.deepseek.com/v1/chat/completions"
    assert captured["headers"]["Authorization"] == "Bearer sk-test-key"
    assert captured["body"]["model"] == "deepseek-chat"
    assert len(captured["body"]["messages"]) == 4
    assert captured["body"]["messages"][1] == {"role": "user", "content": "Hi"}
    assert captured["body"]["messages"][2] == {"role": "assistant", "content": "Hello!"}
    assert llm.last_metrics is not None
    assert llm.last_metrics.prompt_tokens == 18
    assert llm.last_metrics.completion_tokens == 4
    assert llm.last_metrics.first_token_ms is not None


def test_openai_compatible_llm_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OVA_LLM_API_KEY", "sk-ova")
    monkeypatch.setenv("OVA_LLM_BASE_URL", "https://api.example.com/v1")
    monkeypatch.setenv("OVA_LLM_MODEL", "qwen-plus")

    llm = OpenAICompatibleLlm.from_env()
    assert llm.api_key == "sk-ova"
    assert llm.base_url == "https://api.example.com/v1"
    assert llm.model == "qwen-plus"
    assert llm.completions_url == "https://api.example.com/v1/chat/completions"


def test_turn_decision_event_maps_to_browser_message() -> None:
    event = TurnDecisionEvent(
        session_id="browser-1",
        action="backchannel",
        reason="short_backchannel_ignored",
        engine="local-rule",
        decided_at_ms=1280,
        is_current=True,
        turn_id=2,
        round_id="browser-turn-2",
    )
    message = session_event_to_browser_message(event)
    assert isinstance(message, TurnDecisionMessage)
    assert message.as_dict() == {
        "type": "turn_decision",
        "action": "backchannel",
        "reason": "short_backchannel_ignored",
        "engine": "local-rule",
        "decided_at_ms": 1280,
        "is_current": True,
        "turn_id": 2,
    }


def test_voice_agent_mock_facade_runs_multi_turn_with_smart_turn() -> None:
    async def run() -> tuple[AgentTurnReply, int, TurnAction]:
        async with VoiceAgent.mock() as agent:
            reply = await agent.ask("你好，请介绍一下你自己")
            directive = await agent.evaluate_turn(
                now_ms=500,
                speech_active=True,
                transcript="嗯",
                is_final=True,
            )
            return reply, len(agent.history), directive.action

    reply, history_len, action = asyncio.run(run())
    assert reply.turn_id == 1
    assert reply.assistant_text
    assert len(reply.audio_frames) > 0
    assert not reply.cancelled
    assert history_len == 1
    assert action is not TurnAction.INTERRUPT


def test_voice_agent_from_env_selects_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OVA_LLM_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    local_agent = VoiceAgent.from_env()
    assert isinstance(local_agent._llm, OllamaStreamingLlm)

    monkeypatch.setenv("OPENAI_API_KEY", "sk-live-test")
    cloud_agent = VoiceAgent.from_env()
    assert isinstance(cloud_agent._llm, OpenAICompatibleLlm)


def test_openai_compatible_llm_closes_transport_and_records_metrics_on_cancel() -> None:
    closed = False

    async def slow_transport(
        url: str,
        headers: dict[str, str],
        body: dict[str, Any],
        timeout_s: float,
    ) -> AsyncIterator[bytes]:
        nonlocal closed
        try:
            yield b'data: {"choices":[{"delta":{"content":"First "}}]}\n'
            await asyncio.sleep(60)
        finally:
            closed = True

    llm = OpenAICompatibleLlm(
        model="gpt-4o-mini",
        base_url="https://api.openai.com/v1",
        api_key="sk-test",
        line_transport=slow_transport,
    )

    async def run() -> list[str]:
        collected: list[str] = []
        stream = llm.stream_conversation((), "Tell me a story")
        async for chunk in stream:
            collected.append(chunk)
            await stream.aclose()
            break
        return collected

    chunks = asyncio.run(run())
    assert chunks == ["First "]
    assert closed is True
    assert llm.last_metrics is not None
    assert llm.last_metrics.first_token_ms is not None
    assert llm.last_metrics.total_duration_ms >= 0


def test_browser_server_config_defaults_and_validation() -> None:
    from open_voice_agent.transport.config import BrowserServerConfig

    default_cfg = BrowserServerConfig()
    assert default_cfg.host == "127.0.0.1"
    assert default_cfg.port == 8765
    assert default_cfg.smart_turn is True
    assert default_cfg.llm_provider == "ollama"

    with pytest.raises(ValueError, match="requires --llm"):
        BrowserServerConfig(enable_tts=True)

    with pytest.raises(ValueError, match="llm_provider"):
        BrowserServerConfig(llm_provider="unknown")

    with pytest.raises(ValueError, match="port"):
        BrowserServerConfig(port=0)

    with pytest.raises(ValueError, match="demo_mode"):
        BrowserServerConfig(demo_mode=True, enable_llm=True)


async def _collect(stream: AsyncIterator[str]) -> list[str]:
    return [chunk async for chunk in stream]


def test_openai_compat_validation_sse_and_stream_edge_cases() -> None:
    from open_voice_agent.llm.openai_compat import OpenAICompatMetrics, _extract_delta_content

    assert OpenAICompatMetrics(10, 0, 1.0, 100.0).tokens_per_second is None
    assert OpenAICompatMetrics(10, 20, 1.0, 2000.0).tokens_per_second == 10.0

    assert parse_sse_data_line(b"data:   \n") == (False, None)
    with pytest.raises(RuntimeError, match="JSON object"):
        parse_sse_data_line(b"data: [1, 2, 3]\n")

    with pytest.raises(RuntimeError, match="stream error: rate_limit"):
        _extract_delta_content({"error": {"message": "rate_limit"}})
    assert _extract_delta_content({"choices": []}) == ""
    assert _extract_delta_content({"choices": ["bad"]}) == ""
    assert _extract_delta_content({"choices": [{"delta": "bad"}]}) == ""
    with pytest.raises(RuntimeError, match="must be text"):
        _extract_delta_content({"choices": [{"delta": {"content": 123}}]})

    with pytest.raises(ValueError, match="base_url"):
        OpenAICompatibleLlm(base_url="ftp://example.com")
    with pytest.raises(ValueError, match="model"):
        OpenAICompatibleLlm(model="   ")
    with pytest.raises(ValueError, match="timeout_s"):
        OpenAICompatibleLlm(timeout_s=0)
    with pytest.raises(ValueError, match="max_tokens"):
        OpenAICompatibleLlm(max_tokens=0)

    async def ok_transport(
        url: str, headers: dict[str, str], body: dict[str, Any], timeout_s: float
    ) -> AsyncIterator[bytes]:
        yield b'data: {"choices":[{"delta":{"content":"ok"}}]}\n'
        yield b"data: [DONE]\n"

    llm = OpenAICompatibleLlm(
        base_url="https://api.example.com/v1/chat/completions",
        line_transport=ok_transport,
    )
    assert llm.completions_url == "https://api.example.com/v1/chat/completions"
    assert asyncio.run(_collect(llm.stream("ping"))) == ["ok"]

    with pytest.raises(ValueError, match="transcript"):
        asyncio.run(_collect(llm.stream_conversation((), "   ")))


def test_openai_compat_live_aiohttp_and_urllib_transports() -> None:
    pytest.importorskip("aiohttp")
    from open_voice_agent.llm.openai_compat import _aiohttp_line_transport, _urllib_line_transport

    async def scenario() -> None:
        from aiohttp import web

        async def sse_ok(request: Any) -> Any:
            resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await resp.prepare(request)
            await resp.write(b'data: {"choices":[{"delta":{"content":"hi"}}]}\n\n')
            await resp.write(b"data: [DONE]\n\n")
            return resp

        async def sse_err(_: Any) -> Any:
            return web.Response(status=401, text="bad api key")

        app = web.Application()
        app.router.add_post("/ok/chat/completions", sse_ok)
        app.router.add_post("/err/chat/completions", sse_err)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        assert site._server is not None
        port = site._server.sockets[0].getsockname()[1]
        try:
            for transport in (_aiohttp_line_transport, _urllib_line_transport):
                llm_ok = OpenAICompatibleLlm(
                    base_url=f"http://127.0.0.1:{port}/ok",
                    api_key="sk-1",
                    line_transport=transport,
                )
                assert await _collect(llm_ok.stream("hello")) == ["hi"]

                llm_err = OpenAICompatibleLlm(
                    base_url=f"http://127.0.0.1:{port}/err",
                    api_key="sk-1",
                    line_transport=transport,
                )
                with pytest.raises(RuntimeError, match="HTTP 401"):
                    await _collect(llm_err.stream("hello"))

            llm_default = OpenAICompatibleLlm(base_url=f"http://127.0.0.1:{port}/ok")
            assert await _collect(llm_default.stream("hello")) == ["hi"]
        finally:
            await runner.cleanup()

    asyncio.run(scenario())


def test_voice_agent_serve_browser_delegates_to_transport(monkeypatch: pytest.MonkeyPatch) -> None:
    from open_voice_agent.transport import browser as browser_mod

    captured: list[Any] = []
    monkeypatch.setattr(browser_mod, "create_browser_app", lambda *args, **kwargs: ("app", kwargs))
    aiohttp = pytest.importorskip("aiohttp")
    monkeypatch.setattr(aiohttp.web, "run_app", lambda app, **kwargs: captured.append((app, kwargs)))

    agent = VoiceAgent.mock()
    agent.serve_browser(host="127.0.0.1", port=9123)
    assert len(captured) == 1
    assert captured[0][1]["port"] == 9123
    assert asyncio.run(agent.interrupt()) is None

