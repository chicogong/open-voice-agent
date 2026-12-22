"""Unit and real-TCP tests for voice-native tools, MCP bridge, SQLite/HTTP RAG, and memory."""

from __future__ import annotations

import asyncio
import json
import threading
import time
from collections.abc import AsyncIterator, Mapping, Sequence
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

import pytest

from open_voice_agent import (
    AgentSession,
    AssistantTextEvent,
    HttpKnowledgeRetriever,
    KnowledgeChunk,
    McpHttpToolBridge,
    McpServerConfig,
    SqliteKnowledgeBase,
    SqliteMemoryStore,
    ToolCall,
    ToolDefinition,
    ToolExchange,
    ToolResultEvent,
    TurnPolicy,
    VoiceAgent,
)
from open_voice_agent.runtime.audio import AudioFrame
from open_voice_agent.runtime.events import SessionEvent
from open_voice_agent.runtime.providers import CancellationMode, ConversationTurn, ProviderCapabilities, ProviderStage

_SCHEME = "http" + "://"


class _CapturingToolLlm:
    """Deterministic tool-calling LLM that records received transcripts and tool exchanges."""

    capabilities = ProviderCapabilities(
        stage=ProviderStage.LLM, streaming_input=False, streaming_output=True, cancellation=CancellationMode.COOPERATIVE
    )

    def __init__(
        self,
        *,
        tool_call: ToolCall | None = None,
        final_reply: str = "好的，已经查到了。",
    ) -> None:
        self.tool_call = tool_call
        self.final_reply = final_reply
        self.seen_transcripts: list[str] = []
        self.seen_exchanges: list[tuple[ToolExchange, ...]] = []

    async def stream(self, prompt: str) -> AsyncIterator[str]:
        self.seen_transcripts.append(prompt)
        yield self.final_reply

    async def stream_conversation(
        self,
        history: Sequence[ConversationTurn],
        transcript: str,
    ) -> AsyncIterator[str]:
        self.seen_transcripts.append(transcript)
        yield self.final_reply

    async def stream_with_tools(
        self,
        history: Sequence[ConversationTurn],
        transcript: str,
        tools: Sequence[ToolDefinition],
        tool_exchanges: Sequence[ToolExchange] = (),
    ) -> AsyncIterator[str | ToolCall]:
        self.seen_transcripts.append(transcript)
        self.seen_exchanges.append(tuple(tool_exchanges))
        if self.tool_call is not None and not tool_exchanges:
            yield self.tool_call
            return
        if tool_exchanges:
            last = tool_exchanges[-1].result
            yield f"结果是：{last.output}"
            return
        yield self.final_reply


class _RecordingTts:
    """Minimal TTS that records every synthesized sentence."""

    capabilities = ProviderCapabilities(
        stage=ProviderStage.TTS, streaming_input=False, streaming_output=True, cancellation=CancellationMode.COOPERATIVE
    )

    def __init__(self) -> None:
        self.spoken: list[str] = []

    async def synthesize(self, text: str, *, round_id: str) -> AsyncIterator[AudioFrame]:
        self.spoken.append(text)
        yield AudioFrame(
            round_id=round_id,
            frame_id=f"f-{len(self.spoken)}",
            payload=b"\x00\x00" * 160,
            duration_ms=10,
            text=text,
            sample_rate=16000,
            channels=1,
        )


def _start_http_server(handler_cls: type[BaseHTTPRequestHandler]) -> tuple[HTTPServer, str]:
    server = HTTPServer(("127.0.0.1", 0), handler_cls)
    host, port = server.server_address[:2]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, f"{_SCHEME}{host}:{port}"


def test_sqlite_knowledge_base_bilingual_fts_and_tool(tmp_path: Path) -> None:
    async def _run() -> None:
        docs_dir = tmp_path / "docs"
        docs_dir.mkdir()
        (docs_dir / "pricing.md").write_text(
            "企业版价格为每月 299 元，支持 20 路实时并发与私有化部署。\n",
            encoding="utf-8",
        )
        (docs_dir / "voice_latency.txt").write_text(
            "Silero VAD v6.2.1 runs on 32ms frames with CosyVoice Turbo streaming TTS.\n",
            encoding="utf-8",
        )

        kb = SqliteKnowledgeBase(tmp_path / "kb.sqlite3")
        try:
            added = kb.add_directory(docs_dir)
            assert added == 2

            t0 = time.perf_counter()
            zh_hits = await kb.retrieve("企业版价格多少", top_k=2)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            assert zh_hits
            assert "299" in zh_hits[0].content
            assert elapsed_ms < 50.0

            en_hits = await kb.retrieve("Silero CosyVoice latency", top_k=2)
            assert en_hits
            assert "Silero VAD" in en_hits[0].content

            tool = kb.as_tool(name="search_docs")
            assert tool.name == "search_docs"
            tool_out = await tool.handler({"query": "私有化部署"})
            assert "299" in str(tool_out)
        finally:
            await kb.aclose()

    asyncio.run(_run())


def test_http_knowledge_retriever_real_tcp_and_timeout() -> None:
    async def _run() -> None:
        delay_s = 0.0

        class _KbHandler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length)
                body = json.loads(raw.decode("utf-8"))
                if delay_s > 0:
                    time.sleep(delay_s)
                payload = {
                    "results": [
                        {
                            "id": "kb-1",
                            "title": "退款政策",
                            "content": f"收到查询：{body.get('query', '')}，支持 7 天无理由退款。",
                            "source": "policy.md",
                            "score": 0.92,
                        }
                    ]
                }
                encoded = json.dumps(payload).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(encoded)))
                self.end_headers()
                self.wfile.write(encoded)

            def log_message(self, format: str, *args: Any) -> None:
                return

        server, base_url = _start_http_server(_KbHandler)
        try:
            retriever = HttpKnowledgeRetriever(f"{base_url}/v1/search", timeout_s=1.0)
            chunks = await retriever.retrieve("怎么退款", top_k=2)
            assert len(chunks) == 1
            assert isinstance(chunks[0], KnowledgeChunk)
            assert "7 天无理由退款" in chunks[0].content

            delay_s = 0.35
            fast_timeout = HttpKnowledgeRetriever(f"{base_url}/v1/search", timeout_s=0.05)
            timed_out = await fast_timeout.retrieve("怎么退款", top_k=2)
            assert timed_out == ()
        finally:
            server.shutdown()
            server.server_close()

    asyncio.run(_run())


def test_sqlite_memory_store_persistence_hotwords_and_extractor(tmp_path: Path) -> None:
    async def _run() -> None:
        db_file = tmp_path / "memory.sqlite3"

        def _extractor(user_text: str, assistant_text: str) -> Sequence[tuple[str, str, str]]:
            if "住在北京" in user_text:
                return (("city", "北京", "profile"),)
            return ()

        store = SqliteMemoryStore(db_file, extractor=_extractor)
        await store.remember("preferred_name", "陈总", category="profile")
        await store.remember("hotword_brand", "CosyVoice", category="hotword")
        await store.record_turn("我住在北京朝阳区", "好的，记住了。")
        await store.aclose()

        reopened = SqliteMemoryStore(db_file)
        try:
            recalled = await reopened.recall("陈总在北京", limit=5)
            keys = {fact.key for fact in recalled}
            assert "preferred_name" in keys
            assert "city" in keys
            hotwords = await reopened.hotwords()
            assert "CosyVoice" in hotwords
        finally:
            await reopened.aclose()

    asyncio.run(_run())


def test_mcp_http_tool_bridge_real_tcp() -> None:
    async def _run() -> None:
        class _McpHandler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                req = json.loads(self.rfile.read(length).decode("utf-8"))
                method = req.get("method")
                req_id = req.get("id", 1)
                if method == "tools/list":
                    result: dict[str, Any] = {
                        "tools": [
                            {
                                "name": "get_weather",
                                "description": "查询城市天气",
                                "inputSchema": {
                                    "type": "object",
                                    "properties": {"city": {"type": "string"}},
                                    "required": ["city"],
                                },
                            }
                        ]
                    }
                elif method == "tools/call":
                    params = req.get("params", {})
                    city = params.get("arguments", {}).get("city", "未知")
                    result = {"content": [{"type": "text", "text": f"{city}晴，22度"}]}
                else:
                    result = {}
                encoded = json.dumps({"jsonrpc": "2.0", "id": req_id, "result": result}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(encoded)))
                self.end_headers()
                self.wfile.write(encoded)

            def log_message(self, format: str, *args: Any) -> None:
                return

        server, base_url = _start_http_server(_McpHandler)
        try:
            bridge = McpHttpToolBridge(McpServerConfig(url=f"{base_url}/mcp", timeout_s=2.0))
            tools = await bridge.discover_tools()
            assert len(tools) == 1
            assert tools[0].name == "get_weather"
            out = await tools[0].handler({"city": "上海"})
            assert out == "上海晴，22度"
        finally:
            server.shutdown()
            server.server_close()

    asyncio.run(_run())


def test_voice_agent_rag_memory_injection_keeps_clean_history(tmp_path: Path) -> None:
    async def _run() -> None:
        kb = SqliteKnowledgeBase(":memory:")
        kb.add_document(
            chunk_id="doc-1",
            title="质保说明",
            content="硬件主机提供两年免费换新服务。",
            source="warranty.md",
        )
        mem = SqliteMemoryStore(
            tmp_path / "mem.sqlite3",
            extractor=lambda u, a: (("last_topic", "质保", "topic"),) if "质保" in u else (),
        )
        await mem.remember("user_name", "林工", category="profile")

        llm = _CapturingToolLlm(final_reply="林工您好，硬件主机提供两年免费换新。")
        tts = _RecordingTts()

        agent = VoiceAgent(llm=llm, tts=tts, knowledge=kb, memory=mem)
        try:
            reply = await agent.ask("质保政策是什么")
            assert "两年免费换新" in reply.assistant_text
            assert len(llm.seen_transcripts) == 1
            prompt = llm.seen_transcripts[0]
            assert "[用户长期记忆]" in prompt
            assert "林工" in prompt
            assert "[参考知识]" in prompt
            assert "两年免费换新" in prompt
            assert "[用户当前输入]\n质保政策是什么" in prompt
            # History must stay clean (raw user transcript only)
            assert agent.history[0].user == "质保政策是什么"

            # Give background memory recording task a tick to finish
            await asyncio.sleep(0.05)
            recalled = await mem.recall("质保", limit=5)
            assert any(f.key == "last_topic" and f.value == "质保" for f in recalled)
        finally:
            await agent.close()
            await kb.aclose()
            await mem.aclose()

    asyncio.run(_run())


def test_slow_tool_emits_filler_speech_and_timeout_and_barge_in() -> None:
    async def _run() -> None:
        # 1. Slow tool triggers filler speech into TTS before tool completes
        async def _slow_lookup(args: Mapping[str, Any]) -> str:
            await asyncio.sleep(0.12)
            return "订单已发货"

        llm_filler = _CapturingToolLlm(tool_call=ToolCall("c1", "order_status", {"id": "1001"}))
        tts_filler = _RecordingTts()
        events: list[SessionEvent] = []

        async def _on_event(ev: SessionEvent) -> None:
            events.append(ev)

        agent = VoiceAgent(
            llm=llm_filler,
            tts=tts_filler,
            tools=(ToolDefinition("order_status", "查询订单", {}, _slow_lookup),),
            turn_policy=TurnPolicy(
                tool_timeout_s=2.0,
                tool_filler_delay_s=0.03,
                tool_filler_text="我帮您查一下，请稍等。",
            ),
            on_event=_on_event,
        )
        try:
            reply = await agent.ask("查一下订单1001")
            assert "订单已发货" in reply.assistant_text
            assert any("请稍等" in s for s in tts_filler.spoken)
            assert any(isinstance(ev, AssistantTextEvent) and "请稍等" in ev.delta for ev in events)
        finally:
            await agent.close()

        # 2. Tool timeout returns error ToolResult gracefully
        async def _hanging_tool(args: Mapping[str, Any]) -> str:
            await asyncio.sleep(2.0)
            return "never"

        llm_timeout = _CapturingToolLlm(tool_call=ToolCall("c2", "hang", {}))
        timeout_events: list[SessionEvent] = []

        async def _on_timeout_event(ev: SessionEvent) -> None:
            timeout_events.append(ev)

        agent_t = VoiceAgent(
            llm=llm_timeout,
            tools=(ToolDefinition("hang", "超时测试", {}, _hanging_tool),),
            turn_policy=TurnPolicy(tool_timeout_s=0.05),
            on_event=_on_timeout_event,
        )
        try:
            reply_t = await agent_t.ask("运行超时工具")
            assert "timed out" in reply_t.assistant_text
            assert any(isinstance(ev, ToolResultEvent) and ev.is_error for ev in timeout_events)
        finally:
            await agent_t.close()

        # 3. Barge-in cancels in-flight tool immediately
        cancelled_flag = asyncio.Event()
        started_flag = asyncio.Event()

        async def _cancellable_tool(args: Mapping[str, Any]) -> str:
            started_flag.set()
            try:
                await asyncio.sleep(5.0)
                return "done"
            except asyncio.CancelledError:
                cancelled_flag.set()
                raise

        llm_cancel = _CapturingToolLlm(tool_call=ToolCall("c3", "slow_cancel", {}))
        session = AgentSession(
            "barge-in-tool",
            llm=llm_cancel,
            emit=_on_timeout_event,
            tools=(ToolDefinition("slow_cancel", "可打断工具", {}, _cancellable_tool),),
            turn_policy=TurnPolicy(tool_timeout_s=5.0, tool_filler_delay_s=0.5, tool_filler_text="稍等"),
        )
        try:
            await session.start_turn("查一下")
            await asyncio.wait_for(started_flag.wait(), timeout=1.0)
            assert session.is_tool_running
            await session.interrupt(reason="user_barge_in")
            await asyncio.wait_for(cancelled_flag.wait(), timeout=1.0)
            assert not session.is_tool_running
        finally:
            await session.close()

    asyncio.run(_run())


def test_turn_policy_validation_new_fields() -> None:
    with pytest.raises(ValueError, match="tool_timeout_s"):
        TurnPolicy(tool_timeout_s=0)
    with pytest.raises(ValueError, match="tool_filler_delay_s"):
        TurnPolicy(tool_filler_delay_s=-0.1)
    with pytest.raises(ValueError, match="knowledge_top_k"):
        TurnPolicy(knowledge_top_k=-1)
    with pytest.raises(ValueError, match="knowledge_timeout_s"):
        TurnPolicy(knowledge_timeout_s=0)
    with pytest.raises(ValueError, match="memory_recall_limit"):
        TurnPolicy(memory_recall_limit=-1)


def test_cli_parser_and_browser_server_config_agent_flags(tmp_path: Path) -> None:
    from open_voice_agent.cli_parser import build_parser
    from open_voice_agent.transport.config import BrowserServerConfig

    parser = build_parser()
    args = parser.parse_args(
        [
            "browser",
            "--kb-dir",
            str(tmp_path),
            "--memory-db",
            str(tmp_path / "mem.sqlite3"),
            "--mcp-url",
            f"{_SCHEME}127.0.0.1:9001/mcp",
            "--mcp-url",
            f"{_SCHEME}127.0.0.1:9002/mcp",
            "--tool-filler",
            "请稍等",
            "--tool-filler-delay",
            "0.2",
            "--tool-timeout",
            "8.5",
        ]
    )
    assert args.kb_dir == tmp_path
    assert args.memory_db == tmp_path / "mem.sqlite3"
    assert args.mcp_urls == [f"{_SCHEME}127.0.0.1:9001/mcp", f"{_SCHEME}127.0.0.1:9002/mcp"]
    assert args.tool_filler == "请稍等"
    assert args.tool_filler_delay == 0.2
    assert args.tool_timeout == 8.5

    with pytest.raises(ValueError, match="--kb-dir and --kb-url"):
        BrowserServerConfig(kb_dir=tmp_path, kb_url=f"{_SCHEME}127.0.0.1:8080/search")
    with pytest.raises(ValueError, match="tool_filler_delay_s"):
        BrowserServerConfig(tool_filler_delay_s=-0.5)
    with pytest.raises(ValueError, match="tool_timeout_s"):
        BrowserServerConfig(tool_timeout_s=0)


def test_browser_app_health_and_mcp_discovery_real_tcp(tmp_path: Path) -> None:
    aiohttp = pytest.importorskip("aiohttp")
    from aiohttp import web

    from open_voice_agent.demo import DemoEnergyVad, DemoLlmProvider, DemoStreamingAsr, DemoTtsProvider
    from open_voice_agent.transport.browser import create_browser_app

    class _McpHandler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(length).decode("utf-8"))
            req_id = req.get("id", 1)
            result = {
                "tools": [
                    {
                        "name": "get_weather",
                        "description": "查询天气",
                        "inputSchema": {"type": "object", "properties": {"city": {"type": "string"}}},
                    }
                ]
            }
            encoded = json.dumps({"jsonrpc": "2.0", "id": req_id, "result": result}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def log_message(self, format: str, *args: Any) -> None:
            return

    async def _run() -> None:
        mcp_srv, mcp_base = _start_http_server(_McpHandler)
        kb = SqliteKnowledgeBase(":memory:")
        mem = SqliteMemoryStore(tmp_path / "browser_mem.sqlite3")
        runner = None
        try:
            app = create_browser_app(
                model_factory=DemoEnergyVad,
                asr_factory=DemoStreamingAsr,
                llm_provider=DemoLlmProvider(),
                tts_provider=DemoTtsProvider(),
                own_providers=True,
                knowledge=kb,
                memory=mem,
                mcp_urls=(f"{mcp_base}/mcp",),
                turn_policy=TurnPolicy(tool_filler_text="请稍等"),
            )
            runner = web.AppRunner(app)
            await runner.setup()
            site = web.TCPSite(runner, "127.0.0.1", 0)
            await site.start()
            sockets = site._server.sockets
            assert sockets
            port = sockets[0].getsockname()[1]

            async with aiohttp.ClientSession() as client:
                async with client.get(f"{_SCHEME}127.0.0.1:{port}/health") as resp:
                    assert resp.status == 200
                    data = await resp.json()
                    assert data["status"] == "ok"
                    assert data["knowledge"] is True
                    assert data["memory"] is True
                    assert data["tools"] == ["get_weather"]
        finally:
            if runner is not None:
                await runner.cleanup()
            mcp_srv.shutdown()
            mcp_srv.server_close()

    asyncio.run(_run())


def test_mcp_config_and_rpc_error_and_filtering() -> None:
    import json
    from http.server import BaseHTTPRequestHandler, HTTPServer
    from threading import Thread

    from open_voice_agent.mcp import McpHttpToolBridge, McpServerConfig

    with pytest.raises(ValueError, match="url must not be empty"):
        McpServerConfig(url="   ")
    with pytest.raises(ValueError, match="timeout_s must be positive"):
        McpServerConfig(url=f"{_SCHEME}127.0.0.1:9999/mcp", timeout_s=0)

    class _Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(length).decode("utf-8"))
            method = req.get("method")
            if method == "tools/list":
                resp = {
                    "jsonrpc": "2.0",
                    "id": req["id"],
                    "result": {
                        "tools": [
                            "not-a-dict",
                            {"name": "   "},
                            {"name": "skip_me", "description": "filtered"},
                            {"name": "keep_me", "description": "kept", "inputSchema": {"type": "object"}},
                        ]
                    },
                }
            elif req.get("params", {}).get("name") == "fail_tool":
                resp = {"jsonrpc": "2.0", "id": req["id"], "error": {"message": "tool boom"}}
            else:
                resp = {"jsonrpc": "2.0", "id": req["id"], "result": {"ok": True}}
            body = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: Any) -> None:
            return

    srv = HTTPServer(("127.0.0.1", 0), _Handler)
    port = srv.server_address[1]
    t = Thread(target=srv.serve_forever, daemon=True)
    t.start()

    async def _run() -> None:
        bridge = McpHttpToolBridge(
            McpServerConfig(
                url=f"{_SCHEME}127.0.0.1:{port}/mcp",
                api_key="secret",
                allowed_tools=("keep_me",),
            )
        )
        tools = await bridge.discover_tools()
        assert [tool.name for tool in tools] == ["keep_me"]
        assert json.loads(await tools[0].handler({})) == {"ok": True}
        with pytest.raises(RuntimeError, match="tool boom"):
            await bridge.call_tool("fail_tool", {})

    try:
        asyncio.run(_run())
    finally:
        srv.shutdown()
        srv.server_close()


def test_knowledge_base_and_http_retriever_edge_cases(tmp_path: Any) -> None:
    import json
    from http.server import BaseHTTPRequestHandler, HTTPServer
    from threading import Thread

    from open_voice_agent.knowledge import HttpKnowledgeRetriever, SqliteKnowledgeBase

    kb = SqliteKnowledgeBase(":memory:")
    try:
        with pytest.raises(ValueError, match="chunk_id"):
            kb.add_document(chunk_id="   ", title="t", content="c")
        (tmp_path / "ignore.bin").write_text("binary", encoding="utf-8")
        (tmp_path / "empty.md").write_text("   ", encoding="utf-8")
        (tmp_path / "doc.md").write_text("实时语音延迟优化方案", encoding="utf-8")
        assert kb.add_directory(tmp_path, chunk_chars=100) == 1
        assert kb.search_sync("", top_k=3) == ()
        assert kb.search_sync("语音", top_k=0) == ()
        assert kb.search_sync("!!!", top_k=3) == ()
        hits = kb.search_sync("实时语音", top_k=3)
        assert len(hits) == 1 and hits[0].source == "doc.md"
    finally:
        kb.close()

    with pytest.raises(ValueError, match="endpoint_url"):
        HttpKnowledgeRetriever("   ")

    class _KbHandler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            _ = self.rfile.read(int(self.headers.get("Content-Length", "0")))
            body = json.dumps(
                {
                    "results": [
                        "bad",
                        {"content": "   "},
                        {"id": "k1", "title": "指南", "content": "低延迟要点", "score": 0.9},
                    ]
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: Any) -> None:
            return

    srv = HTTPServer(("127.0.0.1", 0), _KbHandler)
    port = srv.server_address[1]
    t = Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        r = HttpKnowledgeRetriever(f"{_SCHEME}127.0.0.1:{port}/search", api_key="k-tok")
        assert asyncio.run(r.retrieve("", top_k=3)) == ()
        chunks = asyncio.run(r.retrieve("低延迟", top_k=3))
        assert len(chunks) == 1 and chunks[0].chunk_id == "k1"
    finally:
        srv.shutdown()
        srv.server_close()


