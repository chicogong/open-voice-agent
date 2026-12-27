"""Local browser microphone transport and VAD diagnostics server."""

from __future__ import annotations

from collections.abc import AsyncIterator, Sequence
from contextlib import suppress
from itertools import count
from pathlib import Path
from typing import Any

from open_voice_agent import __version__
from open_voice_agent.asr.model import (
    AsyncStreamingAsrProvider,
    StreamingAsrFactoryAdapter,
    StreamingAsrProvider,
    ThreadedAsyncAsrAdapter,
)
from open_voice_agent.knowledge import (
    HttpKnowledgeRetriever,
    KnowledgeRetriever,
    SqliteKnowledgeBase,
)
from open_voice_agent.llm import OllamaStreamingLlm, OpenAICompatibleLlm
from open_voice_agent.mcp import McpHttpToolBridge, McpServerConfig
from open_voice_agent.memory import MemoryStore, SqliteMemoryStore
from open_voice_agent.personas import DEFAULT_PERSONA_ID, list_personas
from open_voice_agent.protocol import (
    PROTOCOL_VERSION,
)
from open_voice_agent.runtime.config import (
    TurnPolicy,
)
from open_voice_agent.runtime.latency import TurnLatencyLogger
from open_voice_agent.runtime.provider_lifecycle import ProviderBinding, ProviderLifecycleManager
from open_voice_agent.runtime.providers import (
    LLMProvider,
    ProviderStage,
    StreamingInputTTSProvider,
    ToolDefinition,
    TTSProvider,
)
from open_voice_agent.runtime.smart_turn import SmartTurnEngine
from open_voice_agent.transport.browser_security import (
    ALLOWED_BROWSER_ASSETS,
    BINARY_BROWSER_ASSETS,
    asset_headers,
    browser_asset_etag,
)
from open_voice_agent.transport.browser_security import (
    browser_asset as _browser_asset,
)
from open_voice_agent.transport.browser_security import (
    browser_asset_bytes as _browser_asset_bytes,
)
from open_voice_agent.transport.browser_security import (
    security_headers as _security_headers,
)
from open_voice_agent.transport.browser_vad import (
    LEVEL_REPORT_FRAMES,
    MAX_AUDIO_CHUNK_BYTES,
    AsrFactory,
    BrowserOutput,
    BrowserVadSession,
    Clock,
    ModelFactory,
    SpeechEndAction,
    SpeechFrameAction,
    SpeechStartAction,
    TurnEngineFactory,
)
from open_voice_agent.transport.browser_ws import BrowserWsContext, handle_browser_websocket
from open_voice_agent.transport.config import BrowserServerConfig
from open_voice_agent.vad import SileroVadOnnx, ensure_silero_model
from open_voice_agent.vad.model import VadProbabilityModel
from open_voice_agent.vision import (
    MAX_WS_MESSAGE_BYTES,
)

__all__ = [
    "LEVEL_REPORT_FRAMES",
    "MAX_AUDIO_CHUNK_BYTES",
    "AsrFactory",
    "BrowserOutput",
    "BrowserVadSession",
    "Clock",
    "ModelFactory",
    "SpeechEndAction",
    "SpeechFrameAction",
    "SpeechStartAction",
    "TurnEngineFactory",
    "_browser_asset",
    "_browser_asset_bytes",
    "_security_headers",
    "create_browser_app",
    "run_browser_server",
]


def create_browser_app(
    model_path: Path | None = None,
    asr_model_dir: Path | None = None,
    *,
    enable_asr: bool = False,
    model_factory: ModelFactory | None = None,
    asr_factory: AsrFactory | None = None,
    asr_provider: StreamingAsrProvider | AsyncStreamingAsrProvider | None = None,
    llm_provider: LLMProvider | None = None,
    tts_provider: TTSProvider | StreamingInputTTSProvider | None = None,
    turn_engine_factory: TurnEngineFactory | None = None,
    own_providers: bool = False,
    demo_mode: bool = False,
    knowledge: KnowledgeRetriever | None = None,
    memory: MemoryStore | None = None,
    tools: Sequence[ToolDefinition] = (),
    mcp_urls: Sequence[str] = (),
    turn_policy: TurnPolicy | None = None,
    vad_profile: str = "responsive",
    mode: str = "conversation",
    source_lang: str = "zh-CN",
    target_lang: str = "en-US",
    enable_drc: bool = False,
    latency_log_path: Path | None = None,
) -> Any:
    """Create an aiohttp app without importing aiohttp in base installations."""
    try:
        from aiohttp import web
    except ImportError as error:
        raise RuntimeError("install the 'browser' extra to run the browser demo") from error

    if tts_provider is not None and llm_provider is None:
        raise ValueError("TTS requires an LLM provider in the browser pipeline")

    resolved_asr_provider: StreamingAsrProvider | AsyncStreamingAsrProvider | None = asr_provider
    if resolved_asr_provider is None and asr_factory is not None:
        resolved_asr_provider = StreamingAsrFactoryAdapter(asr_factory)

    resolved_factory = model_factory
    if resolved_factory is None:
        verified_model = ensure_silero_model(model_path)

        def resolved_factory() -> VadProbabilityModel:
            return SileroVadOnnx(verified_model)

    if resolved_asr_provider is None and (enable_asr or asr_model_dir is not None):
        from open_voice_agent.asr.model_store import ensure_x_asr_model
        from open_voice_agent.asr.sherpa import SherpaOnnxRecognizer

        verified_asr_model = ensure_x_asr_model(asr_model_dir)
        asr_recognizer = SherpaOnnxRecognizer.from_model_dir(verified_asr_model)
        resolved_asr_provider = ThreadedAsyncAsrAdapter(asr_recognizer)

    provider_lifecycle = None
    if resolved_asr_provider is not None or llm_provider is not None:
        bindings = []
        if resolved_asr_provider is not None:
            bindings.append(
                ProviderBinding(ProviderStage.ASR, resolved_asr_provider, owned=own_providers)
            )
        if llm_provider is not None:
            bindings.append(ProviderBinding(ProviderStage.LLM, llm_provider, owned=own_providers))
        if tts_provider is not None:
            bindings.append(ProviderBinding(ProviderStage.TTS, tts_provider, owned=own_providers))
        provider_lifecycle = ProviderLifecycleManager(tuple(bindings))
    session_ids = count(1)
    active_tools: list[ToolDefinition] = list(tools)
    resolved_turn_policy = turn_policy or TurnPolicy()

    async def index(_: Any) -> Any:
        page = _browser_asset("index.html").replace(
            'data-demo-mode="false"',
            f'data-demo-mode="{str(demo_mode).lower()}"',
        )
        return web.Response(text=page, content_type="text/html", headers=_security_headers())

    async def asset(request: Any) -> Any:
        name = request.match_info["name"]
        if name not in ALLOWED_BROWSER_ASSETS:
            raise web.HTTPNotFound()
        headers = asset_headers(name)
        if request.headers.get("If-None-Match") == browser_asset_etag(name):
            return web.Response(status=304, headers=headers)
        if name in BINARY_BROWSER_ASSETS:
            return web.Response(
                body=_browser_asset_bytes(name),
                content_type=ALLOWED_BROWSER_ASSETS[name],
                headers=headers,
            )
        return web.Response(
            text=_browser_asset(name),
            content_type=ALLOWED_BROWSER_ASSETS[name],
            headers=headers,
        )

    async def health(_: Any) -> Any:
        payload: dict[str, object] = {
            "status": "ok",
            "version": __version__,
            "browser_protocol_version": PROTOCOL_VERSION,
        }
        if demo_mode:
            payload["mode"] = "mock"
        if knowledge is not None:
            payload["knowledge"] = True
        if memory is not None:
            payload["memory"] = True
        if active_tools:
            payload["tools"] = [t.name for t in active_tools]
        if vad_profile != "responsive":
            payload["vad_profile"] = vad_profile
        if mode == "interpreter":
            payload["session_mode"] = mode
            payload["source_lang"] = source_lang
            payload["target_lang"] = target_lang
        if enable_drc:
            payload["drc"] = True
        if latency_log_path is not None:
            payload["latency_log"] = True
        return web.json_response(payload)

    async def personas(_: Any) -> Any:
        return web.json_response(
            {
                "default": DEFAULT_PERSONA_ID,
                "personas": [persona.as_public_dict() for persona in list_personas()],
            }
        )

    ws_context = BrowserWsContext(
        model_factory=resolved_factory,
        asr_provider=resolved_asr_provider,
        llm_provider=llm_provider,
        tts_provider=tts_provider,
        turn_engine_factory=turn_engine_factory,
        provider_lifecycle=provider_lifecycle,
        knowledge=knowledge,
        memory=memory,
        active_tools=active_tools,
        turn_policy=resolved_turn_policy,
        session_ids=session_ids,
        vad_profile=vad_profile,
        mode=mode,
        source_lang=source_lang,
        target_lang=target_lang,
        latency_logger=TurnLatencyLogger(latency_log_path) if latency_log_path is not None else None,
        enable_drc=enable_drc,
    )

    async def websocket(request: Any) -> Any:
        return await handle_browser_websocket(request, ws_context)

    app = web.Application(client_max_size=MAX_WS_MESSAGE_BYTES)
    if provider_lifecycle is not None:

        async def provider_lifecycle_context(_: Any) -> AsyncIterator[None]:
            await provider_lifecycle.warmup()
            yield
            await provider_lifecycle.aclose()

        app.cleanup_ctx.append(provider_lifecycle_context)
    if mcp_urls or knowledge is not None or memory is not None:

        async def _discover_mcp_tools(mcp_url: str) -> None:
            with suppress(Exception):
                bridge = McpHttpToolBridge(McpServerConfig(url=mcp_url))
                discovered = await bridge.discover_tools()
                existing_names = {t.name for t in active_tools}
                for tool in discovered:
                    if tool.name not in existing_names:
                        active_tools.append(tool)
                        existing_names.add(tool.name)

        async def agent_extensions_context(_: Any) -> AsyncIterator[None]:
            for mcp_url in mcp_urls:
                await _discover_mcp_tools(mcp_url)
            yield
            if own_providers:
                if knowledge is not None and hasattr(knowledge, "aclose"):
                    await knowledge.aclose()
                if memory is not None and hasattr(memory, "aclose"):
                    await memory.aclose()

        app.cleanup_ctx.append(agent_extensions_context)
    app.router.add_get("/", index)
    app.router.add_get("/assets/{name}", asset)
    app.router.add_get("/health", health)
    app.router.add_get("/api/personas", personas)
    app.router.add_get("/ws/vad", websocket)
    return app


def run_browser_server(config: BrowserServerConfig) -> None:
    """Run the local diagnostics server until interrupted."""
    try:
        from aiohttp import web
    except ImportError as error:
        raise RuntimeError("install the 'browser' extra to run the browser demo") from error
    model_factory: ModelFactory | None = None
    asr_factory: AsrFactory | None = None
    asr_provider: StreamingAsrProvider | AsyncStreamingAsrProvider | None = None
    llm_provider: LLMProvider | None = None
    tts_provider: TTSProvider | StreamingInputTTSProvider | None = None
    if config.demo_mode:
        from open_voice_agent.demo import (
            DemoEnergyVad,
            DemoLlmProvider,
            DemoStreamingAsr,
            DemoTtsProvider,
        )

        model_factory = DemoEnergyVad
        asr_factory = DemoStreamingAsr
        llm_provider = DemoLlmProvider()
        tts_provider = DemoTtsProvider()
    else:
        if config.enable_asr and config.asr_provider == "streaming":
            from typing import cast

            from open_voice_agent.asr import (
                StreamingAsrConfig,
                StreamingAsrProtocol,
                WebSocketStreamingAsrProvider,
            )

            assert config.asr_url is not None
            asr_provider = WebSocketStreamingAsrProvider(
                StreamingAsrConfig(
                    url=config.asr_url,
                    protocol=cast(StreamingAsrProtocol, config.asr_protocol),
                    model=config.asr_model,
                    language=config.asr_language,
                    api_key=config.asr_api_key,
                )
            )
        if config.enable_llm:
            if config.llm_provider == "openai":
                llm_provider = OpenAICompatibleLlm.from_env(
                    model=config.llm_model,
                    base_url=config.llm_base_url,
                    api_key=config.llm_api_key,
                )
            else:
                llm_provider = OllamaStreamingLlm(base_url=config.ollama_url, model=config.llm_model)
    if config.enable_tts and not config.demo_mode:
        if llm_provider is None:
            raise ValueError("--tts requires --llm")
        if config.tts_provider == "streaming":
            from typing import cast

            from open_voice_agent.tts import (
                StreamingInputTTSConfig,
                StreamingTtsProtocol,
                WebSocketStreamingTTSProvider,
            )

            assert config.tts_url is not None
            tts_provider = WebSocketStreamingTTSProvider(
                StreamingInputTTSConfig(
                    url=config.tts_url,
                    protocol=cast(StreamingTtsProtocol, config.tts_protocol),
                    sample_rate=config.tts_sample_rate,
                    api_key=config.tts_api_key,
                    voice=config.tts_voice,
                    model=config.tts_model,
                )
            )
        else:
            from open_voice_agent.tts import KokoroStreamingTts, ensure_kokoro_model

            verified_tts_model = ensure_kokoro_model(config.tts_model_dir)
            tts_provider = KokoroStreamingTts.from_model_dir(
                verified_tts_model,
                speaker_id=config.tts_speaker,
                speed=config.tts_speed,
            )
    knowledge: KnowledgeRetriever | None = None
    if config.kb_dir is not None:
        kb = SqliteKnowledgeBase(":memory:")
        kb.add_directory(config.kb_dir)
        knowledge = kb
    elif config.kb_url is not None:
        knowledge = HttpKnowledgeRetriever(config.kb_url, api_key=config.kb_api_key)
    memory: MemoryStore | None = SqliteMemoryStore(config.memory_db) if config.memory_db is not None else None
    turn_policy = TurnPolicy(
        tool_timeout_s=config.tool_timeout_s,
        tool_filler_delay_s=config.tool_filler_delay_s,
        tool_filler_text=config.tool_filler_text,
    )
    web.run_app(
        create_browser_app(
            config.model_path,
            config.asr_model_dir,
            enable_asr=config.enable_asr and not config.demo_mode and asr_provider is None,
            model_factory=model_factory,
            asr_factory=asr_factory,
            asr_provider=asr_provider,
            llm_provider=llm_provider,
            tts_provider=tts_provider,
            turn_engine_factory=SmartTurnEngine if config.smart_turn else None,
            own_providers=True,
            demo_mode=config.demo_mode,
            knowledge=knowledge,
            memory=memory,
            mcp_urls=config.mcp_urls,
            turn_policy=turn_policy,
            vad_profile=config.vad_profile,
            mode=config.mode,
            source_lang=config.source_lang,
            target_lang=config.target_lang,
            enable_drc=config.enable_drc,
            latency_log_path=config.latency_log_path,
        ),
        host=config.host,
        port=config.port,
        print=None,
    )
