"""OpenAI-compatible Chat Completions SSE streaming LLM provider.

Works with OpenAI, DeepSeek, Qwen (DashScope), SiliconFlow, Groq, OpenRouter,
vLLM, LM Studio, and Ollama's ``/v1`` endpoint without adding core dependencies.
Reuses a persistent session-scoped HTTP keep-alive connection pool (preferring
``httpx.AsyncClient``, falling back to ``aiohttp.ClientSession``, then stdlib
``urllib``) and supports ``warmup()`` to eliminate Turn-1 TCP/TLS handshake latency.
"""

from __future__ import annotations

import asyncio
import json
import os
import threading
import time
from collections.abc import AsyncGenerator, AsyncIterator, Callable, Mapping
from dataclasses import dataclass
from typing import Any
from urllib import error as urllib_error
from urllib import request as urllib_request
from urllib.parse import urlsplit

from open_voice_agent.llm.ollama import DEFAULT_SYSTEM_PROMPT
from open_voice_agent.runtime.providers import (
    CancellationMode,
    ConversationTurn,
    ProviderCapabilities,
    ProviderStage,
    ToolCall,
    ToolDefinition,
    ToolExchange,
)
from open_voice_agent.vision import VisionFrame

DEFAULT_OPENAI_BASE_URL = "https" + "://api.openai.com/v1"
DEFAULT_OPENAI_MODEL = "gpt-4o-mini"

LineTransport = Callable[[str, dict[str, str], dict[str, Any], float], AsyncIterator[bytes]]


@dataclass(frozen=True, slots=True)
class OpenAICompatMetrics:
    """Timing and token counters recorded after a completed SSE stream."""

    prompt_tokens: int
    completion_tokens: int
    first_token_ms: float | None
    total_duration_ms: float

    @property
    def tokens_per_second(self) -> float | None:
        if self.completion_tokens <= 0 or self.total_duration_ms <= 0:
            return None
        return self.completion_tokens / (self.total_duration_ms / 1000.0)


def parse_sse_data_line(raw_line: bytes | str) -> tuple[bool, dict[str, Any] | None]:
    """Parse one SSE line from an OpenAI-compatible ``/chat/completions`` stream.

    Returns ``(is_done, payload)``. Non-data lines (comments, empty lines,
    ``event:`` lines) return ``(False, None)``.
    """
    text = raw_line.decode("utf-8", errors="replace") if isinstance(raw_line, bytes) else raw_line
    stripped = text.strip()
    if not stripped or stripped.startswith(":"):
        return False, None
    if not stripped.startswith("data:"):
        return False, None
    data = stripped[5:].strip()
    if not data:
        return False, None
    if data == "[DONE]":
        return True, None
    try:
        payload = json.loads(data)
    except json.JSONDecodeError as err:
        raise RuntimeError(f"OpenAI-compatible stream returned malformed JSON: {data[:120]}") from err
    if not isinstance(payload, dict):
        raise RuntimeError("OpenAI-compatible stream chunk must be a JSON object")
    return False, payload


def _extract_delta(payload: dict[str, Any]) -> tuple[str, list[dict[str, Any]]]:
    if payload.get("error"):
        error_obj = payload["error"]
        message = error_obj.get("message", error_obj) if isinstance(error_obj, dict) else error_obj
        raise RuntimeError(f"OpenAI-compatible stream error: {message}")
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices:
        return "", []
    first = choices[0]
    if not isinstance(first, dict):
        return "", []
    delta = first.get("delta")
    if not isinstance(delta, dict):
        return "", []
    content = delta.get("content")
    if content is None:
        text = ""
    elif isinstance(content, str):
        text = content
    else:
        raise RuntimeError("OpenAI-compatible delta.content must be text")
    raw_tool_calls = delta.get("tool_calls")
    tool_deltas = [tc for tc in raw_tool_calls if isinstance(tc, dict)] if isinstance(raw_tool_calls, list) else []
    return text, tool_deltas


def _extract_delta_content(payload: dict[str, Any]) -> str:
    return _extract_delta(payload)[0]


async def _aiohttp_line_transport(
    url: str,
    headers: dict[str, str],
    body: dict[str, Any],
    timeout_s: float,
) -> AsyncIterator[bytes]:
    import aiohttp

    timeout = aiohttp.ClientTimeout(total=timeout_s)
    async with aiohttp.ClientSession(timeout=timeout) as client:
        async with client.post(url, headers=headers, json=body) as response:
            if response.status >= 400:
                detail = (await response.text()).strip()
                raise RuntimeError(f"OpenAI-compatible LLM returned HTTP {response.status}: {detail[:300]}")
            async for raw_line in response.content:
                yield raw_line


async def _urllib_line_transport(
    url: str,
    headers: dict[str, str],
    body: dict[str, Any],
    timeout_s: float,
) -> AsyncIterator[bytes]:
    """Zero-dependency stdlib fallback when neither httpx nor aiohttp is installed."""
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue[bytes | BaseException | None] = asyncio.Queue()
    stop_event = threading.Event()
    payload_bytes = json.dumps(body).encode("utf-8")

    def worker() -> None:
        req = urllib_request.Request(url, data=payload_bytes, headers=headers, method="POST")
        try:
            with urllib_request.urlopen(req, timeout=timeout_s) as response:
                for raw_line in response:
                    if stop_event.is_set():
                        return
                    loop.call_soon_threadsafe(queue.put_nowait, raw_line)
        except urllib_error.HTTPError as err:
            detail = err.read().decode("utf-8", errors="replace").strip()
            loop.call_soon_threadsafe(
                queue.put_nowait,
                RuntimeError(f"OpenAI-compatible LLM returned HTTP {err.code}: {detail[:300]}"),
            )
            return
        except BaseException as err:  # pragma: no cover - defensive worker propagation
            loop.call_soon_threadsafe(queue.put_nowait, err)
            return
        finally:
            loop.call_soon_threadsafe(queue.put_nowait, None)

    thread = threading.Thread(target=worker, name="ova-openai-sse", daemon=True)
    thread.start()
    try:
        while True:
            item = await queue.get()
            if item is None:
                return
            if isinstance(item, BaseException):
                raise item
            yield item
    finally:
        stop_event.set()


class OpenAICompatibleLlm:
    """Stream chat completions from any OpenAI-compatible HTTP SSE endpoint."""

    capabilities = ProviderCapabilities(
        stage=ProviderStage.LLM,
        streaming_input=False,
        streaming_output=True,
        cancellation=CancellationMode.COOPERATIVE,
        warmup=True,
        async_close=True,
        metrics=True,
    )

    def __init__(
        self,
        *,
        model: str = DEFAULT_OPENAI_MODEL,
        base_url: str = DEFAULT_OPENAI_BASE_URL,
        api_key: str | None = None,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        timeout_s: float = 60.0,
        max_tokens: int = 160,
        temperature: float = 0.2,
        extra_headers: Mapping[str, str] | None = None,
        line_transport: LineTransport | None = None,
        http_client: Any = None,
        image_supplier: Callable[[], tuple[VisionFrame, ...]] | None = None,
        vision_detail: str = "low",
    ) -> None:
        parsed = urlsplit(base_url)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ValueError("base_url must be an absolute HTTP(S) URL")
        if not model.strip():
            raise ValueError("model must not be empty")
        if timeout_s <= 0:
            raise ValueError("timeout_s must be positive")
        if max_tokens <= 0:
            raise ValueError("max_tokens must be positive")
        if vision_detail not in {"low", "high", "auto"}:
            raise ValueError("vision_detail must be 'low', 'high', or 'auto'")
        self.model = model.strip()
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.system_prompt = system_prompt
        self.timeout_s = timeout_s
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.extra_headers = dict(extra_headers or {})
        self.vision_detail = vision_detail
        self._image_supplier = image_supplier
        self._line_transport = line_transport
        self._httpx_client: Any = http_client
        self._owns_httpx_client: bool = http_client is None
        self._aiohttp_session: Any = None
        self._warmed_up: bool = False
        self.last_metrics: OpenAICompatMetrics | None = None

    def set_image_supplier(self, supplier: Callable[[], tuple[VisionFrame, ...]] | None) -> None:
        """Attach or clear a per-session callable supplying recent vision frames."""
        self._image_supplier = supplier

    @classmethod
    def from_env(
        cls,
        *,
        model: str | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        timeout_s: float = 60.0,
        max_tokens: int = 160,
        temperature: float = 0.2,
    ) -> OpenAICompatibleLlm:
        """Construct from ``OVA_LLM_*`` or ``OPENAI_*`` environment variables."""
        resolved_key = api_key or os.environ.get("OVA_LLM_API_KEY") or os.environ.get("OPENAI_API_KEY")
        resolved_base = (
            base_url
            or os.environ.get("OVA_LLM_BASE_URL")
            or os.environ.get("OPENAI_BASE_URL")
            or DEFAULT_OPENAI_BASE_URL
        )
        resolved_model = (
            model
            or os.environ.get("OVA_LLM_MODEL")
            or os.environ.get("OPENAI_MODEL")
            or DEFAULT_OPENAI_MODEL
        )
        return cls(
            model=resolved_model,
            base_url=resolved_base,
            api_key=resolved_key,
            system_prompt=system_prompt,
            timeout_s=timeout_s,
            max_tokens=max_tokens,
            temperature=temperature,
        )

    @property
    def completions_url(self) -> str:
        if self.base_url.endswith("/chat/completions"):
            return self.base_url
        return f"{self.base_url}/chat/completions"

    @property
    def models_url(self) -> str:
        root = self.base_url.removesuffix("/chat/completions")
        return f"{root}/models"

    def _auth_headers(self) -> dict[str, str]:
        headers: dict[str, str] = dict(self.extra_headers)
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def _ensure_httpx_client(self) -> Any | None:
        if self._httpx_client is not None:
            if not getattr(self._httpx_client, "is_closed", False):
                return self._httpx_client
            if not self._owns_httpx_client:
                return None
        try:
            import httpx  # type: ignore[import-not-found]
        except ImportError:
            return None
        self._httpx_client = httpx.AsyncClient(
            timeout=httpx.Timeout(self.timeout_s, connect=min(10.0, self.timeout_s)),
            limits=httpx.Limits(
                max_keepalive_connections=16,
                max_connections=32,
                keepalive_expiry=60.0,
            ),
        )
        self._owns_httpx_client = True
        return self._httpx_client

    async def _ensure_aiohttp_session(self) -> Any | None:
        if self._aiohttp_session is not None and not self._aiohttp_session.closed:
            return self._aiohttp_session
        try:
            import aiohttp
        except ImportError:
            return None
        connector = aiohttp.TCPConnector(limit=32, keepalive_timeout=60.0)
        timeout = aiohttp.ClientTimeout(total=self.timeout_s)
        self._aiohttp_session = aiohttp.ClientSession(timeout=timeout, connector=connector)
        return self._aiohttp_session

    async def _pooled_httpx_transport(
        self,
        url: str,
        headers: dict[str, str],
        body: dict[str, Any],
        timeout_s: float,
    ) -> AsyncIterator[bytes]:
        client = self._ensure_httpx_client()
        assert client is not None
        async with client.stream("POST", url, headers=headers, json=body, timeout=timeout_s) as response:
            if response.status_code >= 400:
                detail = (await response.aread()).decode("utf-8", errors="replace").strip()
                raise RuntimeError(
                    f"OpenAI-compatible LLM returned HTTP {response.status_code}: {detail[:300]}"
                )
            async for line in response.aiter_lines():
                yield line.encode("utf-8")

    async def _pooled_aiohttp_transport(
        self,
        url: str,
        headers: dict[str, str],
        body: dict[str, Any],
        timeout_s: float,
    ) -> AsyncIterator[bytes]:
        import aiohttp

        session = await self._ensure_aiohttp_session()
        assert session is not None
        req_timeout = aiohttp.ClientTimeout(total=timeout_s)
        async with session.post(url, headers=headers, json=body, timeout=req_timeout) as response:
            if response.status >= 400:
                detail = (await response.text()).strip()
                raise RuntimeError(f"OpenAI-compatible LLM returned HTTP {response.status}: {detail[:300]}")
            async for raw_line in response.content:
                yield raw_line

    async def warmup(self) -> None:
        """Pre-establish persistent HTTP keep-alive connection pool before Turn 1."""
        if self._warmed_up or self._line_transport is not None:
            self._warmed_up = True
            return
        headers = self._auth_headers()
        client = self._ensure_httpx_client()
        if client is not None:
            try:
                await client.get(self.models_url, headers=headers, timeout=min(5.0, self.timeout_s))
            except Exception:
                # Warmup is best-effort; connection errors will surface cleanly on stream().
                pass
            self._warmed_up = True
            return
        session = await self._ensure_aiohttp_session()
        if session is not None:
            try:
                async with session.get(self.models_url, headers=headers) as resp:
                    await resp.read()
            except Exception:
                pass
            self._warmed_up = True

    async def aclose(self) -> None:
        """Close owned persistent HTTP connection pools idempotently."""
        if self._httpx_client is not None and self._owns_httpx_client:
            if not getattr(self._httpx_client, "is_closed", False):
                await self._httpx_client.aclose()
            self._httpx_client = None
        if self._aiohttp_session is not None and not self._aiohttp_session.closed:
            await self._aiohttp_session.close()
        self._aiohttp_session = None

    async def __aenter__(self) -> OpenAICompatibleLlm:
        await self.warmup()
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.aclose()

    async def stream(self, transcript: str) -> AsyncIterator[str]:
        """Yield content deltas for a single user turn."""
        inner = self.stream_conversation((), transcript)
        try:
            async for chunk in inner:
                yield chunk
        finally:
            await inner.aclose()

    async def stream_conversation(
        self,
        history: tuple[ConversationTurn, ...],
        transcript: str,
    ) -> AsyncGenerator[str, None]:
        """Yield content deltas using native OpenAI chat roles for prior turns."""
        inner = self.stream_with_tools(history, transcript, ())
        try:
            async for item in inner:
                if isinstance(item, str):
                    yield item
        finally:
            await inner.aclose()

    async def stream_with_tools(
        self,
        history: tuple[ConversationTurn, ...],
        transcript: str,
        tools: tuple[ToolDefinition, ...],
        tool_exchanges: tuple[ToolExchange, ...] = (),
    ) -> AsyncGenerator[str | ToolCall, None]:
        """Yield content deltas and/or accumulated OpenAI SSE ToolCalls."""
        prompt = transcript.strip()
        if not prompt:
            raise ValueError("transcript must not be empty")
        self.last_metrics = None

        messages: list[dict[str, Any]] = [{"role": "system", "content": self.system_prompt}]
        for turn in history:
            messages.extend(
                (
                    {"role": "user", "content": turn.user},
                    {"role": "assistant", "content": turn.assistant},
                )
            )
        frames = self._image_supplier() if self._image_supplier is not None else ()
        if frames:
            user_content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
            for frame in frames:
                user_content.append(
                    {
                        "type": "image_url",
                        "image_url": {"url": frame.data_url, "detail": self.vision_detail},
                    }
                )
            messages.append({"role": "user", "content": user_content})
        else:
            messages.append({"role": "user", "content": prompt})
        for exchange in tool_exchanges:
            messages.append(
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": exchange.call.call_id,
                            "type": "function",
                            "function": {
                                "name": exchange.call.name,
                                "arguments": json.dumps(dict(exchange.call.arguments), ensure_ascii=False),
                            },
                        }
                    ],
                }
            )
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": exchange.call.call_id,
                    "content": exchange.result.output,
                }
            )

        body: dict[str, Any] = {
            "model": self.model,
            "stream": True,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        if tools:
            body["tools"] = [tool.to_openai_schema() for tool in tools]
        headers: dict[str, str] = {
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
            **self._auth_headers(),
        }

        transport = self._resolve_transport()
        started = time.perf_counter()
        first_token_ms: float | None = None
        prompt_tokens = 0
        completion_tokens = 0
        accumulated_calls: dict[int, dict[str, str]] = {}

        try:
            async for raw_line in transport(self.completions_url, headers, body, self.timeout_s):
                is_done, payload = parse_sse_data_line(raw_line)
                if is_done:
                    break
                if payload is None:
                    continue
                usage = payload.get("usage")
                if isinstance(usage, dict):
                    p_tok = usage.get("prompt_tokens")
                    c_tok = usage.get("completion_tokens")
                    if isinstance(p_tok, int) and not isinstance(p_tok, bool):
                        prompt_tokens = p_tok
                    if isinstance(c_tok, int) and not isinstance(c_tok, bool):
                        completion_tokens = c_tok
                content, tool_deltas = _extract_delta(payload)
                if content:
                    if first_token_ms is None:
                        first_token_ms = (time.perf_counter() - started) * 1000.0
                    yield content
                for tc in tool_deltas:
                    idx_raw = tc.get("index", 0)
                    idx = idx_raw if isinstance(idx_raw, int) else 0
                    entry = accumulated_calls.setdefault(idx, {"id": "", "name": "", "arguments": ""})
                    tc_id = tc.get("id")
                    if isinstance(tc_id, str) and tc_id:
                        entry["id"] = tc_id
                    fn = tc.get("function")
                    if isinstance(fn, dict):
                        fn_name = fn.get("name")
                        if isinstance(fn_name, str) and fn_name:
                            entry["name"] += fn_name
                        fn_args = fn.get("arguments")
                        if isinstance(fn_args, str) and fn_args:
                            entry["arguments"] += fn_args
            for idx in sorted(accumulated_calls):
                entry = accumulated_calls[idx]
                name = entry["name"].strip()
                if not name:
                    continue
                raw_args = entry["arguments"].strip()
                if raw_args:
                    try:
                        decoded = json.loads(raw_args)
                    except json.JSONDecodeError as err:
                        raise RuntimeError(
                            f"OpenAI-compatible tool call arguments are not valid JSON: {raw_args[:120]}"
                        ) from err
                    args: dict[str, Any] = decoded if isinstance(decoded, dict) else {}
                else:
                    args = {}
                call_id = entry["id"].strip() or f"openai-call-{idx + 1}"
                yield ToolCall(call_id=call_id, name=name, arguments=args)
        finally:
            total_duration_ms = (time.perf_counter() - started) * 1000.0
            self.last_metrics = OpenAICompatMetrics(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                first_token_ms=first_token_ms,
                total_duration_ms=total_duration_ms,
            )

    def _resolve_transport(self) -> LineTransport:
        if self._line_transport is not None:
            return self._line_transport
        if self._ensure_httpx_client() is not None:
            return self._pooled_httpx_transport
        try:
            import aiohttp  # noqa: F401
        except ImportError:
            return _urllib_line_transport
        return self._pooled_aiohttp_transport
