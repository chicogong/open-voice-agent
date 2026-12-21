"""Ollama's local NDJSON chat stream as an LLM provider."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit

from open_voice_agent.runtime.providers import (
    CancellationMode,
    ConversationTurn,
    ProviderCapabilities,
    ProviderStage,
    ToolCall,
    ToolDefinition,
    ToolExchange,
)

DEFAULT_SYSTEM_PROMPT = (
    "你是一个低延迟语音助手。直接给出最终答案，纯口语表达，不使用 Markdown 或列表；"
    "除非用户明确要求详细展开，否则严格控制在 2 句话、60 字以内。"
)


@dataclass(frozen=True, slots=True)
class LlmMetrics:
    """Timing counters returned by Ollama after a completed generation."""

    prompt_tokens: int
    completion_tokens: int
    load_duration_ms: float
    prompt_duration_ms: float
    generation_duration_ms: float

    @property
    def tokens_per_second(self) -> float | None:
        seconds = self.generation_duration_ms / 1000
        return self.completion_tokens / seconds if seconds > 0 else None


class OllamaStreamingLlm:
    """Stream final-answer text from a local Ollama server."""

    capabilities = ProviderCapabilities(
        stage=ProviderStage.LLM,
        streaming_input=False,
        streaming_output=True,
        cancellation=CancellationMode.COOPERATIVE,
        warmup=True,
        metrics=True,
    )

    def __init__(
        self,
        *,
        model: str = "qwen3:4b-instruct",
        base_url: str = "http://127.0.0.1:11434",
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        timeout_s: float = 60.0,
        max_tokens: int = 110,
    ) -> None:
        parsed = urlsplit(base_url)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ValueError("base_url must be an absolute HTTP(S) URL")
        if timeout_s <= 0:
            raise ValueError("timeout_s must be positive")
        if max_tokens <= 0:
            raise ValueError("max_tokens must be positive")
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.system_prompt = system_prompt
        self.timeout_s = timeout_s
        self.max_tokens = max_tokens
        self.last_metrics: LlmMetrics | None = None

    async def warmup(self) -> None:
        """Load the model before the first user turn and keep it resident."""
        try:
            import aiohttp
        except ImportError as error:
            raise RuntimeError("install the 'llm' extra to use the Ollama adapter") from error

        body = {
            "model": self.model,
            "stream": False,
            "keep_alive": "10m",
            "messages": [{"role": "user", "content": "你好"}],
            "options": {"temperature": 0, "num_predict": 1},
        }
        timeout = aiohttp.ClientTimeout(total=self.timeout_s)
        async with aiohttp.ClientSession(timeout=timeout) as client:
            async with client.post(f"{self.base_url}/api/chat", json=body) as response:
                detail = await response.text()
                if response.status >= 400:
                    raise RuntimeError(f"Ollama warmup returned HTTP {response.status}: {detail[:300]}")
                try:
                    payload = json.loads(detail)
                except json.JSONDecodeError as error:
                    raise RuntimeError("Ollama warmup returned malformed JSON") from error
                if not isinstance(payload, dict) or payload.get("done") is not True:
                    raise RuntimeError("Ollama warmup did not complete")

    async def stream(self, transcript: str) -> AsyncIterator[str]:
        """Yield content chunks; closing the iterator closes the HTTP response."""
        async for chunk in self.stream_conversation((), transcript):
            yield chunk

    async def stream_conversation(
        self,
        history: tuple[ConversationTurn, ...],
        transcript: str,
    ) -> AsyncIterator[str]:
        """Yield content using native Ollama chat roles for prior completed turns."""
        async for item in self.stream_with_tools(history, transcript, ()):
            if isinstance(item, str):
                yield item

    async def stream_with_tools(
        self,
        history: tuple[ConversationTurn, ...],
        transcript: str,
        tools: tuple[ToolDefinition, ...],
        tool_exchanges: tuple[ToolExchange, ...] = (),
    ) -> AsyncIterator[str | ToolCall]:
        """Yield streamed text deltas and/or structured ToolCalls from Ollama /api/chat."""
        try:
            import aiohttp
        except ImportError as error:
            raise RuntimeError("install the 'llm' extra to use the Ollama adapter") from error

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
        messages.append({"role": "user", "content": prompt})
        for exchange in tool_exchanges:
            messages.append(
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "function": {
                                "name": exchange.call.name,
                                "arguments": dict(exchange.call.arguments),
                            }
                        }
                    ],
                }
            )
            messages.append({"role": "tool", "content": exchange.result.output})
        body: dict[str, Any] = {
            "model": self.model,
            "stream": True,
            "messages": messages,
            "options": {"temperature": 0.2, "num_predict": self.max_tokens},
        }
        if tools:
            body["tools"] = [tool.to_openai_schema() for tool in tools]
        timeout = aiohttp.ClientTimeout(total=self.timeout_s)
        call_counter = 0
        async with aiohttp.ClientSession(timeout=timeout) as client:
            async with client.post(f"{self.base_url}/api/chat", json=body) as response:
                if response.status >= 400:
                    detail = (await response.text()).strip()
                    raise RuntimeError(f"Ollama returned HTTP {response.status}: {detail[:300]}")
                async for raw_line in response.content:
                    if not raw_line.strip():
                        continue
                    payload = self._decode_line(raw_line)
                    if payload.get("error"):
                        raise RuntimeError(f"Ollama stream error: {payload['error']}")
                    message = payload.get("message")
                    if not isinstance(message, dict):
                        raise RuntimeError("Ollama stream chunk is missing message")
                    content = message.get("content", "")
                    if content is None:
                        content = ""
                    if not isinstance(content, str):
                        raise RuntimeError("Ollama stream message content must be text")
                    if content:
                        yield content
                    for tool_call in self._parse_tool_calls(message, start_index=call_counter):
                        call_counter += 1
                        yield tool_call
                    if payload.get("done") is True:
                        self.last_metrics = self._metrics(payload)
                        return
        raise RuntimeError("Ollama stream ended without a final chunk")

    @staticmethod
    def _parse_tool_calls(message: dict[str, Any], *, start_index: int = 0) -> list[ToolCall]:
        raw_calls = message.get("tool_calls")
        if not isinstance(raw_calls, list) or not raw_calls:
            return []
        parsed: list[ToolCall] = []
        for offset, item in enumerate(raw_calls):
            if not isinstance(item, dict):
                continue
            function = item.get("function")
            if not isinstance(function, dict):
                continue
            name = function.get("name")
            if not isinstance(name, str) or not name.strip():
                continue
            raw_args = function.get("arguments", {})
            if isinstance(raw_args, str):
                try:
                    decoded = json.loads(raw_args)
                except json.JSONDecodeError as err:
                    raise RuntimeError(f"Ollama tool call arguments are not valid JSON: {raw_args[:120]}") from err
                args: dict[str, Any] = decoded if isinstance(decoded, dict) else {}
            elif isinstance(raw_args, dict):
                args = raw_args
            else:
                args = {}
            raw_id = item.get("id")
            call_id = (
                raw_id
                if isinstance(raw_id, str) and raw_id.strip()
                else f"ollama-call-{start_index + offset + 1}"
            )
            parsed.append(ToolCall(call_id=call_id, name=name.strip(), arguments=args))
        return parsed

    @staticmethod
    def _decode_line(raw_line: bytes) -> dict[str, Any]:
        try:
            value = json.loads(raw_line)
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise RuntimeError("Ollama returned malformed NDJSON") from error
        if not isinstance(value, dict):
            raise RuntimeError("Ollama stream chunk must be a JSON object")
        return value

    @staticmethod
    def _metrics(payload: dict[str, Any]) -> LlmMetrics:
        def integer(name: str) -> int:
            value = payload.get(name, 0)
            return value if isinstance(value, int) and not isinstance(value, bool) else 0

        return LlmMetrics(
            prompt_tokens=integer("prompt_eval_count"),
            completion_tokens=integer("eval_count"),
            load_duration_ms=integer("load_duration") / 1_000_000,
            prompt_duration_ms=integer("prompt_eval_duration") / 1_000_000,
            generation_duration_ms=integer("eval_duration") / 1_000_000,
        )
