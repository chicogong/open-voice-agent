"""Zero-dependency Remote MCP (JSON-RPC 2.0 over HTTP) tool bridge for VoiceAgent."""

from __future__ import annotations

import asyncio
import json
import urllib.request
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from open_voice_agent.runtime.providers import ToolDefinition


@dataclass(frozen=True, slots=True)
class McpServerConfig:
    """Connection settings for one remote MCP JSON-RPC HTTP server."""

    url: str
    api_key: str | None = None
    timeout_s: float = 5.0
    tool_prefix: str = ""
    allowed_tools: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.url.strip():
            raise ValueError("MCP server url must not be empty")
        if self.timeout_s <= 0:
            raise ValueError("timeout_s must be positive")


class McpHttpToolBridge:
    """Discover and invoke remote MCP tools as native ``ToolDefinition`` instances."""

    def __init__(self, config: McpServerConfig) -> None:
        self._config = config
        self._request_id = 0

    def _rpc_sync(self, method: str, params: Mapping[str, Any] | None = None) -> dict[str, Any]:
        self._request_id += 1
        body: dict[str, Any] = {
            "jsonrpc": "2.0",
            "id": self._request_id,
            "method": method,
            "params": dict(params or {}),
        }
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        if self._config.api_key:
            headers["Authorization"] = f"Bearer {self._config.api_key}"
        req = urllib.request.Request(
            self._config.url,
            data=json.dumps(body).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self._config.timeout_s) as resp:
            decoded = json.loads(resp.read().decode("utf-8"))
        if not isinstance(decoded, dict):
            raise RuntimeError("Invalid MCP JSON-RPC response")
        if "error" in decoded and decoded["error"] is not None:
            err = decoded["error"]
            msg = err.get("message", str(err)) if isinstance(err, Mapping) else str(err)
            raise RuntimeError(f"MCP error ({method}): {msg}")
        result = decoded.get("result")
        return result if isinstance(result, dict) else {"value": result}

    async def call_tool(self, name: str, arguments: Mapping[str, Any]) -> str:
        """Invoke a remote MCP tool and flatten its content blocks into voice-ready text."""
        result = await asyncio.wait_for(
            asyncio.to_thread(
                self._rpc_sync,
                "tools/call",
                {"name": name, "arguments": dict(arguments)},
            ),
            timeout=self._config.timeout_s,
        )
        content = result.get("content")
        if isinstance(content, list):
            parts = [
                str(block.get("text", "")).strip()
                for block in content
                if isinstance(block, Mapping) and block.get("text")
            ]
            if parts:
                return "\n".join(parts)
        return json.dumps(result, ensure_ascii=False)

    async def discover_tools(self) -> tuple[ToolDefinition, ...]:
        """Fetch ``tools/list`` from the MCP server and return ready-to-use ``ToolDefinition``s."""
        result = await asyncio.wait_for(
            asyncio.to_thread(self._rpc_sync, "tools/list", {}),
            timeout=self._config.timeout_s,
        )
        raw_tools = result.get("tools") or []
        allowed = set(self._config.allowed_tools)
        definitions: list[ToolDefinition] = []
        for entry in raw_tools:
            if not isinstance(entry, Mapping):
                continue
            remote_name = str(entry.get("name") or "").strip()
            if not remote_name:
                continue
            if allowed and remote_name not in allowed:
                continue
            local_name = f"{self._config.tool_prefix}{remote_name}"
            description = str(entry.get("description") or f"MCP tool {remote_name}").strip()
            schema = entry.get("inputSchema") or entry.get("parameters") or {
                "type": "object",
                "properties": {},
            }

            async def _invoke(
                arguments: Mapping[str, Any],
                _remote: str = remote_name,
            ) -> str:
                return await self.call_tool(_remote, arguments)

            definitions.append(
                ToolDefinition(
                    name=local_name,
                    description=description,
                    parameters=dict(schema) if isinstance(schema, Mapping) else {"type": "object", "properties": {}},
                    handler=_invoke,
                )
            )
        return tuple(definitions)
