"""MCP STDIO client connecting CreatorForge to LocalAgentBridge (lab mcp-serve)."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable, Callable
from typing import Any

StdioTransport = Callable[[dict[str, Any]], Awaitable[dict[str, Any]]]


class LABMcpError(RuntimeError):
    """Raised when LocalAgentBridge returns an MCP error or is unreachable."""


class LABMcpClient:
    """Queries LocalAgentBridge tools over JSON-RPC 2.0 STDIO (implements KnowledgeBridgePort)."""

    def __init__(
        self,
        *,
        command: str = "lab",
        args: list[str] | None = None,
        transport: StdioTransport | None = None,
        timeout_sec: float = 30.0,
    ) -> None:
        self.command = command
        self.args = args if args is not None else ["mcp-serve"]
        self._transport = transport
        self.timeout_sec = timeout_sec

    async def call_tool(self, tool_name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        """Invoke a canonical LAB MCP tool and return its decoded JSON payload."""
        request = {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": tool_name, "arguments": arguments or {}},
        }
        if self._transport is not None:
            response = await self._transport(request)
        else:
            response = await self._call_subprocess(request)

        if "error" in response:
            raise LABMcpError(f"LAB MCP error ({tool_name}): {response['error']}")

        result = response.get("result", {})
        if isinstance(result, dict) and "content" in result:
            for item in result["content"]:
                if item.get("type") == "text":
                    return dict(json.loads(item["text"]))
        return dict(result)

    async def _call_subprocess(self, request: dict[str, Any]) -> dict[str, Any]:
        proc = await asyncio.create_subprocess_exec(
            self.command,
            *self.args,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        init_req = {"jsonrpc": "2.0", "id": 0, "method": "initialize", "params": {}}
        payload = (json.dumps(init_req) + "\n" + json.dumps(request) + "\n").encode("utf-8")
        stdout, stderr = await asyncio.wait_for(proc.communicate(input=payload), timeout=self.timeout_sec)
        lines = [line.strip() for line in stdout.decode("utf-8", errors="replace").splitlines() if line.strip()]
        if not lines:
            raise LABMcpError(f"LAB mcp-serve produced no output: {stderr.decode('utf-8', errors='replace')}")
        return dict(json.loads(lines[-1]))

    async def get_system_status(self) -> dict[str, Any]:
        """Query LAB's live RAM/VRAM and Ollama availability snapshot."""
        return await self.call_tool("lab_system_status")

    async def query_second_brain(self, vault_id: str, prompt: str, model: str = "qwen3:8b") -> dict[str, Any]:
        """Delegate a Graph-RAG question to an Obsidian vault registered in LAB."""
        return await self.call_tool(
            "lab_delegate_task",
            {"workspace_id": vault_id, "prompt": prompt, "model": model},
        )

    async def analyze_studio_logs(self, log_path: str) -> dict[str, Any]:
        """Run LAB's secret-redacted log clustering on CreatorForge logs."""
        return await self.call_tool("lab_analyze_logs", {"log_path": log_path})
