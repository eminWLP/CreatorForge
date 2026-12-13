"""Bounded MCP STDIO server exposing CreatorForge inspection & ideation tools."""

from __future__ import annotations

import json
import sys
from typing import Any

from creatorforge.agents.qa_auditor import PolicyQAAuditor
from creatorforge.config import Settings, load_settings
from creatorforge.db.database import Database
from creatorforge.db.repositories import StudioRepository
from creatorforge.gpu.lease_manager import get_gpu_telemetry
from creatorforge.plugins.registry import PluginRegistry

CREATORFORGE_MCP_TOOLS: list[dict[str, Any]] = [
    {"name": "cf_status", "description": "Get CreatorForge GPU telemetry and active plugins."},
    {"name": "cf_list_projects", "description": "List all YouTube channel projects in CreatorForge."},
    {"name": "cf_list_episodes", "description": "List episodes and their Gate 1/2/3 approval states."},
    {"name": "cf_get_qa_report", "description": "Run YPP PolicyQAAuditor on an episode_id."},
    {"name": "cf_search_lessons", "description": "Search FTS5 self-improvement memory lessons."},
]


class CreatorForgeMcpDispatcher:
    """Handles JSON-RPC 2.0 MCP requests without exposing destructive or auto-publish tools."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or load_settings()
        self.db = Database(self.settings.db_path)
        self.db.initialize()
        self.repo = StudioRepository(self.db)
        self.registry = PluginRegistry.build_default()

    def handle_request(self, request: dict[str, Any]) -> dict[str, Any]:
        req_id = request.get("id")
        method = request.get("method", "")

        if method == "initialize":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": "2024-11-05",
                    "serverInfo": {"name": "creatorforge", "version": "0.2.0"},
                    "capabilities": {"tools": {}},
                },
            }

        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": CREATORFORGE_MCP_TOOLS}}

        if method == "tools/call":
            params = request.get("params", {})
            name = params.get("name", "")
            args = params.get("arguments", {})
            try:
                payload = self._dispatch_tool(name, args)
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {"content": [{"type": "text", "text": json.dumps(payload, ensure_ascii=False)}]},
                }
            except (KeyError, ValueError) as exc:
                return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32602, "message": str(exc)}}

        return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": f"Unknown method: {method}"}}

    def _dispatch_tool(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        if name == "cf_status":
            gpu = get_gpu_telemetry()
            return {
                "gpu": {"name": gpu.name, "free_mb": gpu.free_mb, "total_mb": gpu.total_mb},
                "plugins": self.registry.list_domains(),
            }
        if name == "cf_list_projects":
            return {"projects": self.repo.list_projects()}
        if name == "cf_list_episodes":
            pid = args.get("project_id")
            return {"episodes": self.repo.list_episodes(project_id=int(pid) if pid is not None else None)}
        if name == "cf_get_qa_report":
            ep_id = int(args["episode_id"])
            qa = PolicyQAAuditor().audit_episode(self.repo, ep_id)
            return {"passed": qa.passed, "blockers": qa.blockers, "warnings": qa.warnings}
        if name == "cf_search_lessons":
            role = str(args.get("agent_role", "scriptwriter"))
            query = str(args.get("query", ""))
            return {"lessons": self.repo.search_lessons(role, query=query)}
        raise KeyError(f"Unknown tool: {name}")


def main() -> None:
    """Run synchronous STDIO JSON-RPC loop for `creatorforge mcp-serve`."""
    dispatcher = CreatorForgeMcpDispatcher()
    for line in sys.stdin:
        raw = line.strip()
        if not raw:
            continue
        req = json.loads(raw)
        resp = dispatcher.handle_request(req)
        sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
        sys.stdout.flush()
