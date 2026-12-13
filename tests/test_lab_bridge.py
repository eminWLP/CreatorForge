import json
import tomllib
from pathlib import Path
from typing import Any

from creatorforge.bridge.lab_client import LABMcpClient
from creatorforge.config import Settings
from creatorforge.mcp.server import CreatorForgeMcpDispatcher

PLUGIN_TOML = Path(__file__).resolve().parents[1] / "plugin.toml"


def test_plugin_toml_matches_lab_manifest_schema() -> None:
    data = tomllib.loads(PLUGIN_TOML.read_text(encoding="utf-8"))
    assert data["name"] == "creatorforge"
    assert data["version"] == "0.2.0"
    assert "mcp:call" in data["requested_permissions"]
    assert data["entrypoint"] == "creatorforge.mcp.server:main"


async def test_lab_mcp_client_roundtrip() -> None:
    seen: list[str] = []

    async def mock_transport(req: dict[str, Any]) -> dict[str, Any]:
        tool = req["params"]["name"]
        seen.append(tool)
        if tool == "lab_system_status":
            payload = {"ram_free_mb": 21000, "vram_free_mb": 6500, "default_provider": "ollama"}
        elif tool == "lab_delegate_task":
            payload = {"answer": "Obsidian Second Brain: Kuantum notları bulundu."}
        else:
            payload = {"clusters": [], "redacted": True}
        return {"jsonrpc": "2.0", "id": req["id"], "result": {"content": [{"type": "text", "text": json.dumps(payload)}]}}

    client = LABMcpClient(transport=mock_transport)
    status = await client.get_system_status()
    assert status["vram_free_mb"] == 6500

    brain = await client.query_second_brain("second_brain", "Kuantum notlarımı özetle")
    assert "Obsidian" in brain["answer"]

    logs = await client.analyze_studio_logs("data/creatorforge.log")
    assert logs["redacted"] is True
    assert seen == ["lab_system_status", "lab_delegate_task", "lab_analyze_logs"]


def test_creatorforge_mcp_dispatcher(tmp_path: Path) -> None:
    dispatcher = CreatorForgeMcpDispatcher(
        Settings(
            db_path=tmp_path / "mcp.db",
            registry_path=Path(__file__).resolve().parents[1] / "config" / "model_registry.yaml",
        )
    )
    init_resp = dispatcher.handle_request({"jsonrpc": "2.0", "id": 1, "method": "initialize"})
    assert init_resp["result"]["serverInfo"]["name"] == "creatorforge"

    tools_resp = dispatcher.handle_request({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    names = [t["name"] for t in tools_resp["result"]["tools"]]
    assert "cf_status" in names
    assert "cf_get_qa_report" in names

    pid = dispatcher.repo.create_project("Kanal", "Bilim")
    ep_id = dispatcher.repo.create_episode(pid, "Test Ep")

    qa_resp = dispatcher.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {"name": "cf_get_qa_report", "arguments": {"episode_id": ep_id}},
        }
    )
    qa_data = json.loads(qa_resp["result"]["content"][0]["text"])
    assert qa_data["passed"] is False
