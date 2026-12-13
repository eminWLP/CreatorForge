from pathlib import Path

from fastapi.testclient import TestClient

from creatorforge.api.app import create_app
from creatorforge.config import Settings
from creatorforge.gpu.lease_manager import VRAMLeaseManager
from creatorforge.plugins.registry import PluginRegistry

PLUGINS_YAML = Path(__file__).resolve().parents[1] / "config" / "plugins.yaml"
REGISTRY_YAML = Path(__file__).resolve().parents[1] / "config" / "model_registry.yaml"


def test_plugin_registry_swaps_adapters_dynamically() -> None:
    reg = PluginRegistry.build_default(PLUGINS_YAML)
    domains = reg.list_domains()
    assert "tts" in domains
    assert "video_gen" in domains
    assert "knowledge_bridge" in domains

    assert reg.resolve("tts").__name__ == "Qwen3TTSBackend"
    assert reg.resolve("tts", "piper").__name__ == "PiperCLIBackend"

    class CustomTTS:
        pass

    reg.register("tts", "custom_tts", CustomTTS)
    assert reg.resolve("tts", "custom_tts") is CustomTTS


async def test_video_gen_adapters_use_vram_lease(tmp_path: Path) -> None:
    import httpx

    def comfy_handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/prompt":
            return httpx.Response(200, json={"prompt_id": "v1"})
        if req.url.path == "/history/v1":
            return httpx.Response(200, json={"v1": {"outputs": {"9": {"gifs": [{"filename": "c.mp4"}]}}}})
        if req.url.path == "/view":
            return httpx.Response(200, content=b"mp4")
        return httpx.Response(200, json={})

    reg = PluginRegistry.build_default(PLUGINS_YAML)
    lease = VRAMLeaseManager(7800)

    null_vid = reg.instantiate("video_gen", "null_video")
    assert await null_vid.generate_clip(prompt="space", output_path=tmp_path / "a.mp4") is None

    wan = reg.instantiate(
        "video_gen", "wan21", lease_manager=lease, transport=httpx.MockTransport(comfy_handler)
    )
    out = await wan.generate_clip(prompt="space", output_path=tmp_path / "wan.mp4")
    assert out == tmp_path / "wan.mp4"


def test_api_plugins_endpoint(tmp_path: Path) -> None:
    app = create_app(Settings(db_path=tmp_path / "p.db", registry_path=REGISTRY_YAML))
    client = TestClient(app)
    resp = client.get("/api/plugins")
    assert resp.status_code == 200
    data = resp.json()
    assert data["active"]["knowledge_bridge"] == "lab_bridge"
    assert "wan21" in data["available"]["video_gen"]
