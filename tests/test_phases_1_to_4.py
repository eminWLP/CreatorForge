import json
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from creatorforge.agents.vision_qa import VisionQAAgent
from creatorforge.api.app import create_app
from creatorforge.bootstrap import build_orchestrator
from creatorforge.config import Settings
from creatorforge.db.database import Database
from creatorforge.db.repositories import StudioRepository
from creatorforge.gpu.lease_manager import VRAMLeaseManager
from creatorforge.logging_config import redact_secrets
from creatorforge.media.integrity import VideoIntegrityChecker
from creatorforge.media.video_gen import LTXVideoComfyAdapter, Wan21ComfyAdapter
from creatorforge.youtube.auth import YouTubeCredentialStore, YouTubeTokens
from creatorforge.youtube.client import YouTubeClient

REGISTRY_YAML = Path(__file__).resolve().parents[1] / "config" / "model_registry.yaml"


def test_bootstrap_and_jobs_api(tmp_path: Path) -> None:
    settings = Settings(db_path=tmp_path / "b.db", registry_path=REGISTRY_YAML, data_dir=tmp_path / "data")
    orch = build_orchestrator(settings, use_nvenc=False)
    assert orch.stock_media is not None
    assert orch.knowledge_bridge is not None

    app = create_app(settings)
    client = TestClient(app)
    resp = client.get("/api/jobs")
    assert resp.status_code == 200
    assert resp.json() == []


def test_jobs_repository_lifecycle(tmp_path: Path) -> None:
    db = Database(tmp_path / "j.db")
    db.initialize()
    repo = StudioRepository(db)
    jid = repo.create_job(episode_id=None, stage="ideation", message="Start")
    repo.update_job(jid, status="running", progress_pct=50, message="Halfway")
    repo.update_job(jid, status="completed", progress_pct=100, message="Done")
    job = repo.get_job(jid)
    assert job["status"] == "completed"
    assert job["progress_pct"] == 100


async def test_youtube_refresh_and_thumbnail(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    vault: dict[tuple[str, str], str] = {}
    monkeypatch.setattr("keyring.set_password", lambda s, u, p: vault.__setitem__((s, u), p))
    monkeypatch.setattr("keyring.get_password", lambda s, u: vault.get((s, u)))

    store = YouTubeCredentialStore()
    store.save("default", YouTubeTokens(access_token="old", refresh_token="ref", client_id="cid", client_secret="sec"))

    def oauth_handler(req: httpx.Request) -> httpx.Response:
        if "oauth2.googleapis.com/token" in str(req.url):
            return httpx.Response(200, json={"access_token": "new_tok"})
        if "thumbnails/set" in str(req.url):
            return httpx.Response(200, json={"items": []})
        return httpx.Response(404)

    transport = httpx.MockTransport(oauth_handler)
    refreshed = await store.refresh_access_token("default", transport=transport)
    assert refreshed.access_token == "new_tok"

    thumb = tmp_path / "thumb.png"
    Image.new("RGB", (1280, 720), color=(0, 0, 0)).save(thumb)
    yt = YouTubeClient(access_token="new_tok", transport=transport)
    assert await yt.set_thumbnail(video_id="vid1", thumbnail_path=thumb) is True


async def test_comfy_i2v_adapters_execute_and_free_vram(tmp_path: Path) -> None:
    freed = 0

    def handler(req: httpx.Request) -> httpx.Response:
        nonlocal freed
        if req.url.path == "/prompt":
            return httpx.Response(200, json={"prompt_id": "v1"})
        if req.url.path == "/history/v1":
            return httpx.Response(200, json={"v1": {"outputs": {"9": {"gifs": [{"filename": "c.mp4"}]}}}})
        if req.url.path == "/view":
            return httpx.Response(200, content=b"mp4data")
        if req.url.path == "/free":
            freed += 1
            return httpx.Response(200, json={})
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)
    lease = VRAMLeaseManager(7800)

    wan = Wan21ComfyAdapter(lease_manager=lease, transport=transport)
    out1 = await wan.generate_clip(prompt="galaxy", output_path=tmp_path / "wan.mp4")
    assert out1 is not None and out1.exists()

    ltx = LTXVideoComfyAdapter(lease_manager=lease, transport=transport)
    out2 = await ltx.generate_clip(prompt="ocean", output_path=tmp_path / "ltx.mp4")
    assert out2 is not None and out2.exists()
    assert freed == 2


async def test_vision_qa_integrity_and_secret_redaction(tmp_path: Path) -> None:
    img = tmp_path / "t.png"
    Image.new("RGB", (1280, 720), color=(20, 20, 30)).save(img)

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        if body.get("keep_alive") == 0:
            return httpx.Response(200, json={"done": True})
        return httpx.Response(
            200,
            json={"response": json.dumps({"score": 8.7, "legible": True, "notes": "High contrast"})},
        )

    qa = await VisionQAAgent(transport=httpx.MockTransport(handler)).score_thumbnail(img)
    assert qa.score == 8.7
    assert qa.legible is True

    checker = VideoIntegrityChecker()
    ok = checker.verify_probe_payload(
        {
            "streams": [
                {"codec_type": "video", "width": 1080, "height": 1920, "duration": "30.0"},
                {"codec_type": "audio", "duration": "30.1"},
            ]
        },
        expected_aspect="9:16",
    )
    assert ok.passed is True

    bad = checker.verify_probe_payload(
        {"streams": [{"codec_type": "video", "width": 640, "height": 480, "duration": "30.0"}]},
        expected_aspect="9:16",
    )
    assert bad.passed is False
    assert len(bad.errors) == 2

    raw = "Authorization: Bearer ya29.abc123XYZ key=AIzaSyDummyKey12345"
    clean = redact_secrets(raw)
    assert "ya29" not in clean
    assert "AIzaSy" not in clean
