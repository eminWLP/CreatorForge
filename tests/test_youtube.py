import json
from pathlib import Path

import httpx
import pytest

from creatorforge.db.database import Database
from creatorforge.db.repositories import StudioRepository
from creatorforge.youtube.auth import YouTubeCredentialStore, YouTubeTokens
from creatorforge.youtube.client import PublishGateError, YouTubeClient


def test_youtube_keyring_store(monkeypatch: pytest.MonkeyPatch) -> None:
    vault: dict[tuple[str, str], str] = {}
    monkeypatch.setattr("keyring.set_password", lambda s, u, p: vault.__setitem__((s, u), p))
    monkeypatch.setattr("keyring.get_password", lambda s, u: vault.get((s, u)))
    monkeypatch.setattr("keyring.delete_password", lambda s, u: vault.pop((s, u), None))

    store = YouTubeCredentialStore()
    store.save("main", YouTubeTokens(access_token="acc", refresh_token="ref"))
    loaded = store.load("main")
    assert loaded is not None
    assert loaded.refresh_token == "ref"
    store.delete("main")
    assert store.load("main") is None


async def test_youtube_upload_gate_and_analytics(tmp_path: Path) -> None:
    db = Database(tmp_path / "yt.db")
    db.initialize()
    repo = StudioRepository(db)
    pid = repo.create_project("Bilim", "Bilim")
    ep_id = repo.create_episode(pid, "Uzay", fmt="short", contains_synthetic_media=True)
    repo.register_asset(
        episode_id=ep_id,
        asset_type="image",
        file_path="img.png",
        source_provider="openverse",
        license_type="CC-BY-4.0",
        commercial_safe=True,
        attribution_text="Photo by ESA (CC BY 4.0)",
    )
    video_file = tmp_path / "out.mp4"
    video_file.write_bytes(b"mp4bytes")

    yt = YouTubeClient(access_token="tok")
    with pytest.raises(PublishGateError):
        await yt.upload_video(
            repo=repo, episode_id=ep_id, video_path=video_file, title="Uzay", description="Desc", tags=["uzay"]
        )

    repo.approve_gate(ep_id, "publish")

    def handler(request: httpx.Request) -> httpx.Response:
        if "upload/youtube/v3/videos" in str(request.url):
            raw = request.content.decode("utf-8", errors="ignore")
            assert '"privacyStatus": "private"' in raw
            assert '"containsSyntheticMedia": true' in raw
            assert "Photo by ESA (CC BY 4.0)" in raw
            return httpx.Response(200, json={"id": "yt_123"})
        if "youtubeanalytics.googleapis.com" in str(request.url):
            return httpx.Response(200, json={"rows": [[1500, 420.5, 38.2, 74.0]]})
        return httpx.Response(404)

    yt_mock = YouTubeClient(access_token="tok", transport=httpx.MockTransport(handler))
    vid = await yt_mock.upload_video(
        repo=repo, episode_id=ep_id, video_path=video_file, title="Uzay", description="Desc", tags=["uzay"]
    )
    assert vid == "yt_123"
    assert repo.get_episode(ep_id)["youtube_video_id"] == "yt_123"

    analytics = await yt_mock.fetch_channel_analytics(
        video_id="yt_123", start_date="2026-12-01", end_date="2026-12-13"
    )
    assert analytics.views == 1500
    assert json.loads(json.dumps({"pct": analytics.average_view_percentage}))["pct"] == 74.0
