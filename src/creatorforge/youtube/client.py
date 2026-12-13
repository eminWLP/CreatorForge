"""YouTube Data API v3 & YouTube Analytics API client with Gate 3 enforcement."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from creatorforge.db.repositories import StudioRepository


@dataclass(slots=True)
class CompetitorVideo:
    """Public competitor video statistics from YouTube Data API v3."""

    video_id: str
    title: str
    channel_title: str
    view_count: int
    like_count: int
    published_at: str


@dataclass(slots=True)
class VideoAnalytics:
    """Own-channel video performance metrics from YouTube Analytics API."""

    video_id: str
    views: int
    estimated_minutes_watched: float
    average_view_duration_sec: float
    average_view_percentage: float


class PublishGateError(PermissionError):
    """Raised when attempting to upload to YouTube without explicit Gate 3 approval."""


class YouTubeClient:
    """Async YouTube Data API v3 + Analytics API client."""

    DATA_BASE = "https://www.googleapis.com/youtube/v3"
    UPLOAD_BASE = "https://www.googleapis.com/upload/youtube/v3"
    ANALYTICS_BASE = "https://youtubeanalytics.googleapis.com/v2"

    def __init__(
        self,
        *,
        api_key: str = "",
        access_token: str = "",
        transport: httpx.AsyncBaseTransport | None = None,
        timeout_sec: float = 60.0,
    ) -> None:
        self.api_key = api_key
        self.access_token = access_token
        self._transport = transport
        self.timeout_sec = timeout_sec

    async def fetch_competitor_videos(self, query: str, max_results: int = 5) -> list[CompetitorVideo]:
        """Search public videos and fetch view/like stats (uses 100-call search bucket)."""
        async with httpx.AsyncClient(timeout=self.timeout_sec, transport=self._transport) as client:
            s_resp = await client.get(
                f"{self.DATA_BASE}/search",
                params={
                    "part": "snippet",
                    "q": query,
                    "type": "video",
                    "maxResults": max_results,
                    "relevanceLanguage": "tr",
                    "key": self.api_key,
                },
            )
            s_resp.raise_for_status()
            items = s_resp.json().get("items", [])
            ids = [it["id"]["videoId"] for it in items if it.get("id", {}).get("videoId")]
            if not ids:
                return []

            v_resp = await client.get(
                f"{self.DATA_BASE}/videos",
                params={"part": "snippet,statistics", "id": ",".join(ids), "key": self.api_key},
            )
            v_resp.raise_for_status()
            videos: list[CompetitorVideo] = []
            for v in v_resp.json().get("items", []):
                snip = v.get("snippet", {})
                stats = v.get("statistics", {})
                videos.append(
                    CompetitorVideo(
                        video_id=v["id"],
                        title=snip.get("title", ""),
                        channel_title=snip.get("channelTitle", ""),
                        view_count=int(stats.get("viewCount", 0)),
                        like_count=int(stats.get("likeCount", 0)),
                        published_at=snip.get("publishedAt", ""),
                    )
                )
            return videos

    async def upload_video(
        self,
        *,
        repo: StudioRepository,
        episode_id: int,
        video_path: Path,
        title: str,
        description: str,
        tags: list[str],
        privacy_status: str = "private",
    ) -> str:
        """Upload video via videos.insert ONLY if Gate 3 (publish_approved) is signed."""
        ep = repo.get_episode(episode_id)
        if not ep["publish_approved"]:
            raise PublishGateError(
                f"Episode {episode_id} is not authorized at Gate 3 (publish_approved=0)."
            )

        attributions = repo.get_episode_attributions(episode_id)
        full_description = description.strip()
        if attributions:
            full_description += "\n\n---\nKaynaklar & Lisans Atıfları:\n" + "\n".join(attributions)

        metadata: dict[str, Any] = {
            "snippet": {
                "title": title[:100],
                "description": full_description,
                "tags": tags[:15],
                "defaultLanguage": "tr",
            },
            "status": {
                "privacyStatus": privacy_status,
                "selfDeclaredMadeForKids": False,
                "containsSyntheticMedia": bool(ep["contains_synthetic_media"]),
            },
        }

        async with httpx.AsyncClient(timeout=self.timeout_sec, transport=self._transport) as client:
            resp = await client.post(
                f"{self.UPLOAD_BASE}/videos",
                params={"part": "snippet,status", "uploadType": "multipart"},
                headers={"Authorization": f"Bearer {self.access_token}"},
                files={
                    "metadata": ("metadata.json", json.dumps(metadata), "application/json; charset=utf-8"),
                    "media": (video_path.name, video_path.read_bytes(), "video/mp4"),
                },
            )
            resp.raise_for_status()
            video_id = str(resp.json()["id"])

        repo.set_episode_status(episode_id, "uploaded", youtube_video_id=video_id)
        return video_id

    async def set_thumbnail(self, *, video_id: str, thumbnail_path: Path) -> bool:
        """Upload a custom 1280x720 thumbnail via YouTube Data API thumbnails.set."""
        async with httpx.AsyncClient(timeout=self.timeout_sec, transport=self._transport) as client:
            resp = await client.post(
                f"{self.UPLOAD_BASE}/thumbnails/set",
                params={"videoId": video_id, "uploadType": "media"},
                headers={
                    "Authorization": f"Bearer {self.access_token}",
                    "Content-Type": "image/png",
                },
                content=thumbnail_path.read_bytes(),
            )
            resp.raise_for_status()
            return True

    async def fetch_channel_analytics(
        self,
        *,
        video_id: str,
        start_date: str,
        end_date: str,
    ) -> VideoAnalytics:
        """Fetch own-channel performance metrics via YouTube Analytics API."""
        async with httpx.AsyncClient(timeout=self.timeout_sec, transport=self._transport) as client:
            resp = await client.get(
                f"{self.ANALYTICS_BASE}/reports",
                params={
                    "ids": "channel==MINE",
                    "startDate": start_date,
                    "endDate": end_date,
                    "metrics": "views,estimatedMinutesWatched,averageViewDuration,averageViewPercentage",
                    "filters": f"video=={video_id}",
                },
                headers={"Authorization": f"Bearer {self.access_token}"},
            )
            resp.raise_for_status()
            rows = resp.json().get("rows", [])
            if not rows:
                return VideoAnalytics(video_id=video_id, views=0, estimated_minutes_watched=0.0, average_view_duration_sec=0.0, average_view_percentage=0.0)
            row = rows[0]
            return VideoAnalytics(
                video_id=video_id,
                views=int(row[0]),
                estimated_minutes_watched=float(row[1]),
                average_view_duration_sec=float(row[2]),
                average_view_percentage=float(row[3]),
            )
