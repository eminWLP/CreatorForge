"""Openverse API client with strict commercial-license filtering & attribution capture."""

from __future__ import annotations

from dataclasses import dataclass

import httpx


@dataclass(slots=True)
class OpenverseAsset:
    """Licensed stock media item from Openverse."""

    id: str
    title: str
    media_type: str
    url: str
    license: str
    license_version: str
    creator: str
    attribution: str
    foreign_landing_url: str


class OpenverseClient:
    """Queries Openverse API for commercially usable (CC0 / CC-BY) images and audio."""

    BASE_URL = "https://api.openverse.org/v1"

    def __init__(
        self,
        *,
        client_id: str | None = None,
        client_secret: str | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        timeout_sec: float = 15.0,
    ) -> None:
        self.client_id = client_id
        self.client_secret = client_secret
        self._transport = transport
        self.timeout_sec = timeout_sec

    async def search_images(self, query: str, limit: int = 5) -> list[OpenverseAsset]:
        """Search commercially-usable images (CC0 / CC-BY)."""
        return await self._search("images", query, limit=limit)

    async def search_audio(self, query: str, limit: int = 5) -> list[OpenverseAsset]:
        """Search commercially-usable background audio (CC0 / CC-BY)."""
        return await self._search("audio", query, limit=limit)

    async def _search(self, media_type: str, query: str, limit: int) -> list[OpenverseAsset]:
        params: dict[str, str | int] = {
            "q": query,
            "license_type": "commercial",
            "page_size": min(limit, 20),
        }
        async with httpx.AsyncClient(
            base_url=self.BASE_URL,
            timeout=self.timeout_sec,
            transport=self._transport,
        ) as client:
            resp = await client.get(f"/{media_type}/", params=params)
            resp.raise_for_status()
            payload = resp.json()

        assets: list[OpenverseAsset] = []
        for item in payload.get("results", [])[:limit]:
            lic = str(item.get("license", "")).lower()
            if "nc" in lic or "nd" in lic:
                continue
            creator = str(item.get("creator") or "Unknown").strip()
            title = str(item.get("title") or "Untitled").strip()
            lic_ver = str(item.get("license_version") or "4.0").strip()
            attribution = str(
                item.get("attribution")
                or ("" if lic == "cc0" else f'"{title}" by {creator} ({lic.upper()} {lic_ver}) via Openverse')
            ).strip()
            assets.append(
                OpenverseAsset(
                    id=str(item.get("id", "")),
                    title=title,
                    media_type=media_type,
                    url=str(item.get("url", "")),
                    license=lic.upper(),
                    license_version=lic_ver,
                    creator=creator,
                    attribution=attribution,
                    foreign_landing_url=str(item.get("foreign_landing_url", "")),
                )
            )
        return assets
