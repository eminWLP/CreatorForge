"""Local SearXNG metasearch client (127.0.0.1:8080)."""

from __future__ import annotations

from dataclasses import dataclass

import httpx


@dataclass(slots=True)
class SearchResult:
    """Single search hit returned by local SearXNG."""

    title: str
    url: str
    snippet: str
    engine: str = ""


class SearXNGClient:
    """Queries a self-hosted SearXNG JSON API for topic research and fact-checking."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8080",
        transport: httpx.AsyncBaseTransport | None = None,
        timeout_sec: float = 15.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self._transport = transport
        self.timeout_sec = timeout_sec

    async def search(
        self,
        query: str,
        *,
        language: str = "tr-TR",
        categories: str = "general",
        limit: int = 8,
    ) -> list[SearchResult]:
        """Run a JSON search against local SearXNG."""
        params = {
            "q": query,
            "format": "json",
            "language": language,
            "categories": categories,
        }
        async with httpx.AsyncClient(
            base_url=self.base_url,
            timeout=self.timeout_sec,
            transport=self._transport,
        ) as client:
            resp = await client.get("/search", params=params)
            resp.raise_for_status()
            payload = resp.json()

        results: list[SearchResult] = []
        for row in payload.get("results", [])[:limit]:
            results.append(
                SearchResult(
                    title=str(row.get("title", "")).strip(),
                    url=str(row.get("url", "")).strip(),
                    snippet=str(row.get("content", "")).strip(),
                    engine=str(row.get("engine", "")).strip(),
                )
            )
        return results
