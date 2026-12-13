"""Official Google Trends RSS client (free, no API key)."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass

import httpx

HT_NS = "{https://trends.google.com/trending/rss}"


@dataclass(slots=True)
class TrendItem:
    """A single trending query from Google Trends RSS."""

    title: str
    approx_traffic: str
    pub_date: str
    news_titles: list[str]
    news_urls: list[str]


class GoogleTrendsClient:
    """Fetches and parses https://trends.google.com/trending/rss?geo=<CC>."""

    BASE_URL = "https://trends.google.com/trending/rss"

    def __init__(self, transport: httpx.AsyncBaseTransport | None = None, timeout_sec: float = 15.0) -> None:
        self._transport = transport
        self.timeout_sec = timeout_sec

    async def fetch_trending(self, geo: str = "TR", limit: int = 20) -> list[TrendItem]:
        """Fetch trending searches for the given country code."""
        async with httpx.AsyncClient(timeout=self.timeout_sec, transport=self._transport) as client:
            resp = await client.get(self.BASE_URL, params={"geo": geo.upper()})
            resp.raise_for_status()
            return self.parse_rss(resp.text, limit=limit)

    @staticmethod
    def parse_rss(xml_text: str, limit: int = 20) -> list[TrendItem]:
        """Parse Google Trends RSS XML into TrendItem records."""
        root = ET.fromstring(xml_text)
        items: list[TrendItem] = []
        for item_el in root.findall("./channel/item")[:limit]:
            title = (item_el.findtext("title") or "").strip()
            traffic = (item_el.findtext(f"{HT_NS}approx_traffic") or "").strip()
            pub_date = (item_el.findtext("pubDate") or "").strip()
            news_titles: list[str] = []
            news_urls: list[str] = []
            for news_el in item_el.findall(f"{HT_NS}news_item"):
                nt = (news_el.findtext(f"{HT_NS}news_item_title") or "").strip()
                nu = (news_el.findtext(f"{HT_NS}news_item_url") or "").strip()
                if nt:
                    news_titles.append(nt)
                if nu:
                    news_urls.append(nu)
            if title:
                items.append(
                    TrendItem(
                        title=title,
                        approx_traffic=traffic,
                        pub_date=pub_date,
                        news_titles=news_titles,
                        news_urls=news_urls,
                    )
                )
        return items
