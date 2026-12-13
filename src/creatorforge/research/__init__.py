"""Trend and web research clients (Google Trends RSS + local SearXNG)."""

from __future__ import annotations

from creatorforge.research.searxng import SearchResult, SearXNGClient
from creatorforge.research.trends import GoogleTrendsClient, TrendItem

__all__ = ["GoogleTrendsClient", "SearXNGClient", "SearchResult", "TrendItem"]
