import httpx

from creatorforge.research.searxng import SearXNGClient
from creatorforge.research.trends import GoogleTrendsClient

SAMPLE_RSS = """<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0" xmlns:ht="https://trends.google.com/trending/rss">
  <channel>
    <item>
      <title>Yapay Zeka</title>
      <ht:approx_traffic>50000+</ht:approx_traffic>
      <pubDate>Sun, 13 Dec 2026 12:00:00 +0300</pubDate>
      <ht:news_item>
        <ht:news_item_title>Yeni Yerli Model</ht:news_item_title>
        <ht:news_item_url>https://example.com/haber</ht:news_item_url>
      </ht:news_item>
    </item>
  </channel>
</rss>
"""


def test_google_trends_rss_parser() -> None:
    items = GoogleTrendsClient.parse_rss(SAMPLE_RSS)
    assert len(items) == 1
    assert items[0].title == "Yapay Zeka"
    assert items[0].approx_traffic == "50000+"
    assert items[0].news_urls == ["https://example.com/haber"]


async def test_searxng_client_search() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.params["q"] == "kara delik"
        return httpx.Response(
            200,
            json={
                "results": [
                    {"title": "NASA", "url": "https://nasa.gov", "content": "Event horizon", "engine": "wiki"}
                ]
            },
        )

    client = SearXNGClient(transport=httpx.MockTransport(handler))
    res = await client.search("kara delik")
    assert len(res) == 1
    assert res[0].url == "https://nasa.gov"
