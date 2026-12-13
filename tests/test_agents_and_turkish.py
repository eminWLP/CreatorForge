import json

import httpx

from creatorforge.agents.pipeline_agents import (
    FactCheckerAgent,
    ScriptwriterAgent,
    StoryboardDirectorAgent,
    TrendAnalystAgent,
)
from creatorforge.agents.turkish_normalizer import (
    int_to_turkish_words,
    normalize_turkish_for_tts,
    turkish_lower,
)
from creatorforge.gpu.lease_manager import VRAMLeaseManager
from creatorforge.llm.ollama_client import OllamaClient
from creatorforge.research.searxng import SearchResult
from creatorforge.research.trends import TrendItem


def test_turkish_normalizer_and_casing() -> None:
    assert turkish_lower("İSTANBUL IĞDIR") == "istanbul ığdır"
    assert int_to_turkish_words(2026) == "iki bin yirmi altı"
    assert (
        normalize_turkish_for_tts("Dr. Yılmaz %45 oranında 1200 örnek vb. inceledi.")
        == "doktor Yılmaz yüzde kırk beş oranında bin iki yüz örnek ve benzeri inceledi."
    )


async def test_agent_pipeline_chain() -> None:
    responses = [
        {"proposals": [{"title": "Kuantum Bilgisayar", "angle": "Günlük hayat", "format": "short", "score": 9.1, "rationale": "Yüksek ilgi"}]},
        {"topic": "Kuantum Bilgisayar", "summary": "Kubit temelli hesaplama", "claims": [{"claim": "Süperpozisyon kullanır", "source_url": "https://example.org", "confidence": 0.95}]},
        {"title": "Kuantum Bilgisayar", "hook": "Bilgisayarlar değişiyor!", "body_paragraphs": ["Klasik bitler yerine kubitler."], "cta": "Abone ol!", "estimated_duration_sec": 45},
        {"episode_title": "Kuantum Bilgisayar", "aspect_ratio": "9:16", "contains_synthetic_media": True, "scenes": [{"scene_index": 1, "narration_text": "Bilgisayarlar değişiyor", "visual_prompt": "futuristic quantum chip, cinematic", "openverse_query": "quantum computer", "duration_sec": 5.0}]},
    ]
    idx = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal idx
        body = json.loads(request.content.decode("utf-8"))
        if body.get("keep_alive") == 0:
            return httpx.Response(200, json={"done": True})
        payload = responses[idx]
        idx += 1
        return httpx.Response(200, json={"response": json.dumps(payload)})

    llm = OllamaClient(lease_manager=VRAMLeaseManager(7800), transport=httpx.MockTransport(handler))
    proposals = await TrendAnalystAgent(llm).propose_topics(
        niche="Bilim", trends=[TrendItem("Kuantum", "10K+", "", [], [])]
    )
    assert proposals[0].title == "Kuantum Bilgisayar"

    dossier = await FactCheckerAgent(llm).verify_topic(
        proposals[0].title, [SearchResult("Wiki", "https://example.org", "Superposition")]
    )
    assert dossier.claims[0].source_url == "https://example.org"

    script = await ScriptwriterAgent(llm).write_script(dossier=dossier, lessons=["Kısa cümle kur"])
    assert script.estimated_duration_sec == 45

    board = await StoryboardDirectorAgent(llm).plan_storyboard(script=script, fmt="short")
    assert board.aspect_ratio == "9:16"
    assert board.scenes[0].scene_index == 1
