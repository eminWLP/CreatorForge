import json
from pathlib import Path

import httpx
import pytest

from creatorforge.agents.pipeline_agents import (
    FactCheckerAgent,
    ScriptwriterAgent,
    StoryboardDirectorAgent,
    TrendAnalystAgent,
)
from creatorforge.agents.qa_auditor import PolicyQAAuditor
from creatorforge.config import ModelRegistry
from creatorforge.db.database import Database
from creatorforge.db.repositories import StudioRepository
from creatorforge.gpu.lease_manager import VRAMLeaseManager
from creatorforge.llm.ollama_client import OllamaClient
from creatorforge.media.comfyui import ComfyUIClient
from creatorforge.media.tts import TTSResult
from creatorforge.media.video_assembler import FFmpegAssembler
from creatorforge.pipeline.orchestrator import GateNotApprovedError, StudioOrchestrator
from creatorforge.research.searxng import SearXNGClient
from creatorforge.research.trends import GoogleTrendsClient
from creatorforge.youtube.client import YouTubeClient

REGISTRY_PATH = Path(__file__).resolve().parents[1] / "config" / "model_registry.yaml"

RSS_XML = """<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0" xmlns:ht="https://trends.google.com/trending/rss">
  <channel><item><title>Mars</title><ht:approx_traffic>20K+</ht:approx_traffic></item></channel>
</rss>"""


class FakeTTS:
    async def synthesize(self, text: str, output_path: Path, ref_audio: Path | None = None) -> TTSResult:
        del ref_audio
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(b"RIFF")
        return TTSResult(audio_path=output_path, model_name="fake", normalized_text=text)


async def test_orchestrator_end_to_end_gates(tmp_path: Path) -> None:
    db = Database(tmp_path / "orch.db")
    db.initialize()
    repo = StudioRepository(db)
    pid = repo.create_project("Bilim", "Uzay")
    registry = ModelRegistry.from_yaml(REGISTRY_PATH)
    lease = VRAMLeaseManager(7800)

    llm_responses = [
        {"proposals": [{"title": "Mars Kolonisi", "angle": "Su keşfi", "format": "short", "score": 9.0, "rationale": "Trend"}]},
        {"topic": "Mars Kolonisi", "summary": "Mars'ta buz bulundu", "claims": [{"claim": "Kutuplarda buz var", "source_url": "https://nasa.gov", "confidence": 0.99}]},
        {
            "title": "Mars Kolonisi",
            "hook": "Mars yüzeyinde gerçekten içilebilir su bulundu mu?",
            "body_paragraphs": [
                (
                    "NASA uzay araçları kızıl gezegenin kutup bölgelerinde büyük buz kütleleri tespit etti. "
                    "Bilim insanları bu keşfin gelecekteki insanlı görevler için kritik olduğunu söylüyor. "
                    "Su yalnızca içmek için değil aynı zamanda roket yakıtı üretmek için de kullanılacak. "
                    "Önümüzdeki yıllarda ilk kalıcı üs planları hız kazanıyor."
                )
            ],
            "cta": "Daha fazla uzay içeriği için abone ol!",
            "estimated_duration_sec": 45,
        },
        {"episode_title": "Mars Kolonisi", "aspect_ratio": "9:16", "contains_synthetic_media": True, "scenes": [{"scene_index": 1, "narration_text": "Mars", "visual_prompt": "mars surface", "openverse_query": "mars", "duration_sec": 4.0}]},
    ]
    llm_idx = 0

    def llm_handler(req: httpx.Request) -> httpx.Response:
        nonlocal llm_idx
        body = json.loads(req.content.decode("utf-8"))
        if body.get("keep_alive") == 0:
            return httpx.Response(200, json={"done": True})
        res = llm_responses[llm_idx]
        llm_idx += 1
        return httpx.Response(200, json={"response": json.dumps(res)})

    def comfy_handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/prompt":
            return httpx.Response(200, json={"prompt_id": "p1"})
        if req.url.path == "/history/p1":
            return httpx.Response(200, json={"p1": {"outputs": {"9": {"images": [{"filename": "a.png"}]}}}})
        if req.url.path == "/view":
            return httpx.Response(200, content=b"\x89PNG")
        return httpx.Response(200, json={})

    def yt_handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"id": "yt_final_1"})

    llm = OllamaClient(lease_manager=lease, transport=httpx.MockTransport(llm_handler))
    orch = StudioOrchestrator(
        repo=repo,
        trends=GoogleTrendsClient(transport=httpx.MockTransport(lambda r: httpx.Response(200, text=RSS_XML))),
        searxng=SearXNGClient(transport=httpx.MockTransport(lambda r: httpx.Response(200, json={"results": [{"title": "NASA", "url": "https://nasa.gov", "content": "Ice"}]}))),
        trend_agent=TrendAnalystAgent(llm),
        fact_agent=FactCheckerAgent(llm),
        script_agent=ScriptwriterAgent(llm),
        storyboard_agent=StoryboardDirectorAgent(llm),
        tts=FakeTTS(),
        subtitles=None,
        comfyui=ComfyUIClient(registry=registry, lease_manager=lease, transport=httpx.MockTransport(comfy_handler)),
        assembler=FFmpegAssembler(use_nvenc=False),
        qa_auditor=PolicyQAAuditor(),
        youtube=YouTubeClient(access_token="tok", transport=httpx.MockTransport(yt_handler)),
        work_dir=tmp_path / "episodes",
    )

    proposals = await orch.run_ideation(project_id=pid, niche="Uzay", fmt="short")
    assert proposals[0].title == "Mars Kolonisi"
    ep_id = repo.list_episodes(pid)[0]["id"]

    with pytest.raises(GateNotApprovedError):
        await orch.run_scripting(episode_id=ep_id)

    repo.approve_gate(ep_id, "topic")
    board = await orch.run_scripting(episode_id=ep_id)

    repo.approve_gate(ep_id, "script")
    mp4_path, qa = await orch.run_production(episode_id=ep_id, storyboard=board, run_ffmpeg=False)
    mp4_path.write_bytes(b"fake_mp4")
    assert qa.passed is True

    repo.approve_gate(ep_id, "publish")
    vid = await orch.run_publish(
        episode_id=ep_id, video_path=mp4_path, title="Mars Kolonisi", description="Desc", tags=["mars"]
    )
    assert vid == "yt_final_1"
