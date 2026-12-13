import json
from pathlib import Path

import httpx

from creatorforge.config import ModelRegistry, ModelSpec
from creatorforge.evals.runner import EvalRunner
from creatorforge.gpu.lease_manager import VRAMLeaseManager
from creatorforge.llm.ollama_client import OllamaClient
from creatorforge.llm.router import ModelRouter

ROOT = Path(__file__).resolve().parents[1]


def test_model_router_automatically_upgrades_when_stronger_model_and_vram_exist() -> None:
    registry = ModelRegistry.from_yaml(ROOT / "config" / "model_registry.yaml")
    router = ModelRouter(registry)

    # On 8 GB VRAM, qwen3:8b (tier 7, 5400 MB) beats qwen3:4b (tier 5) for turkish_script
    d8 = router.select("turkish_script", available_vram_mb=8188)
    assert d8.model_name == "qwen3:8b"
    assert d8.num_ctx == 16384

    # On constrained 4 GB VRAM, falls back gracefully to qwen3:4b (2600 MB)
    d4 = router.select("turkish_script", available_vram_mb=4000)
    assert d4.model_name == "qwen3:4b"

    # When a future stronger model (tier 10, 14000 MB) is registered on a 16 GB GPU, router adopts it automatically
    upgraded = ModelRegistry(
        {
            **{m.name: m for m in registry.list_all()},
            "qwen4:14b": ModelSpec(
                name="qwen4:14b",
                role="llm_primary",
                runtime="ollama",
                license="Apache-2.0",
                commercial_safe=True,
                vram_mb=10500,
                quantization="Q4_K_M",
                capability_tier=10,
                capabilities=["turkish_script", "reasoning_deep"],
                max_ctx=32768,
            ),
        }
    )
    d16 = ModelRouter(upgraded).select("turkish_script", available_vram_mb=16000)
    assert d16.model_name == "qwen4:14b"
    assert d16.lessons_limit == 8


async def test_golden_eval_runner() -> None:
    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        if body.get("keep_alive") == 0:
            return httpx.Response(200, json={"done": True})
        return httpx.Response(
            200,
            json={
                "response": json.dumps(
                    {
                        "title": "Test",
                        "hook": "Evrenin en garip sırrını hiç duydun mu?",
                        "body_paragraphs": [
                            "Bilim insanları uzayın derinliklerinde şaşırtıcı bir fenomen keşfetti. "
                            + "Kütleçekim dalgaları zamanı bile büküyor. Yeni gözlemler her şeyi değiştiriyor."
                        ],
                        "cta": "Daha fazlası için hemen abone ol!",
                        "estimated_duration_sec": 45,
                    }
                )
            },
        )

    llm = OllamaClient(lease_manager=VRAMLeaseManager(7800), transport=httpx.MockTransport(handler))
    runner = EvalRunner(ROOT / "evals" / "golden_cases.yaml")
    report = await runner.run(llm=llm, model="qwen3:8b")
    assert report.pass_rate == 1.0
    assert report.average_score >= 70.0
