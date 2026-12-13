import json

import httpx
from pydantic import BaseModel

from creatorforge.gpu.lease_manager import VRAMLeaseManager
from creatorforge.llm.ollama_client import OllamaClient


class TopicIdea(BaseModel):
    title: str
    hook: str


async def test_ollama_client_structured_json_and_keep_alive_zero() -> None:
    calls: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        calls.append(body)
        if body.get("keep_alive") == 0:
            return httpx.Response(200, json={"done": True})
        return httpx.Response(
            200,
            json={"response": json.dumps({"title": "Kuantum", "hook": "Evren sandığından garip."})},
        )

    client = OllamaClient(
        lease_manager=VRAMLeaseManager(7800),
        transport=httpx.MockTransport(handler),
    )
    idea = await client.generate_json(
        model="qwen3:8b",
        prompt="Bana bir konu ver",
        schema_model=TopicIdea,
        unload_after=True,
    )

    assert idea.title == "Kuantum"
    assert len(calls) == 2
    assert calls[0]["format"]["type"] == "object"
    assert calls[1]["keep_alive"] == 0
