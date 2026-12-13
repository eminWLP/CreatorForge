"""Async Ollama client with structured JSON output and immediate VRAM eviction."""

from __future__ import annotations

import json
from typing import Any, TypeVar

import httpx
from pydantic import BaseModel

from creatorforge.config import ModelRegistry
from creatorforge.gpu.lease_manager import VRAMLeaseManager

T = TypeVar("T", bound=BaseModel)


class OllamaClient:
    """Local-first Ollama HTTP client bound to 127.0.0.1:11434."""

    def __init__(
        self,
        *,
        base_url: str = "http://127.0.0.1:11434",
        lease_manager: VRAMLeaseManager | None = None,
        registry: ModelRegistry | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        timeout_sec: float = 120.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.lease_manager = lease_manager or VRAMLeaseManager()
        self.registry = registry
        self._transport = transport
        self.timeout_sec = timeout_sec

    def _client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(
            base_url=self.base_url,
            timeout=self.timeout_sec,
            transport=self._transport,
        )

    def _estimate_vram(self, model: str) -> int:
        if self.registry is not None:
            spec = self.registry.get(model, require_commercial_safe=True)
            return spec.vram_mb
        return 5400

    async def unload_model(self, model: str) -> None:
        """Instruct Ollama to immediately evict model weights from VRAM (keep_alive=0)."""
        async with self._client() as client:
            resp = await client.post(
                "/api/generate",
                json={"model": model, "prompt": "", "keep_alive": 0, "stream": False},
            )
            resp.raise_for_status()

    async def generate_json(
        self,
        *,
        model: str,
        prompt: str,
        schema_model: type[T],
        system: str = "",
        num_ctx: int = 8192,
        unload_after: bool = True,
    ) -> T:
        """Generate a schema-validated JSON object using Ollama's native format constraint."""
        vram_mb = self._estimate_vram(model)

        async def _evict() -> None:
            if unload_after:
                await self.unload_model(model)

        async with self.lease_manager.lease(f"ollama:{model}", vram_mb, evictor=_evict):
            payload: dict[str, Any] = {
                "model": model,
                "prompt": prompt,
                "system": system,
                "format": schema_model.model_json_schema(),
                "stream": False,
                "options": {"num_ctx": num_ctx, "temperature": 0.3},
            }
            async with self._client() as client:
                resp = await client.post("/api/generate", json=payload)
                resp.raise_for_status()
                raw_text = resp.json()["response"]
            data = json.loads(raw_text)
            return schema_model.model_validate(data)
