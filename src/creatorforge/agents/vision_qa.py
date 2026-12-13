"""Multimodal Vision QA critic (gemma3:4b) for thumbnails and keyframes."""

from __future__ import annotations

import base64
import json
from dataclasses import dataclass
from pathlib import Path

import httpx
from pydantic import BaseModel, Field

from creatorforge.gpu.lease_manager import VRAMLeaseManager


class VisionCritiqueSchema(BaseModel):
    score: float = Field(ge=1.0, le=10.0)
    legible: bool
    notes: str


@dataclass(slots=True)
class ThumbnailScore:
    image_path: Path
    score: float
    legible: bool
    notes: str


class VisionQAAgent:
    """Scores generated thumbnails using local Ollama vision models (gemma3:4b)."""

    def __init__(
        self,
        *,
        base_url: str = "http://127.0.0.1:11434",
        model: str = "gemma3:4b",
        lease_manager: VRAMLeaseManager | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.lease_manager = lease_manager or VRAMLeaseManager()
        self._transport = transport

    async def score_thumbnail(self, image_path: Path) -> ThumbnailScore:
        encoded = base64.b64encode(image_path.read_bytes()).decode("ascii")
        async with (
            self.lease_manager.lease(f"vision:{self.model}", 3400),
            httpx.AsyncClient(
                base_url=self.base_url,
                timeout=60.0,
                transport=self._transport,
            ) as client,
        ):
                resp = await client.post(
                    "/api/generate",
                    json={
                        "model": self.model,
                        "prompt": (
                            "Evaluate this YouTube thumbnail for mobile text legibility, contrast, "
                            "and visual appeal. Return JSON with score (1-10), legible (bool), notes."
                        ),
                        "images": [encoded],
                        "format": VisionCritiqueSchema.model_json_schema(),
                        "stream": False,
                    },
                )
                resp.raise_for_status()
                parsed = VisionCritiqueSchema.model_validate(json.loads(resp.json()["response"]))
                await client.post(
                    "/api/generate",
                    json={"model": self.model, "prompt": "", "keep_alive": 0, "stream": False},
                )
        return ThumbnailScore(
            image_path=image_path,
            score=parsed.score,
            legible=parsed.legible,
            notes=parsed.notes,
        )
