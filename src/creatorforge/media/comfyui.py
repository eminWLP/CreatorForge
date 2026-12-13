"""Isolated ComfyUI HTTP sidecar client for Flux.1-schnell (Apache 2.0)."""

from __future__ import annotations

import asyncio
import uuid
from pathlib import Path
from typing import Any

import httpx

from creatorforge.config import ModelRegistry
from creatorforge.gpu.lease_manager import VRAMLeaseManager


class ComfyUIClient:
    """Controls a local ComfyUI server (127.0.0.1:8188) under VRAMLeaseManager."""

    def __init__(
        self,
        *,
        base_url: str = "http://127.0.0.1:8188",
        registry: ModelRegistry,
        lease_manager: VRAMLeaseManager,
        transport: httpx.AsyncBaseTransport | None = None,
        timeout_sec: float = 120.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.spec = registry.get("flux.1-schnell-nf4", require_commercial_safe=True)
        self.lease_manager = lease_manager
        self._transport = transport
        self.timeout_sec = timeout_sec

    def _client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(
            base_url=self.base_url,
            timeout=self.timeout_sec,
            transport=self._transport,
        )

    async def free_vram(self) -> None:
        """Ask ComfyUI to unload all diffusion models and free CUDA memory."""
        async with self._client() as client:
            resp = await client.post("/free", json={"unload_models": True, "free_memory": True})
            resp.raise_for_status()

    @staticmethod
    def build_schnell_workflow(prompt: str, width: int = 1024, height: int = 1024, seed: int = 42) -> dict[str, Any]:
        """Return a static ComfyUI API graph for 4-step Flux.1-schnell."""
        return {
            "3": {
                "class_type": "KSampler",
                "inputs": {
                    "seed": seed,
                    "steps": 4,
                    "cfg": 1.0,
                    "sampler_name": "euler",
                    "scheduler": "simple",
                    "denoise": 1.0,
                    "model": ["4", 0],
                    "positive": ["6", 0],
                    "negative": ["7", 0],
                    "latent_image": ["5", 0],
                },
            },
            "4": {"class_type": "UNETLoader", "inputs": {"unet_name": "flux1-schnell-Q4_K_S.gguf", "weight_dtype": "default"}},
            "5": {"class_type": "EmptySD3LatentImage", "inputs": {"width": width, "height": height, "batch_size": 1}},
            "6": {"class_type": "CLIPTextEncode", "inputs": {"text": prompt, "clip": ["11", 0]}},
            "7": {"class_type": "CLIPTextEncode", "inputs": {"text": "", "clip": ["11", 0]}},
            "8": {"class_type": "VAEDecode", "inputs": {"samples": ["3", 0], "vae": ["10", 0]}},
            "9": {"class_type": "SaveImage", "inputs": {"filename_prefix": "CreatorForge", "images": ["8", 0]}},
            "10": {"class_type": "VAELoader", "inputs": {"vae_name": "ae.safetensors"}},
            "11": {
                "class_type": "DualCLIPLoader",
                "inputs": {"clip_name1": "t5xxl_fp8_e4m3fn.safetensors", "clip_name2": "clip_l.safetensors", "type": "flux"},
            },
        }

    async def generate_image(
        self,
        *,
        prompt: str,
        output_path: Path,
        width: int = 1024,
        height: int = 1024,
        seed: int = 42,
    ) -> Path:
        """Queue a Flux.1-schnell workflow, wait for completion, and save PNG."""
        workflow = self.build_schnell_workflow(prompt, width=width, height=height, seed=seed)
        client_id = uuid.uuid4().hex
        output_path.parent.mkdir(parents=True, exist_ok=True)

        async with self.lease_manager.lease(
            f"comfyui:{self.spec.name}",
            self.spec.vram_mb,
            evictor=self.free_vram,
        ), self._client() as client:
            q_resp = await client.post("/prompt", json={"prompt": workflow, "client_id": client_id})
            q_resp.raise_for_status()
            prompt_id = q_resp.json()["prompt_id"]

            for _ in range(120):
                h_resp = await client.get(f"/history/{prompt_id}")
                h_resp.raise_for_status()
                history = h_resp.json()
                if prompt_id in history:
                    outputs = history[prompt_id].get("outputs", {})
                    images = outputs.get("9", {}).get("images", [])
                    if images:
                        img_meta = images[0]
                        view_resp = await client.get(
                            "/view",
                            params={
                                "filename": img_meta["filename"],
                                "subfolder": img_meta.get("subfolder", ""),
                                "type": img_meta.get("type", "output"),
                            },
                        )
                        view_resp.raise_for_status()
                        output_path.write_bytes(view_resp.content)
                        return output_path
                await asyncio.sleep(0.5)

        raise TimeoutError(f"ComfyUI prompt {prompt_id} timed out")
