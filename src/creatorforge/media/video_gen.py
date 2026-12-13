"""Modular Video Generation adapters (Wan 2.1, LTX-Video, and Null MVP fallback)."""

from __future__ import annotations

import asyncio
import uuid
from pathlib import Path
from typing import Any

import httpx

from creatorforge.gpu.lease_manager import VRAMLeaseManager


class NullVideoGenAdapter:
    """Fast MVP adapter returning None so FFmpegAssembler uses Ken Burns on Flux images."""

    async def generate_clip(
        self,
        *,
        prompt: str,
        output_path: Path,
        image_path: Path | None = None,
        duration_sec: float = 4.0,
        aspect_ratio: str = "9:16",
    ) -> Path | None:
        del prompt, output_path, image_path, duration_sec, aspect_ratio
        return None


class _ComfyVideoBase:
    """Shared ComfyUI I2V execution loop with mandatory /free VRAM eviction."""

    def __init__(
        self,
        *,
        lease_manager: VRAMLeaseManager,
        base_url: str = "http://127.0.0.1:8188",
        vram_mb: int = 7500,
        transport: httpx.AsyncBaseTransport | None = None,
        timeout_sec: float = 180.0,
    ) -> None:
        self.lease_manager = lease_manager
        self.base_url = base_url.rstrip("/")
        self.vram_mb = vram_mb
        self._transport = transport
        self.timeout_sec = timeout_sec

    def _client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(base_url=self.base_url, timeout=self.timeout_sec, transport=self._transport)

    async def _free_vram(self) -> None:
        async with self._client() as client:
            resp = await client.post("/free", json={"unload_models": True, "free_memory": True})
            resp.raise_for_status()

    async def _execute_workflow(
        self,
        *,
        lease_name: str,
        workflow: dict[str, Any],
        output_path: Path,
    ) -> Path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        client_id = uuid.uuid4().hex
        async with (
            self.lease_manager.lease(lease_name, self.vram_mb, evictor=self._free_vram),
            self._client() as client,
        ):
                q_resp = await client.post("/prompt", json={"prompt": workflow, "client_id": client_id})
                q_resp.raise_for_status()
                prompt_id = str(q_resp.json()["prompt_id"])

                for _ in range(180):
                    h_resp = await client.get(f"/history/{prompt_id}")
                    h_resp.raise_for_status()
                    history = h_resp.json()
                    if prompt_id in history:
                        outputs = history[prompt_id].get("outputs", {})
                        gifs = outputs.get("9", {}).get("gifs", []) or outputs.get("9", {}).get("videos", [])
                        if gifs:
                            meta = gifs[0]
                            view_resp = await client.get(
                                "/view",
                                params={
                                    "filename": meta["filename"],
                                    "subfolder": meta.get("subfolder", ""),
                                    "type": meta.get("type", "output"),
                                },
                            )
                            view_resp.raise_for_status()
                            output_path.write_bytes(view_resp.content)
                            return output_path
                    await asyncio.sleep(0.5)
        raise TimeoutError(f"ComfyUI video workflow {prompt_id} timed out")


class Wan21ComfyAdapter(_ComfyVideoBase):
    """Apache-2.0 Wan 2.1 (1.3B) ComfyUI adapter guarded by 8 GB VRAMLeaseManager."""

    @staticmethod
    def build_workflow(prompt: str, width: int, height: int, frames: int) -> dict[str, Any]:
        return {
            "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "wan2.1_t2v_1.3B_fp16.safetensors"}},
            "2": {"class_type": "CLIPTextEncode", "inputs": {"text": prompt}},
            "3": {"class_type": "EmptyHunyuanLatentVideo", "inputs": {"width": width, "height": height, "length": frames}},
            "9": {"class_type": "VHS_VideoCombine", "inputs": {"filename_prefix": "CreatorForge_Wan21"}},
        }

    async def generate_clip(
        self,
        *,
        prompt: str,
        output_path: Path,
        image_path: Path | None = None,
        duration_sec: float = 4.0,
        aspect_ratio: str = "9:16",
    ) -> Path | None:
        del image_path
        w, h = (480, 832) if aspect_ratio == "9:16" else (832, 480)
        frames = max(17, min(81, round(duration_sec * 16)))
        wf = self.build_workflow(prompt, w, h, frames)
        return await self._execute_workflow(lease_name="video:wan2.1-1.3b", workflow=wf, output_path=output_path)


class LTXVideoComfyAdapter(_ComfyVideoBase):
    """Apache-2.0 LTX-Video (2B) ComfyUI adapter guarded by 8 GB VRAMLeaseManager."""

    @staticmethod
    def build_workflow(prompt: str, width: int, height: int, frames: int) -> dict[str, Any]:
        return {
            "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "ltx-video-2b-v0.9.5.safetensors"}},
            "2": {"class_type": "CLIPTextEncode", "inputs": {"text": prompt}},
            "3": {"class_type": "EmptyLTXVLatentVideo", "inputs": {"width": width, "height": height, "length": frames}},
            "9": {"class_type": "VHS_VideoCombine", "inputs": {"filename_prefix": "CreatorForge_LTX"}},
        }

    async def generate_clip(
        self,
        *,
        prompt: str,
        output_path: Path,
        image_path: Path | None = None,
        duration_sec: float = 4.0,
        aspect_ratio: str = "9:16",
    ) -> Path | None:
        del image_path
        w, h = (512, 768) if aspect_ratio == "9:16" else (768, 512)
        frames = max(17, min(97, round(duration_sec * 24)))
        wf = self.build_workflow(prompt, w, h, frames)
        return await self._execute_workflow(lease_name="video:ltx-video-2b", workflow=wf, output_path=output_path)
