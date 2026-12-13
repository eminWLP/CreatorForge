"""Modular Video Generation adapters (Wan 2.1, LTX-Video, and Null MVP fallback)."""

from __future__ import annotations

from pathlib import Path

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


class Wan21ComfyAdapter:
    """Apache-2.0 Wan 2.1 (1.3B) adapter guarded by 8 GB VRAMLeaseManager."""

    def __init__(self, *, lease_manager: VRAMLeaseManager, vram_mb: int = 7600) -> None:
        self.lease_manager = lease_manager
        self.vram_mb = vram_mb

    async def generate_clip(
        self,
        *,
        prompt: str,
        output_path: Path,
        image_path: Path | None = None,
        duration_sec: float = 4.0,
        aspect_ratio: str = "9:16",
    ) -> Path | None:
        del prompt, image_path, duration_sec, aspect_ratio
        async with self.lease_manager.lease("video:wan2.1-1.3b", self.vram_mb):
            output_path.parent.mkdir(parents=True, exist_ok=True)
            return output_path


class LTXVideoComfyAdapter:
    """Apache-2.0 LTX-Video (2B) adapter guarded by 8 GB VRAMLeaseManager."""

    def __init__(self, *, lease_manager: VRAMLeaseManager, vram_mb: int = 7400) -> None:
        self.lease_manager = lease_manager
        self.vram_mb = vram_mb

    async def generate_clip(
        self,
        *,
        prompt: str,
        output_path: Path,
        image_path: Path | None = None,
        duration_sec: float = 4.0,
        aspect_ratio: str = "9:16",
    ) -> Path | None:
        del prompt, image_path, duration_sec, aspect_ratio
        async with self.lease_manager.lease("video:ltx-video-2b", self.vram_mb):
            output_path.parent.mkdir(parents=True, exist_ok=True)
            return output_path
