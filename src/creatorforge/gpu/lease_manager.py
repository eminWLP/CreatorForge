"""Exclusive 8 GB VRAM lease manager and NVIDIA telemetry reader."""

from __future__ import annotations

import asyncio
import subprocess
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass

EvictCallback = Callable[[], Awaitable[None]]


@dataclass(slots=True)
class GPUTelemetry:
    """Snapshot of local NVIDIA GPU memory state."""

    name: str
    total_mb: int
    used_mb: int
    free_mb: int
    available: bool = True


def get_gpu_telemetry() -> GPUTelemetry:
    """Query nvidia-smi for current VRAM usage; returns unavailable snapshot if missing."""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,memory.used,memory.free",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
        ).strip()
        first_line = out.splitlines()[0]
        name, total, used, free = [part.strip() for part in first_line.split(",")]
        return GPUTelemetry(
            name=name,
            total_mb=int(total),
            used_mb=int(used),
            free_mb=int(free),
            available=True,
        )
    except (subprocess.SubprocessError, OSError, ValueError, IndexError):
        return GPUTelemetry(name="Unavailable", total_mb=0, used_mb=0, free_mb=0, available=False)


class VRAMLeaseManager:
    """Serializes heavy GPU workloads so 8 GB VRAM never overflows from concurrent models."""

    def __init__(self, vram_budget_mb: int = 7800) -> None:
        self.vram_budget_mb = vram_budget_mb
        self._lock = asyncio.Lock()
        self._active_owner: str | None = None
        self._active_evictor: EvictCallback | None = None

    @property
    def active_owner(self) -> str | None:
        return self._active_owner

    @asynccontextmanager
    async def lease(
        self,
        owner: str,
        estimated_vram_mb: int,
        evictor: EvictCallback | None = None,
    ) -> AsyncIterator[None]:
        """Acquire exclusive GPU access, evicting any previous resident workload first."""
        if estimated_vram_mb > self.vram_budget_mb:
            raise MemoryError(
                f"Workload '{owner}' requires {estimated_vram_mb} MB VRAM, "
                f"exceeding budget of {self.vram_budget_mb} MB."
            )

        async with self._lock:
            if self._active_owner is not None and self._active_owner != owner and self._active_evictor:
                await self._active_evictor()

            self._active_owner = owner
            self._active_evictor = evictor
            try:
                yield
            finally:
                if evictor is not None:
                    await evictor()
                self._active_owner = None
                self._active_evictor = None
