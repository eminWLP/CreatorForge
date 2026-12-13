import asyncio

import pytest

from creatorforge.gpu.lease_manager import VRAMLeaseManager


async def test_vram_lease_serializes_access_and_calls_evictor() -> None:
    mgr = VRAMLeaseManager(vram_budget_mb=7800)
    events: list[str] = []

    async def evict_a() -> None:
        events.append("evict_a")

    async def worker(name: str) -> None:
        async with mgr.lease(name, 5400, evictor=evict_a):
            events.append(f"start_{name}")
            await asyncio.sleep(0.02)
            events.append(f"end_{name}")

    await asyncio.gather(worker("one"), worker("two"))
    assert events == ["start_one", "end_one", "evict_a", "start_two", "end_two", "evict_a"]


async def test_vram_lease_rejects_oversized_model() -> None:
    mgr = VRAMLeaseManager(vram_budget_mb=7800)
    with pytest.raises(MemoryError, match="exceeding budget"):
        async with mgr.lease("qwen3:14b", 9300):
            pass
