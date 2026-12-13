"""Capability-based ModelRouter that scales automatically with stronger models & larger GPUs."""

from __future__ import annotations

from dataclasses import dataclass

from creatorforge.config import ModelRegistry, ModelRegistryError, ModelSpec
from creatorforge.gpu.lease_manager import get_gpu_telemetry


@dataclass(slots=True)
class RouteDecision:
    """Selected model and adaptive runtime parameters for a capability request."""

    model_name: str
    spec: ModelSpec
    num_ctx: int
    lessons_limit: int


class ModelRouter:
    """Selects the highest-capability commercial-safe model fitting live VRAM."""

    def __init__(self, registry: ModelRegistry, default_vram_budget_mb: int = 7800) -> None:
        self.registry = registry
        self.default_vram_budget_mb = default_vram_budget_mb

    def select(
        self,
        capability: str,
        *,
        available_vram_mb: int | None = None,
    ) -> RouteDecision:
        """Pick the highest capability_tier model supporting `capability` within VRAM budget."""
        budget = available_vram_mb
        if budget is None:
            gpu = get_gpu_telemetry()
            budget = gpu.total_mb if (gpu.available and gpu.total_mb > 0) else self.default_vram_budget_mb

        candidates = [
            m
            for m in self.registry.list_all()
            if m.commercial_safe and capability in m.capabilities and m.vram_mb <= budget
        ]
        if not candidates:
            raise ModelRegistryError(
                f"No commercial-safe model for capability '{capability}' fits within {budget} MB VRAM."
            )

        best = max(candidates, key=lambda m: (m.capability_tier, -m.vram_mb))
        headroom = max(0, budget - best.vram_mb)
        adaptive_ctx = min(best.max_ctx, 16384 if headroom >= 2000 else 8192)
        lessons_limit = 8 if best.capability_tier >= 7 else 5

        return RouteDecision(
            model_name=best.name,
            spec=best,
            num_ctx=adaptive_ctx,
            lessons_limit=lessons_limit,
        )
