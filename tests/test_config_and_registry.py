from pathlib import Path

import pytest

from creatorforge.config import ModelRegistry, ModelRegistryError

REGISTRY_PATH = Path(__file__).resolve().parents[1] / "config" / "model_registry.yaml"


def test_registry_allows_commercial_safe_models() -> None:
    registry = ModelRegistry.from_yaml(REGISTRY_PATH)
    qwen = registry.get("qwen3:8b")
    assert qwen.license == "Apache-2.0"
    assert qwen.commercial_safe is True
    assert qwen.vram_mb <= 7800


@pytest.mark.parametrize("blocked_name", ["xtts-v2", "mms-tts-tur", "flux.1-dev"])
def test_registry_blocks_non_commercial_models(blocked_name: str) -> None:
    registry = ModelRegistry.from_yaml(REGISTRY_PATH)
    with pytest.raises(ModelRegistryError, match="blocked for commercial use"):
        registry.get(blocked_name, require_commercial_safe=True)
