"""Configuration and Model Registry with strict commercial-safety enforcement."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class ModelSpec(BaseModel):
    """Metadata and licensing specification for a local AI model."""

    name: str
    role: str
    runtime: str
    license: str
    commercial_safe: bool
    vram_mb: int = Field(ge=0)
    quantization: str
    capability_tier: int = Field(default=5, ge=1, le=10)
    capabilities: list[str] = Field(default_factory=list)
    max_ctx: int = Field(default=8192, ge=1024)
    supports_thinking: bool = False
    notes: str = ""


class ModelRegistryError(RuntimeError):
    """Raised when a requested model is missing or violates commercial safety."""


class ModelRegistry:
    """Loads and validates models from config/model_registry.yaml."""

    def __init__(self, models: dict[str, ModelSpec]) -> None:
        self._models = models

    @classmethod
    def from_yaml(cls, path: Path) -> ModelRegistry:
        """Load model registry from a YAML file."""
        raw: dict[str, Any] = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        models_raw = raw.get("models", {})
        models = {
            name: ModelSpec(name=name, **spec)
            for name, spec in models_raw.items()
        }
        return cls(models)

    def get(self, name: str, *, require_commercial_safe: bool = True) -> ModelSpec:
        """Return a model spec, enforcing commercial_safe by default."""
        if name not in self._models:
            raise ModelRegistryError(f"Model '{name}' is not registered in model_registry.yaml")
        spec = self._models[name]
        if require_commercial_safe and not spec.commercial_safe:
            raise ModelRegistryError(
                f"Model '{name}' ({spec.license}) is blocked for commercial use: {spec.notes}"
            )
        return spec

    def list_all(self) -> list[ModelSpec]:
        """Return all registered models."""
        return list(self._models.values())

    def list_by_role(self, role: str, *, only_commercial_safe: bool = True) -> list[ModelSpec]:
        """Return models matching a role."""
        return [
            m
            for m in self._models.values()
            if m.role == role and (not only_commercial_safe or m.commercial_safe)
        ]


class Settings(BaseSettings):
    """Application settings loaded from environment or .env."""

    model_config = SettingsConfigDict(env_prefix="CREATORFORGE_", extra="ignore")

    app_name: str = "CreatorForge"
    host: str = "127.0.0.1"
    port: int = 8420
    data_dir: Path = Path("data")
    db_path: Path = Path("data/creatorforge.db")
    registry_path: Path = Path("config/model_registry.yaml")
    ollama_base_url: str = "http://127.0.0.1:11434"
    comfyui_base_url: str = "http://127.0.0.1:8188"
    searxng_base_url: str = "http://127.0.0.1:8080"
    vram_budget_mb: int = 7800
    enforce_commercial_safe: bool = True


def load_settings() -> Settings:
    """Return application settings."""
    return Settings()
