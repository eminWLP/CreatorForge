"""Dynamic PluginRegistry supporting built-in adapters, entry_points, and YAML config."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from importlib.metadata import entry_points
from pathlib import Path
from typing import Any

import yaml


@dataclass(slots=True)
class PluginConfig:
    """Active plugin selections and LAB bridge configuration loaded from config/plugins.yaml."""

    active_plugins: dict[str, str] = field(default_factory=dict)
    lab_bridge: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_yaml(cls, path: Path) -> PluginConfig:
        if not path.exists():
            return cls()
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        return cls(
            active_plugins={str(k): str(v) for k, v in (raw.get("active_plugins") or {}).items()},
            lab_bridge=dict(raw.get("lab_bridge") or {}),
        )


class PluginRegistry:
    """Registry allowing any domain adapter to be registered, discovered, and swapped."""

    def __init__(self, config: PluginConfig | None = None) -> None:
        self.config = config or PluginConfig()
        self._adapters: dict[str, dict[str, Any]] = {}

    def register(self, domain: str, name: str, target: Any) -> None:
        """Register an adapter class or factory under a domain."""
        self._adapters.setdefault(domain, {})[name] = target

    def resolve(self, domain: str, name: str | None = None) -> Any:
        """Resolve an adapter by explicit name or config/plugins.yaml active selection."""
        target_name = name or self.config.active_plugins.get(domain)
        if not target_name:
            raise KeyError(f"No plugin configured or specified for domain '{domain}'")
        domain_map = self._adapters.get(domain, {})
        if target_name not in domain_map:
            raise KeyError(f"Plugin '{target_name}' is not registered under domain '{domain}'")
        return domain_map[target_name]

    def instantiate(self, domain: str, name: str | None = None, **kwargs: Any) -> Any:
        """Resolve and instantiate an adapter with keyword arguments."""
        factory: Callable[..., Any] = self.resolve(domain, name=name)
        return factory(**kwargs)

    def list_domains(self) -> dict[str, list[str]]:
        """Return all registered adapter names grouped by domain."""
        return {domain: sorted(names.keys()) for domain, names in sorted(self._adapters.items())}

    def load_entry_points(self, group: str = "creatorforge.plugins", domain: str = "external") -> int:
        """Discover external plugins installed via Python entry_points."""
        loaded = 0
        for ep in entry_points(group=group):
            self.register(domain, ep.name, ep.load())
            loaded += 1
        return loaded

    @classmethod
    def build_default(cls, config_path: Path | None = None) -> PluginRegistry:
        """Create a PluginRegistry pre-populated with all built-in CreatorForge adapters."""
        from creatorforge.bridge.lab_client import LABMcpClient
        from creatorforge.llm.ollama_client import OllamaClient
        from creatorforge.media.comfyui import ComfyUIClient
        from creatorforge.media.openverse import OpenverseClient
        from creatorforge.media.subtitles import WhisperSubtitleEngine
        from creatorforge.media.tts import PiperCLIBackend, Qwen3TTSBackend
        from creatorforge.media.video_assembler import FFmpegAssembler
        from creatorforge.media.video_gen import (
            LTXVideoComfyAdapter,
            NullVideoGenAdapter,
            Wan21ComfyAdapter,
        )
        from creatorforge.research.searxng import SearXNGClient
        from creatorforge.research.trends import GoogleTrendsClient
        from creatorforge.youtube.client import YouTubeClient

        cfg = PluginConfig.from_yaml(config_path) if config_path else PluginConfig()
        reg = cls(config=cfg)
        reg.register("llm", "ollama", OllamaClient)
        reg.register("tts", "qwen3_tts", Qwen3TTSBackend)
        reg.register("tts", "piper", PiperCLIBackend)
        reg.register("image_gen", "comfyui_flux", ComfyUIClient)
        reg.register("video_gen", "null_video", NullVideoGenAdapter)
        reg.register("video_gen", "wan21", Wan21ComfyAdapter)
        reg.register("video_gen", "ltx_video", LTXVideoComfyAdapter)
        reg.register("subtitles", "faster_whisper", WhisperSubtitleEngine)
        reg.register("trends", "google_trends", GoogleTrendsClient)
        reg.register("search", "searxng", SearXNGClient)
        reg.register("stock_media", "openverse", OpenverseClient)
        reg.register("video_editor", "ffmpeg_nvenc", FFmpegAssembler)
        reg.register("publisher", "youtube_api", YouTubeClient)
        reg.register("knowledge_bridge", "lab_bridge", LABMcpClient)
        return reg
