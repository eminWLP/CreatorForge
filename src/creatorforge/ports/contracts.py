"""Strict Protocol interfaces decoupling CreatorForge orchestration from concrete adapters."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Protocol, TypeVar

from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)


class LLMPort(Protocol):
    async def generate_json(
        self,
        *,
        model: str,
        prompt: str,
        schema_model: type[T],
        system: str = "",
        num_ctx: int = 8192,
        unload_after: bool = True,
    ) -> T: ...


class TTSPort(Protocol):
    async def synthesize(self, text: str, output_path: Path, ref_audio: Path | None = None) -> Any: ...


class ImageGenPort(Protocol):
    async def generate_image(
        self, *, prompt: str, output_path: Path, width: int = 1024, height: int = 1024, seed: int = 42
    ) -> Path: ...


class VideoGenPort(Protocol):
    async def generate_clip(
        self,
        *,
        prompt: str,
        output_path: Path,
        image_path: Path | None = None,
        duration_sec: float = 4.0,
        aspect_ratio: str = "9:16",
    ) -> Path | None: ...


class SubtitlePort(Protocol):
    async def transcribe(self, audio_path: Path, language: str = "tr") -> list[Any]: ...


class TrendPort(Protocol):
    async def fetch_trending(self, geo: str = "TR", limit: int = 20) -> list[Any]: ...


class SearchPort(Protocol):
    async def search(
        self, query: str, *, language: str = "tr-TR", categories: str = "general", limit: int = 8
    ) -> list[Any]: ...


class StockMediaPort(Protocol):
    async def search_images(self, query: str, limit: int = 5) -> list[Any]: ...
    async def search_audio(self, query: str, limit: int = 5) -> list[Any]: ...


class VideoEditorPort(Protocol):
    def build_ken_burns_cmd(
        self, *, image_path: Path, output_path: Path, duration_sec: float, aspect_ratio: str = "9:16", fps: int = 30
    ) -> list[str]: ...
    def build_final_mix_cmd(
        self,
        *,
        concat_list_path: Path,
        voiceover_path: Path,
        output_path: Path,
        music_path: Path | None = None,
        subtitles_ass_path: Path | None = None,
    ) -> list[str]: ...
    def run(self, cmd: list[str]) -> None: ...


class PublisherPort(Protocol):
    async def upload_video(
        self,
        *,
        repo: Any,
        episode_id: int,
        video_path: Path,
        title: str,
        description: str,
        tags: list[str],
        privacy_status: str = "private",
    ) -> str: ...


class KnowledgeBridgePort(Protocol):
    async def get_system_status(self) -> dict[str, Any]: ...
    async def query_second_brain(self, vault_id: str, prompt: str) -> dict[str, Any]: ...
    async def analyze_studio_logs(self, log_path: str) -> dict[str, Any]: ...
