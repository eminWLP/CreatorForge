"""Composition root wiring PluginRegistry, ModelRouter, VRAMLeaseManager, and StudioOrchestrator."""

from __future__ import annotations

from pathlib import Path

from creatorforge.agents.pipeline_agents import (
    FactCheckerAgent,
    ScriptwriterAgent,
    StoryboardDirectorAgent,
    TrendAnalystAgent,
)
from creatorforge.agents.qa_auditor import PolicyQAAuditor
from creatorforge.agents.quality_scorer import TurkishQualityScorer
from creatorforge.bridge.lab_client import LABMcpClient
from creatorforge.config import ModelRegistry, Settings, load_settings
from creatorforge.db.database import Database
from creatorforge.db.repositories import StudioRepository
from creatorforge.gpu.lease_manager import VRAMLeaseManager
from creatorforge.llm.ollama_client import OllamaClient
from creatorforge.llm.router import ModelRouter
from creatorforge.media.comfyui import ComfyUIClient
from creatorforge.media.openverse import OpenverseClient
from creatorforge.media.subtitles import WhisperSubtitleEngine
from creatorforge.media.thumbnails import ThumbnailABGenerator
from creatorforge.media.tts import PiperCLIBackend, Qwen3TTSBackend
from creatorforge.media.video_assembler import FFmpegAssembler
from creatorforge.media.video_gen import (
    LTXVideoComfyAdapter,
    NullVideoGenAdapter,
    Wan21ComfyAdapter,
)
from creatorforge.pipeline.orchestrator import StudioOrchestrator
from creatorforge.plugins.registry import PluginRegistry
from creatorforge.ports.contracts import TTSPort, VideoGenPort
from creatorforge.research.searxng import SearXNGClient
from creatorforge.research.trends import GoogleTrendsClient
from creatorforge.youtube.auth import YouTubeCredentialStore
from creatorforge.youtube.client import YouTubeClient


def build_orchestrator(
    settings: Settings | None = None,
    *,
    repo: StudioRepository | None = None,
    use_nvenc: bool = True,
) -> StudioOrchestrator:
    """Wire all CreatorForge modules into a ready-to-run StudioOrchestrator."""
    cfg = settings or load_settings()
    if repo is None:
        db = Database(cfg.db_path)
        db.initialize()
        repo = StudioRepository(db)

    model_registry = ModelRegistry.from_yaml(cfg.registry_path)
    plugin_registry = PluginRegistry.build_default(cfg.registry_path.parent / "plugins.yaml")
    lease_manager = VRAMLeaseManager(cfg.vram_budget_mb)
    router = ModelRouter(model_registry, default_vram_budget_mb=cfg.vram_budget_mb)

    llm = OllamaClient(
        base_url=cfg.ollama_base_url,
        lease_manager=lease_manager,
        registry=model_registry,
    )

    tts_name = plugin_registry.config.active_plugins.get("tts", "qwen3_tts")
    tts: TTSPort
    if tts_name == "piper":
        tts = PiperCLIBackend(
            onnx_model_path=cfg.data_dir / "models" / "piper" / "tr_TR-fahrettin-medium.onnx",
            registry=model_registry,
        )
    else:
        tts = Qwen3TTSBackend(registry=model_registry, lease_manager=lease_manager)

    vid_name = plugin_registry.config.active_plugins.get("video_gen", "null_video")
    video_gen: VideoGenPort
    if vid_name == "wan21":
        video_gen = Wan21ComfyAdapter(lease_manager=lease_manager, base_url=cfg.comfyui_base_url)
    elif vid_name == "ltx_video":
        video_gen = LTXVideoComfyAdapter(lease_manager=lease_manager, base_url=cfg.comfyui_base_url)
    else:
        video_gen = NullVideoGenAdapter()

    lab_cfg = plugin_registry.config.lab_bridge
    lab_client = LABMcpClient(
        command=str(lab_cfg.get("command", "lab")),
        args=list(lab_cfg.get("args", ["mcp-serve"])),
    )

    tokens = YouTubeCredentialStore().load("default")
    youtube = YouTubeClient(access_token=tokens.access_token if tokens else "")

    return StudioOrchestrator(
        repo=repo,
        trends=GoogleTrendsClient(),
        searxng=SearXNGClient(base_url=cfg.searxng_base_url),
        trend_agent=TrendAnalystAgent(llm, router=router),
        fact_agent=FactCheckerAgent(llm, router=router),
        script_agent=ScriptwriterAgent(llm, router=router),
        storyboard_agent=StoryboardDirectorAgent(llm, router=router),
        tts=tts,
        subtitles=WhisperSubtitleEngine(registry=model_registry, lease_manager=lease_manager),
        comfyui=ComfyUIClient(
            base_url=cfg.comfyui_base_url,
            registry=model_registry,
            lease_manager=lease_manager,
        ),
        assembler=FFmpegAssembler(use_nvenc=use_nvenc),
        qa_auditor=PolicyQAAuditor(),
        youtube=youtube,
        stock_media=OpenverseClient(),
        video_gen=video_gen,
        knowledge_bridge=lab_client,
        quality_scorer=TurkishQualityScorer(),
        thumbnail_gen=ThumbnailABGenerator(),
        work_dir=Path(cfg.data_dir) / "episodes",
    )
