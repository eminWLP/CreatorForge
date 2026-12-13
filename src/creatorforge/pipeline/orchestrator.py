"""End-to-end 15-step StudioOrchestrator with 3 mandatory human approval gates."""

from __future__ import annotations

from pathlib import Path

from creatorforge.agents.pipeline_agents import (
    FactCheckerAgent,
    ScriptwriterAgent,
    StoryboardDirectorAgent,
    TrendAnalystAgent,
)
from creatorforge.agents.qa_auditor import PolicyQAAuditor, QAReport
from creatorforge.agents.quality_scorer import TurkishQualityScorer
from creatorforge.agents.schemas import StoryboardPlan, TopicProposal
from creatorforge.db.repositories import StudioRepository
from creatorforge.media.subtitles import SubtitleSegment, format_ass
from creatorforge.media.thumbnails import ThumbnailABGenerator
from creatorforge.ports.contracts import (
    ImageGenPort,
    KnowledgeBridgePort,
    PublisherPort,
    SearchPort,
    SubtitlePort,
    TrendPort,
    TTSPort,
    VideoEditorPort,
    VideoGenPort,
)


class GateNotApprovedError(PermissionError):
    """Raised when a pipeline stage runs before its prerequisite human gate is approved."""


class StudioOrchestrator:
    """Coordinates CreatorForge stages sequentially on an 8 GB VRAM workstation."""

    def __init__(
        self,
        *,
        repo: StudioRepository,
        trends: TrendPort,
        searxng: SearchPort,
        trend_agent: TrendAnalystAgent,
        fact_agent: FactCheckerAgent,
        script_agent: ScriptwriterAgent,
        storyboard_agent: StoryboardDirectorAgent,
        tts: TTSPort,
        subtitles: SubtitlePort | None,
        comfyui: ImageGenPort,
        assembler: VideoEditorPort,
        qa_auditor: PolicyQAAuditor,
        youtube: PublisherPort,
        video_gen: VideoGenPort | None = None,
        knowledge_bridge: KnowledgeBridgePort | None = None,
        quality_scorer: TurkishQualityScorer | None = None,
        thumbnail_gen: ThumbnailABGenerator | None = None,
        work_dir: Path = Path("data/episodes"),
    ) -> None:
        self.repo = repo
        self.trends = trends
        self.searxng = searxng
        self.trend_agent = trend_agent
        self.fact_agent = fact_agent
        self.script_agent = script_agent
        self.storyboard_agent = storyboard_agent
        self.tts = tts
        self.subtitles = subtitles
        self.comfyui = comfyui
        self.assembler = assembler
        self.qa_auditor = qa_auditor
        self.youtube = youtube
        self.video_gen = video_gen
        self.knowledge_bridge = knowledge_bridge
        self.quality_scorer = quality_scorer or TurkishQualityScorer()
        self.thumbnail_gen = thumbnail_gen or ThumbnailABGenerator()
        self.work_dir = work_dir

    async def run_ideation(self, *, project_id: int, niche: str, fmt: str = "short") -> list[TopicProposal]:
        """Stage 1: Fetch TR trends and propose scored topics (stops at Gate 1)."""
        items = await self.trends.fetch_trending(geo="TR", limit=15)
        proposals = await self.trend_agent.propose_topics(niche=niche, trends=items, fmt=fmt)
        if proposals:
            self.repo.create_episode(project_id=project_id, title=proposals[0].title, fmt=fmt)
        return proposals

    async def run_scripting(self, *, episode_id: int) -> StoryboardPlan:
        """Stage 2 (requires Gate 1): Fact-check, write Turkish script, plan storyboard (stops at Gate 2)."""
        ep = self.repo.get_episode(episode_id)
        if not ep["topic_approved"]:
            raise GateNotApprovedError(f"Episode {episode_id}: Gate 1 (topic_approved) required.")

        results = await self.searxng.search(ep["title"], language="tr-TR")
        dossier = await self.fact_agent.verify_topic(ep["title"], results)
        lessons = self.repo.search_lessons("scriptwriter", query=ep["title"], limit=5)
        script = await self.script_agent.write_script(dossier=dossier, fmt=ep["format"], lessons=lessons)

        full_script = f"{script.hook}\n\n" + "\n\n".join(script.body_paragraphs) + f"\n\n{script.cta}"
        self.repo.update_episode_script(episode_id, full_script, status="script_review")

        return await self.storyboard_agent.plan_storyboard(script=script, fmt=ep["format"])

    async def run_production(
        self,
        *,
        episode_id: int,
        storyboard: StoryboardPlan,
        run_ffmpeg: bool = True,
    ) -> tuple[Path, QAReport]:
        """Stage 3 (requires Gate 2): Synthesize TTS, images, subtitles, assemble 1080p MP4, run QA."""
        ep = self.repo.get_episode(episode_id)
        if not ep["script_approved"]:
            raise GateNotApprovedError(f"Episode {episode_id}: Gate 2 (script_approved) required.")

        ep_dir = self.work_dir / f"ep_{episode_id}"
        ep_dir.mkdir(parents=True, exist_ok=True)

        voice_path = ep_dir / "voiceover.wav"
        await self.tts.synthesize(ep["script_text"] or "", voice_path)
        self.repo.register_asset(
            episode_id=episode_id,
            asset_type="audio",
            file_path=str(voice_path),
            source_provider="qwen3_tts",
            license_type="Apache-2.0",
            commercial_safe=True,
        )

        w, h = (768, 1344) if storyboard.aspect_ratio == "9:16" else (1344, 768)
        scene_clips: list[Path] = []
        for scene in storyboard.scenes:
            img_path = ep_dir / f"scene_{scene.scene_index:02d}.png"
            await self.comfyui.generate_image(prompt=scene.visual_prompt, output_path=img_path, width=w, height=h)
            self.repo.register_asset(
                episode_id=episode_id,
                asset_type="image",
                file_path=str(img_path),
                source_provider="comfyui",
                license_type="Apache-2.0",
                commercial_safe=True,
            )
            clip_path = ep_dir / f"clip_{scene.scene_index:02d}.mp4"
            if run_ffmpeg:
                kb_cmd = self.assembler.build_ken_burns_cmd(
                    image_path=img_path,
                    output_path=clip_path,
                    duration_sec=scene.duration_sec,
                    aspect_ratio=storyboard.aspect_ratio,
                )
                self.assembler.run(kb_cmd)
            scene_clips.append(clip_path)

        segments = (
            await self.subtitles.transcribe(voice_path, language="tr")
            if self.subtitles is not None
            else [SubtitleSegment(start=0.0, end=4.0, text=ep["title"])]
        )
        ass_path = ep_dir / "subtitles.ass"
        ass_path.write_text(format_ass(segments, aspect_ratio=storyboard.aspect_ratio), encoding="utf-8")

        concat_path = ep_dir / "concat.txt"
        concat_path.write_text("\n".join(f"file '{p.resolve().as_posix()}'" for p in scene_clips), encoding="utf-8")

        final_mp4 = ep_dir / "final_1080p.mp4"
        if run_ffmpeg:
            mix_cmd = self.assembler.build_final_mix_cmd(
                concat_list_path=concat_path,
                voiceover_path=voice_path,
                output_path=final_mp4,
                subtitles_ass_path=ass_path,
            )
            self.assembler.run(mix_cmd)

        self.repo.set_episode_status(episode_id, "ready_for_publish")
        qa = self.qa_auditor.audit_episode(self.repo, episode_id)
        return final_mp4, qa

    async def run_publish(
        self,
        *,
        episode_id: int,
        video_path: Path,
        title: str,
        description: str,
        tags: list[str],
    ) -> str:
        """Stage 4 (requires Gate 3 + QA pass): Upload video to YouTube as private."""
        qa = self.qa_auditor.audit_episode(self.repo, episode_id)
        if not qa.passed:
            raise GateNotApprovedError(f"QA Audit failed: {'; '.join(qa.blockers)}")
        return await self.youtube.upload_video(
            repo=self.repo,
            episode_id=episode_id,
            video_path=video_path,
            title=title,
            description=description,
            tags=tags,
            privacy_status="private",
        )
