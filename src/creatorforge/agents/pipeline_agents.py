"""Production AI agents powered by local Ollama models."""

from __future__ import annotations

from creatorforge.agents.schemas import (
    FactDossier,
    ScriptDraft,
    StoryboardPlan,
    TopicProposal,
    TopicProposalList,
)
from creatorforge.llm.ollama_client import OllamaClient
from creatorforge.research.searxng import SearchResult
from creatorforge.research.trends import TrendItem


class TrendAnalystAgent:
    """Scores Google Trends & niche signals into actionable YouTube topic proposals."""

    def __init__(self, llm: OllamaClient, model: str = "qwen3:4b") -> None:
        self.llm = llm
        self.model = model

    async def propose_topics(
        self,
        *,
        niche: str,
        trends: list[TrendItem],
        fmt: str = "short",
    ) -> list[TopicProposal]:
        trend_lines = "\n".join(
            f"- {t.title} (traffic: {t.approx_traffic})" for t in trends[:15]
        )
        prompt = (
            f"Niche: {niche}\nTarget format: {fmt}\n"
            f"Current Turkish trends:\n{trend_lines}\n\n"
            "Return 3 original, high-retention Turkish YouTube topic proposals with unique angles."
        )
        result = await self.llm.generate_json(
            model=self.model,
            prompt=prompt,
            schema_model=TopicProposalList,
            system="You are a Turkish YouTube growth strategist. Avoid generic clickbait or spam.",
        )
        return result.proposals


class FactCheckerAgent:
    """Synthesizes SearXNG results into a cited FactDossier."""

    def __init__(self, llm: OllamaClient, model: str = "qwen3:8b") -> None:
        self.llm = llm
        self.model = model

    async def verify_topic(self, topic: str, search_results: list[SearchResult]) -> FactDossier:
        evidence = "\n".join(
            f"[{i+1}] {r.title} ({r.url}): {r.snippet}" for i, r in enumerate(search_results[:8])
        )
        prompt = (
            f"Topic: {topic}\n\nWeb evidence:\n{evidence}\n\n"
            "Extract verified claims with exact source_url values from the evidence above."
        )
        return await self.llm.generate_json(
            model=self.model,
            prompt=prompt,
            schema_model=FactDossier,
            system="You are a strict fact-checker. Never invent URLs or unsupported claims.",
        )


class ScriptwriterAgent:
    """Writes engaging, natural Turkish YouTube scripts grounded in FactDossier."""

    def __init__(self, llm: OllamaClient, model: str = "qwen3:8b") -> None:
        self.llm = llm
        self.model = model

    async def write_script(
        self,
        *,
        dossier: FactDossier,
        fmt: str = "short",
        lessons: list[str] | None = None,
    ) -> ScriptDraft:
        lesson_block = ""
        if lessons:
            lesson_block = "Apply these past human-feedback lessons:\n" + "\n".join(
                f"- {lesson}" for lesson in lessons
            )
        target_sec = 55 if fmt == "short" else 240
        prompt = (
            f"Topic: {dossier.topic}\nSummary: {dossier.summary}\n"
            f"Target duration: ~{target_sec} seconds ({fmt}).\n"
            f"{lesson_block}\n"
            "Write a natural spoken Turkish script with a strong 3-second hook, clear pacing, and CTA."
        )
        return await self.llm.generate_json(
            model=self.model,
            prompt=prompt,
            schema_model=ScriptDraft,
            system="You are an expert Turkish YouTube scriptwriter. Write conversational, accurate Turkish.",
        )


class StoryboardDirectorAgent:
    """Converts a ScriptDraft into timed visual scenes for ComfyUI + Openverse."""

    def __init__(self, llm: OllamaClient, model: str = "qwen3:4b") -> None:
        self.llm = llm
        self.model = model

    async def plan_storyboard(
        self,
        *,
        script: ScriptDraft,
        fmt: str = "short",
    ) -> StoryboardPlan:
        aspect = "9:16" if fmt == "short" else "16:9"
        body_text = "\n".join(script.body_paragraphs)
        prompt = (
            f"Title: {script.title}\nAspect ratio: {aspect}\n"
            f"Hook: {script.hook}\nBody:\n{body_text}\nCTA: {script.cta}\n\n"
            "Split into 3-8 second visual scenes. Provide English Flux.1-schnell image prompts "
            "and concise Openverse stock queries."
        )
        return await self.llm.generate_json(
            model=self.model,
            prompt=prompt,
            schema_model=StoryboardPlan,
            system="You are a visual director planning dynamic, non-repetitive YouTube storyboards.",
        )
