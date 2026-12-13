"""Production AI agents powered by declarative prompt profiles & ModelRouter."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from creatorforge.agents.schemas import (
    FactDossier,
    ScriptDraft,
    StoryboardPlan,
    TopicProposal,
    TopicProposalList,
)
from creatorforge.llm.router import ModelRouter
from creatorforge.ports.contracts import LLMPort
from creatorforge.research.searxng import SearchResult
from creatorforge.research.trends import TrendItem

DEFAULT_PROMPTS_PATH = Path(__file__).resolve().parents[3] / "config" / "prompts" / "agents.yaml"


def load_prompt_profiles(path: Path = DEFAULT_PROMPTS_PATH) -> dict[str, dict[str, Any]]:
    """Load declarative prompt profiles from YAML."""
    if not path.exists():
        return {}
    return dict(yaml.safe_load(path.read_text(encoding="utf-8")) or {})


class _BaseAgent:
    def __init__(
        self,
        llm: LLMPort,
        model: str | None = None,
        *,
        router: ModelRouter | None = None,
        prompts_path: Path = DEFAULT_PROMPTS_PATH,
    ) -> None:
        self.llm = llm
        self.explicit_model = model
        self.router = router
        self.profiles = load_prompt_profiles(prompts_path)

    def _resolve_model(self, role: str, fallback_model: str) -> tuple[str, int]:
        if self.explicit_model is not None:
            return self.explicit_model, 8192
        capability = str(self.profiles.get(role, {}).get("capability", "structured_fast"))
        if self.router is not None:
            decision = self.router.select(capability)
            return decision.model_name, decision.num_ctx
        return fallback_model, 8192


class TrendAnalystAgent(_BaseAgent):
    """Scores Google Trends & niche signals into actionable YouTube topic proposals."""

    async def propose_topics(
        self,
        *,
        niche: str,
        trends: list[TrendItem],
        fmt: str = "short",
    ) -> list[TopicProposal]:
        trend_lines = "\n".join(f"- {t.title} (traffic: {t.approx_traffic})" for t in trends[:15])
        prof = self.profiles.get("trend_analyst", {})
        template = str(
            prof.get(
                "template",
                "Niche: {niche}\nTarget format: {fmt}\nCurrent Turkish trends:\n{trend_lines}\n\n"
                "Return 3 original, high-retention Turkish YouTube topic proposals with unique angles.",
            )
        )
        prompt = template.format(niche=niche, fmt=fmt, trend_lines=trend_lines)
        model, num_ctx = self._resolve_model("trend_analyst", "qwen3:4b")
        result = await self.llm.generate_json(
            model=model,
            prompt=prompt,
            schema_model=TopicProposalList,
            system=str(prof.get("system", "You are a Turkish YouTube growth strategist.")),
            num_ctx=num_ctx,
        )
        return result.proposals


class FactCheckerAgent(_BaseAgent):
    """Synthesizes SearXNG results into a cited FactDossier."""

    async def verify_topic(self, topic: str, search_results: list[SearchResult]) -> FactDossier:
        evidence = "\n".join(
            f"[{i+1}] {r.title} ({r.url}): {r.snippet}" for i, r in enumerate(search_results[:8])
        )
        prof = self.profiles.get("fact_checker", {})
        template = str(
            prof.get(
                "template",
                "Topic: {topic}\n\nWeb evidence:\n{evidence}\n\n"
                "Extract verified claims with exact source_url values from the evidence above.",
            )
        )
        prompt = template.format(topic=topic, evidence=evidence)
        model, num_ctx = self._resolve_model("fact_checker", "qwen3:8b")
        return await self.llm.generate_json(
            model=model,
            prompt=prompt,
            schema_model=FactDossier,
            system=str(prof.get("system", "You are a strict fact-checker.")),
            num_ctx=num_ctx,
        )


class ScriptwriterAgent(_BaseAgent):
    """Writes engaging, natural Turkish YouTube scripts grounded in FactDossier."""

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
        prof = self.profiles.get("scriptwriter", {})
        template = str(
            prof.get(
                "template",
                "Topic: {topic}\nSummary: {summary}\nTarget duration: ~{target_sec} seconds ({fmt}).\n"
                "{lesson_block}\nWrite a natural spoken Turkish script with a strong 3-second hook, clear pacing, and CTA.",
            )
        )
        prompt = template.format(
            topic=dossier.topic,
            summary=dossier.summary,
            target_sec=target_sec,
            fmt=fmt,
            lesson_block=lesson_block,
        )
        model, num_ctx = self._resolve_model("scriptwriter", "qwen3:8b")
        return await self.llm.generate_json(
            model=model,
            prompt=prompt,
            schema_model=ScriptDraft,
            system=str(prof.get("system", "You are an expert Turkish YouTube scriptwriter.")),
            num_ctx=num_ctx,
        )


class StoryboardDirectorAgent(_BaseAgent):
    """Converts a ScriptDraft into timed visual scenes for ComfyUI + Openverse."""

    async def plan_storyboard(
        self,
        *,
        script: ScriptDraft,
        fmt: str = "short",
    ) -> StoryboardPlan:
        aspect = "9:16" if fmt == "short" else "16:9"
        body_text = "\n".join(script.body_paragraphs)
        prof = self.profiles.get("storyboard_director", {})
        template = str(
            prof.get(
                "template",
                "Title: {title}\nAspect ratio: {aspect}\nHook: {hook}\nBody:\n{body_text}\nCTA: {cta}\n\n"
                "Split into 3-8 second visual scenes. Provide English Flux.1-schnell image prompts and concise Openverse stock queries.",
            )
        )
        prompt = template.format(
            title=script.title,
            aspect=aspect,
            hook=script.hook,
            body_text=body_text,
            cta=script.cta,
        )
        model, num_ctx = self._resolve_model("storyboard_director", "qwen3:4b")
        return await self.llm.generate_json(
            model=model,
            prompt=prompt,
            schema_model=StoryboardPlan,
            system=str(prof.get("system", "You are a visual director planning dynamic YouTube storyboards.")),
            num_ctx=num_ctx,
        )
