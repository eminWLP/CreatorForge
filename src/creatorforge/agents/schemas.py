"""Strict Pydantic data contracts for CreatorForge agents."""

from __future__ import annotations

from pydantic import BaseModel, Field


class TopicProposal(BaseModel):
    """Candidate YouTube topic scored by the TrendAnalystAgent."""

    title: str
    angle: str
    format: str = Field(pattern="^(short|long)$")
    score: float = Field(ge=0.0, le=10.0)
    rationale: str


class TopicProposalList(BaseModel):
    """Wrapper list for structured JSON output from Ollama."""

    proposals: list[TopicProposal]


class FactClaim(BaseModel):
    """A verified factual claim with a cited source URL."""

    claim: str
    source_url: str
    confidence: float = Field(ge=0.0, le=1.0)


class FactDossier(BaseModel):
    """Verified research brief passed to the ScriptwriterAgent."""

    topic: str
    summary: str
    claims: list[FactClaim]


class ScriptDraft(BaseModel):
    """Turkish video script with hook, body, and CTA."""

    title: str
    hook: str
    body_paragraphs: list[str]
    cta: str
    estimated_duration_sec: int = Field(ge=15, le=1800)


class StoryboardScenePlan(BaseModel):
    """Single visual & narration beat in a storyboard."""

    scene_index: int = Field(ge=1)
    narration_text: str
    visual_prompt: str
    openverse_query: str
    duration_sec: float = Field(gt=0.5, le=30.0)


class StoryboardPlan(BaseModel):
    """Complete visual plan for an episode."""

    episode_title: str
    aspect_ratio: str = Field(pattern="^(9:16|16:9)$")
    contains_synthetic_media: bool
    scenes: list[StoryboardScenePlan]


class PublishingPackage(BaseModel):
    """SEO metadata and 3 title/thumbnail variants for YouTube Test & Compare."""

    title_variants: list[str] = Field(min_length=1, max_length=3)
    description: str
    tags: list[str]
    contains_synthetic_media: bool
