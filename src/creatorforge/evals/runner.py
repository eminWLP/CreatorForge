"""Automated Golden Eval Runner scoring LLMs & prompt versions objectively."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from creatorforge.agents.pipeline_agents import ScriptwriterAgent
from creatorforge.agents.quality_scorer import TurkishQualityScorer
from creatorforge.agents.schemas import FactClaim, FactDossier
from creatorforge.ports.contracts import LLMPort


@dataclass(slots=True)
class EvalCaseResult:
    """Result for a single golden eval case."""

    case_id: str
    passed: bool
    quality_score: float
    latency_ms: float
    error: str = ""


@dataclass(slots=True)
class EvalReport:
    """Aggregate benchmark report across all golden cases."""

    model_name: str
    average_score: float
    pass_rate: float
    results: list[EvalCaseResult] = field(default_factory=list)


class EvalRunner:
    """Runs golden Turkish scriptwriting cases against any LLMPort candidate."""

    def __init__(self, golden_path: Path) -> None:
        self.golden_path = golden_path
        self.scorer = TurkishQualityScorer()

    def load_cases(self) -> list[dict[str, Any]]:
        raw = yaml.safe_load(self.golden_path.read_text(encoding="utf-8")) or {}
        return list(raw.get("cases", []))

    async def run(self, *, llm: LLMPort, model: str) -> EvalReport:
        cases = self.load_cases()
        agent = ScriptwriterAgent(llm, model=model)
        results: list[EvalCaseResult] = []

        for case in cases:
            t0 = time.perf_counter()
            dossier = FactDossier(
                topic=str(case["topic"]),
                summary=str(case["summary"]),
                claims=[FactClaim(claim=str(case["summary"]), source_url="https://example.org", confidence=0.95)],
            )
            try:
                draft = await agent.write_script(dossier=dossier, fmt=str(case.get("format", "short")))
                q = self.scorer.score_script(
                    hook=draft.hook,
                    body=" ".join(draft.body_paragraphs),
                    cta=draft.cta,
                )
                passed = q.score >= float(case.get("min_quality_score", 60.0))
                results.append(
                    EvalCaseResult(
                        case_id=str(case["id"]),
                        passed=passed,
                        quality_score=q.score,
                        latency_ms=round((time.perf_counter() - t0) * 1000, 1),
                    )
                )
            except (ValueError, RuntimeError, OSError) as exc:
                results.append(
                    EvalCaseResult(
                        case_id=str(case["id"]),
                        passed=False,
                        quality_score=0.0,
                        latency_ms=round((time.perf_counter() - t0) * 1000, 1),
                        error=str(exc),
                    )
                )

        avg = round(sum(r.quality_score for r in results) / len(results), 1) if results else 0.0
        rate = round(sum(1 for r in results if r.passed) / len(results), 2) if results else 0.0
        return EvalReport(model_name=model, average_score=avg, pass_rate=rate, results=results)
