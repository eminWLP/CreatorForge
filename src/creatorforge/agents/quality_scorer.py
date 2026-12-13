"""Turkish script quality scoring for retention, fluency, and anti-repetition."""

from __future__ import annotations

import re
from dataclasses import dataclass, field


@dataclass(slots=True)
class ScriptQualityScore:
    """Structured quality assessment (0-100) for a Turkish video script."""

    score: float
    details: dict[str, float]
    suggestions: list[str] = field(default_factory=list)


class TurkishQualityScorer:
    """Evaluates Turkish scripts across hook punchiness, pacing, lexical diversity, and CTA."""

    def score_script(self, *, hook: str, body: str, cta: str) -> ScriptQualityScore:
        suggestions: list[str] = []

        # 1. Hook punchiness (25 pts): 5-18 words, question or strong curiosity trigger
        hook_words = hook.strip().split()
        hook_score = 25.0 if 5 <= len(hook_words) <= 18 else 14.0
        if "?" in hook or "!" in hook:
            hook_score = min(25.0, hook_score + 3.0)
        if len(hook_words) > 22:
            suggestions.append("Hook (ilk 3 saniye) çok uzun; 15 kelimenin altına indir.")

        # 2. Sentence pacing (25 pts): ideal average 8-16 words/sentence for spoken Turkish
        sentences = [s.strip() for s in re.split(r"[.!?]+", body) if s.strip()]
        avg_len = (sum(len(s.split()) for s in sentences) / len(sentences)) if sentences else 0.0
        pacing_score = 25.0 if 7.0 <= avg_len <= 17.0 else 15.0
        if avg_len > 20.0:
            suggestions.append("Cümleler seslendirme için uzun; 10-15 kelimelik cümlelere böl.")

        # 3. Lexical diversity / anti-repetition (30 pts)
        all_words = [w.lower() for w in re.findall(r"\b\w+\b", f"{hook} {body}")]
        diversity = (len(set(all_words)) / len(all_words)) if all_words else 0.0
        diversity_score = round(min(30.0, diversity * 45.0), 1)
        if diversity < 0.45:
            suggestions.append("Kelime tekrarı yüksek; eş anlamlı Türkçe ifadeler kullan.")

        # 4. CTA clarity (20 pts)
        cta_score = 20.0 if len(cta.strip().split()) >= 2 else 8.0
        if cta_score < 20.0:
            suggestions.append("Video sonuna net bir etkileşim çağrısı (CTA) ekle.")

        total = round(hook_score + pacing_score + diversity_score + cta_score, 1)
        return ScriptQualityScore(
            score=min(100.0, total),
            details={
                "hook": hook_score,
                "pacing": pacing_score,
                "diversity": diversity_score,
                "cta": cta_score,
            },
            suggestions=suggestions,
        )
