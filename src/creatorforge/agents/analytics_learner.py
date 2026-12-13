"""Performance-based self-improvement: converts YouTube Analytics into FTS5 lessons."""

from __future__ import annotations

from creatorforge.db.repositories import StudioRepository
from creatorforge.youtube.client import VideoAnalytics


class AnalyticsLearner:
    """Translates own-channel retention & view metrics into retrieval-ready lessons."""

    def __init__(self, target_retention_pct: float = 55.0) -> None:
        self.target_retention_pct = target_retention_pct

    def evaluate_and_learn(
        self,
        *,
        repo: StudioRepository,
        episode_id: int,
        analytics: VideoAnalytics,
    ) -> list[str]:
        """Record lessons in SQLite FTS5 based on actual YouTube performance."""
        ep = repo.get_episode(episode_id)
        created_lessons: list[str] = []

        if analytics.average_view_percentage < self.target_retention_pct:
            lesson = (
                f"'{ep['title']}' ({ep['format']}) videosunda elde tutma %{analytics.average_view_percentage:.1f} "
                f"kaldı (hedef %{self.target_retention_pct:.0f}). İlk 3 saniye kancasını ve görsel değişim hızını artır."
            )
            repo.add_memory_lesson(agent_role="scriptwriter", lesson_text=lesson, confidence=0.9)
            created_lessons.append(lesson)
        else:
            lesson = (
                f"'{ep['title']}' ({ep['format']}) videosu %{analytics.average_view_percentage:.1f} "
                "elde tutma ile başarılı oldu; bu anlatım temposunu ve kanca yapısını koru."
            )
            repo.add_memory_lesson(agent_role="scriptwriter", lesson_text=lesson, confidence=0.95)
            created_lessons.append(lesson)

        return created_lessons
