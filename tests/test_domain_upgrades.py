from pathlib import Path

from PIL import Image

from creatorforge.agents.analytics_learner import AnalyticsLearner
from creatorforge.agents.quality_scorer import TurkishQualityScorer
from creatorforge.db.database import Database
from creatorforge.db.repositories import StudioRepository
from creatorforge.media.subtitles import WordTiming, format_karaoke_ass
from creatorforge.media.thumbnails import ThumbnailABGenerator
from creatorforge.youtube.client import VideoAnalytics


def test_turkish_quality_scorer() -> None:
    scorer = TurkishQualityScorer()
    good = scorer.score_script(
        hook="Evrenin en büyük sırrını hiç merak ettin mi?",
        body="Kara delikler ışığı bile hapseder. Bilim insanları bunu yıllardır inceliyor. Yeni teleskoplar gerçeği ortaya çıkardı.",
        cta="Daha fazlası için abone ol!",
    )
    assert good.score >= 80.0

    weak = scorer.score_script(
        hook="Merhaba",
        body="test test test test test test test test test test test test test test test test test test test test test test.",
        cta="ok",
    )
    assert weak.score < good.score
    assert len(weak.suggestions) >= 1


def test_karaoke_ass_and_thumbnail_ab_variants(tmp_path: Path) -> None:
    ass = format_karaoke_ass(
        [
            WordTiming("Merhaba", 0.0, 0.5),
            WordTiming("dünya", 0.5, 1.1),
        ],
        aspect_ratio="9:16",
    )
    assert "{\\k50}Merhaba" in ass
    assert "{\\k60}dünya" in ass

    gen = ThumbnailABGenerator()
    variants = gen.generate_variants(
        output_dir=tmp_path / "thumbs",
        headlines=["KARA DELİK SIRRI", "BİLİM BUNU AÇIKLADI", "EVRENİN SINIRI"],
    )
    assert len(variants) == 3
    for v in variants:
        assert v.image_path.exists()
        with Image.open(v.image_path) as im:
            assert im.size == (1280, 720)


def test_analytics_learner_writes_fts5_lessons(tmp_path: Path) -> None:
    db = Database(tmp_path / "learn.db")
    db.initialize()
    repo = StudioRepository(db)
    pid = repo.create_project("Bilim", "Bilim")
    ep_id = repo.create_episode(pid, "Kara Delik")

    learner = AnalyticsLearner(target_retention_pct=60.0)
    lessons = learner.evaluate_and_learn(
        repo=repo,
        episode_id=ep_id,
        analytics=VideoAnalytics(
            video_id="yt1",
            views=500,
            estimated_minutes_watched=120.0,
            average_view_duration_sec=20.0,
            average_view_percentage=42.5,
        ),
    )
    assert len(lessons) == 1
    assert "42.5" in lessons[0]
    found = repo.search_lessons("scriptwriter", query="kanca")
    assert len(found) == 1
