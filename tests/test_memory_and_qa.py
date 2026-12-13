from pathlib import Path

from creatorforge.agents.qa_auditor import PolicyQAAuditor
from creatorforge.db.database import Database
from creatorforge.db.repositories import StudioRepository


def test_fts5_memory_prompt_rollback_and_qa(tmp_path: Path) -> None:
    db = Database(tmp_path / "mem.db")
    db.initialize()
    repo = StudioRepository(db)

    v1 = repo.create_prompt_version(
        agent_role="scriptwriter", version_tag="v1", template_text="İlk şablon", eval_score=0.7, activate=True
    )
    v2 = repo.create_prompt_version(
        agent_role="scriptwriter", version_tag="v2", template_text="Yeni şablon", eval_score=0.9, activate=True
    )
    assert repo.get_active_prompt_version("scriptwriter")["id"] == v2
    repo.activate_prompt_version(v1)
    assert repo.get_active_prompt_version("scriptwriter")["id"] == v1

    pid = repo.create_project("Tarih", "Tarih")
    ep_id = repo.create_episode(pid, "Göbeklitepe", fmt="short", contains_synthetic_media=True)
    fb_id = repo.record_feedback(ep_id, "script", "tone", "Eski metin", "Yeni metin", "Kısa cümle")
    repo.add_memory_lesson(
        agent_role="scriptwriter",
        lesson_text="Göbeklitepe gibi arkeoloji videolarında ilk 3 saniyede soru sor.",
        source_feedback_id=fb_id,
    )
    lessons = repo.search_lessons("scriptwriter", query="arkeoloji")
    assert len(lessons) == 1
    assert "3 saniye" in lessons[0]

    auditor = PolicyQAAuditor()
    qa_fail = auditor.audit_episode(repo, ep_id)
    assert qa_fail.passed is False
    assert len(qa_fail.blockers) >= 3

    repo.update_episode_script(
        ep_id,
        " ".join(["kelime"] * 30),
    )
    repo.approve_gate(ep_id, "topic")
    repo.approve_gate(ep_id, "script")
    qa_pass = auditor.audit_episode(repo, ep_id)
    assert qa_pass.passed is True
