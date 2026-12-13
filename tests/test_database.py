from pathlib import Path

import pytest

from creatorforge.db.database import Database
from creatorforge.db.repositories import StudioRepository


def test_project_episode_gates_and_asset_ledger(tmp_path: Path) -> None:
    db = Database(tmp_path / "test.db")
    db.initialize()
    repo = StudioRepository(db)

    pid = repo.create_project("Bilim TR", "Popüler Bilim", "@bilimtr", "tr")
    ep_id = repo.create_episode(pid, "Kara Delikler", fmt="short", contains_synthetic_media=True)

    episodes = repo.list_episodes(pid)
    assert len(episodes) == 1
    assert episodes[0]["topic_approved"] == 0
    assert episodes[0]["contains_synthetic_media"] == 1

    repo.approve_gate(ep_id, "topic")
    repo.approve_gate(ep_id, "script")
    repo.approve_gate(ep_id, "publish")
    updated = repo.list_episodes(pid)[0]
    assert (updated["topic_approved"], updated["script_approved"], updated["publish_approved"]) == (1, 1, 1)

    repo.register_asset(
        episode_id=ep_id,
        asset_type="image",
        file_path="data/space.jpg",
        source_provider="openverse",
        license_type="CC-BY-4.0",
        commercial_safe=True,
        attribution_text="Photo by NASA via Openverse (CC BY 4.0)",
        source_url="https://openverse.org/example",
    )
    assert repo.get_episode_attributions(ep_id) == ["Photo by NASA via Openverse (CC BY 4.0)"]

    with pytest.raises(ValueError, match="non-commercial"):
        repo.register_asset(
            episode_id=ep_id,
            asset_type="audio",
            file_path="data/bad.wav",
            source_provider="xtts",
            license_type="CPML",
            commercial_safe=False,
        )
