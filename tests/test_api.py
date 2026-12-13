from pathlib import Path

from fastapi.testclient import TestClient

from creatorforge.api.app import create_app
from creatorforge.config import Settings


def test_api_health_models_projects_and_dashboard(tmp_path: Path) -> None:
    registry_path = Path(__file__).resolve().parents[1] / "config" / "model_registry.yaml"
    settings = Settings(db_path=tmp_path / "api.db", registry_path=registry_path)
    app = create_app(settings)
    client = TestClient(app)

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    models = client.get("/api/models")
    assert models.status_code == 200
    assert any(m["name"] == "qwen3:8b" for m in models.json())

    created = client.post("/api/projects", json={"name": "Tech TR", "niche": "AI"})
    assert created.status_code == 201
    pid = created.json()["id"]

    ep = client.post("/api/episodes", json={"project_id": pid, "title": "Ollama", "format": "short"})
    assert ep.status_code == 201

    dash = client.get("/")
    assert dash.status_code == 200
    assert "CreatorForge Studio" in dash.text
