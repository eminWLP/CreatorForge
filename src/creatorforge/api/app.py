"""FastAPI application and HTMX dashboard for CreatorForge."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import BackgroundTasks, FastAPI, Form, HTTPException, Request
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel

from creatorforge.agents.qa_auditor import PolicyQAAuditor
from creatorforge.bootstrap import build_orchestrator
from creatorforge.config import ModelRegistry, Settings, load_settings
from creatorforge.db.database import Database
from creatorforge.db.repositories import StudioRepository
from creatorforge.gpu.lease_manager import get_gpu_telemetry
from creatorforge.plugins.registry import PluginRegistry

TEMPLATES_DIR = Path(__file__).with_name("templates")


class ProjectCreate(BaseModel):
    name: str
    niche: str
    channel_handle: str = ""
    language: str = "tr"


class EpisodeCreate(BaseModel):
    project_id: int
    title: str
    format: str = "short"
    contains_synthetic_media: bool = False


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create and configure the CreatorForge FastAPI application."""
    cfg = settings or load_settings()
    db = Database(cfg.db_path)
    db.initialize()
    repo = StudioRepository(db)
    registry = ModelRegistry.from_yaml(cfg.registry_path)
    plugin_registry = PluginRegistry.build_default(cfg.registry_path.parent / "plugins.yaml")
    templates = Jinja2Templates(directory=str(TEMPLATES_DIR))

    app = FastAPI(title=cfg.app_name, version="0.2.0")
    app.state.settings = cfg
    app.state.db = db
    app.state.repo = repo
    app.state.registry = registry
    app.state.plugin_registry = plugin_registry

    @app.get("/health")
    def health() -> dict[str, Any]:
        gpu = get_gpu_telemetry()
        return {
            "status": "ok",
            "app": cfg.app_name,
            "gpu": {
                "name": gpu.name,
                "total_mb": gpu.total_mb,
                "used_mb": gpu.used_mb,
                "free_mb": gpu.free_mb,
                "available": gpu.available,
            },
        }

    @app.get("/api/models")
    def list_models() -> list[dict[str, Any]]:
        return [m.model_dump() for m in registry.list_all()]

    @app.get("/api/plugins")
    def list_plugins() -> dict[str, Any]:
        return {
            "active": plugin_registry.config.active_plugins,
            "available": plugin_registry.list_domains(),
            "lab_bridge": plugin_registry.config.lab_bridge,
        }

    @app.get("/api/projects")
    def list_projects() -> list[dict[str, Any]]:
        return repo.list_projects()

    @app.post("/api/projects", status_code=201)
    def create_project(payload: ProjectCreate) -> dict[str, Any]:
        pid = repo.create_project(
            name=payload.name,
            niche=payload.niche,
            channel_handle=payload.channel_handle,
            language=payload.language,
        )
        return {"id": pid}

    @app.get("/api/episodes")
    def list_episodes(project_id: int | None = None) -> list[dict[str, Any]]:
        return repo.list_episodes(project_id=project_id)

    @app.post("/api/episodes", status_code=201)
    def create_episode(payload: EpisodeCreate) -> dict[str, Any]:
        ep_id = repo.create_episode(
            project_id=payload.project_id,
            title=payload.title,
            fmt=payload.format,
            contains_synthetic_media=payload.contains_synthetic_media,
        )
        return {"id": ep_id}

    @app.post("/api/episodes/{episode_id}/approve/{gate}")
    def approve_gate(episode_id: int, gate: str) -> dict[str, str]:
        try:
            repo.approve_gate(episode_id, gate)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"status": "approved", "gate": gate}

    @app.post("/ui/projects")
    def ui_create_project(name: str = Form(...), niche: str = Form(...)) -> RedirectResponse:
        repo.create_project(name=name, niche=niche)
        return RedirectResponse(url="/", status_code=303)

    @app.post("/ui/episodes")
    def ui_create_episode(
        project_id: int = Form(...),
        title: str = Form(...),
        fmt: str = Form("short"),
        contains_synthetic_media: bool = Form(False),
    ) -> RedirectResponse:
        repo.create_episode(
            project_id=project_id,
            title=title,
            fmt=fmt,
            contains_synthetic_media=contains_synthetic_media,
        )
        return RedirectResponse(url="/", status_code=303)

    @app.post("/ui/episodes/{episode_id}/approve/{gate}")
    def ui_approve_gate(episode_id: int, gate: str) -> RedirectResponse:
        try:
            repo.approve_gate(episode_id, gate)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return RedirectResponse(url="/", status_code=303)

    @app.post("/ui/episodes/{episode_id}/script")
    def ui_save_script(
        episode_id: int,
        script_text: str = Form(...),
        lesson_note: str = Form(""),
    ) -> RedirectResponse:
        ep = repo.get_episode(episode_id)
        original = ep.get("script_text") or ""
        if original and original != script_text:
            fb_id = repo.record_feedback(
                episode_id=episode_id,
                gate_name="script",
                category="human_edit",
                original_text=original,
                corrected_text=script_text,
                notes=lesson_note,
            )
            if lesson_note.strip():
                repo.add_memory_lesson(
                    agent_role="scriptwriter",
                    lesson_text=lesson_note.strip(),
                    source_feedback_id=fb_id,
                )
        repo.update_episode_script(episode_id, script_text)
        return RedirectResponse(url="/", status_code=303)

    @app.get("/api/jobs")
    def list_jobs(limit: int = 20) -> list[dict[str, Any]]:
        return repo.list_jobs(limit=limit)

    @app.get("/api/jobs/{job_id}")
    def get_job(job_id: int) -> dict[str, Any]:
        try:
            return repo.get_job(job_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/episodes/{episode_id}/script-run", status_code=202)
    def trigger_scripting(episode_id: int, background_tasks: BackgroundTasks) -> dict[str, Any]:
        job_id = repo.create_job(episode_id=episode_id, stage="scripting", message="Queued scripting job")

        async def _run() -> None:
            repo.update_job(job_id, status="running", progress_pct=20, message="Fact-checking & drafting script")
            try:
                orch = build_orchestrator(cfg, repo=repo)
                await orch.run_scripting(episode_id=episode_id)
                repo.update_job(job_id, status="completed", progress_pct=100, message="Ready for Gate 2 review")
            except (PermissionError, RuntimeError, OSError, ValueError) as exc:
                repo.update_job(job_id, status="failed", progress_pct=0, error=str(exc))

        background_tasks.add_task(_run)
        return {"job_id": job_id, "status": "queued"}

    @app.get("/api/episodes/{episode_id}/qa")
    def episode_qa(episode_id: int) -> dict[str, Any]:
        qa = PolicyQAAuditor().audit_episode(repo, episode_id)
        return {"passed": qa.passed, "blockers": qa.blockers, "warnings": qa.warnings}

    @app.get("/", response_class=HTMLResponse)
    def dashboard(request: Request) -> HTMLResponse:
        auditor = PolicyQAAuditor()
        episodes = repo.list_episodes()
        qa_map = {ep["id"]: auditor.audit_episode(repo, ep["id"]) for ep in episodes}
        return templates.TemplateResponse(
            request=request,
            name="index.html",
            context={
                "gpu": get_gpu_telemetry(),
                "models": registry.list_all(),
                "projects": repo.list_projects(),
                "episodes": episodes,
                "qa_map": qa_map,
                "audits": repo.list_audit_logs(limit=15),
            },
        )

    return app
