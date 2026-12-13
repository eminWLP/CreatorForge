"""Typer CLI for CreatorForge."""

from __future__ import annotations

import asyncio
import shutil
from pathlib import Path

import httpx
import typer
import uvicorn

from creatorforge.config import ModelRegistry, load_settings
from creatorforge.db.database import Database
from creatorforge.evals.runner import EvalRunner
from creatorforge.gpu.lease_manager import get_gpu_telemetry
from creatorforge.llm.ollama_client import OllamaClient
from creatorforge.llm.router import ModelRouter
from creatorforge.mcp.server import main as mcp_main
from creatorforge.plugins.registry import PluginRegistry

app = typer.Typer(help="CreatorForge: Local-first AI YouTube studio CLI.")


@app.command("init-db")
def init_db() -> None:
    """Initialize the local SQLite database."""
    cfg = load_settings()
    db = Database(cfg.db_path)
    db.initialize()
    typer.echo(f"Initialized database at {cfg.db_path}")


@app.command("doctor")
def doctor() -> None:
    """Check GPU VRAM, Ollama, FFmpeg, and Model Registry status."""
    cfg = load_settings()
    gpu = get_gpu_telemetry()
    typer.echo(f"GPU: {gpu.name} ({gpu.free_mb} MB free / {gpu.total_mb} MB total)" if gpu.available else "GPU: unavailable")

    ffmpeg_path = shutil.which("ffmpeg")
    typer.echo(f"FFmpeg: {ffmpeg_path or 'MISSING (install via winget install Gyan.FFmpeg)'}")

    try:
        r = httpx.get(f"{cfg.ollama_base_url}/api/tags", timeout=3.0)
        models = [m["name"] for m in r.json().get("models", [])]
        typer.echo(f"Ollama: running ({len(models)} models pulled)")
    except (httpx.HTTPError, ValueError):
        typer.echo(f"Ollama: not reachable at {cfg.ollama_base_url}")

    registry = ModelRegistry.from_yaml(cfg.registry_path)
    safe_count = sum(1 for m in registry.list_all() if m.commercial_safe)
    typer.echo(f"Model Registry: {safe_count} commercial-safe, {len(registry.list_all()) - safe_count} blocked")

    plugins = PluginRegistry.build_default(cfg.registry_path.parent / "plugins.yaml")
    typer.echo(f"Plugins: {len(plugins.list_domains())} domains registered")
    typer.echo(f"LocalAgentBridge: {'configured' if shutil.which('lab') else 'not on PATH (optional)'}")


@app.command("mcp-serve")
def mcp_serve() -> None:
    """Start CreatorForge MCP STDIO server for LocalAgentBridge and host agents."""
    mcp_main()


@app.command("eval")
def run_eval(
    model: str = typer.Option("", help="Explicit Ollama model name; defaults to ModelRouter selection."),
    golden_path: str = typer.Option("evals/golden_cases.yaml", help="Path to golden cases YAML."),
) -> None:
    """Benchmark an LLM model against golden Turkish YouTube test cases."""
    cfg = load_settings()
    registry = ModelRegistry.from_yaml(cfg.registry_path)
    target_model = model or ModelRouter(registry).select("turkish_script").model_name
    runner = EvalRunner(Path(golden_path))
    llm = OllamaClient(base_url=cfg.ollama_base_url, registry=registry)
    report = asyncio.run(runner.run(llm=llm, model=target_model))
    typer.echo(
        f"Eval [{report.model_name}]: avg_score={report.average_score}, pass_rate={report.pass_rate * 100:.0f}%"
    )


@app.command("promote-prompt")
def promote_prompt(
    role: str = typer.Option("scriptwriter", help="Agent role in prompt_versions."),
    version_tag: str = typer.Option(..., help="Candidate version tag."),
    eval_score: float = typer.Option(..., help="Measured eval_score (0-100) from `creatorforge eval`."),
) -> None:
    """Promote a candidate prompt version only if it beats the currently active eval_score."""
    cfg = load_settings()
    db = Database(cfg.db_path)
    db.initialize()
    from creatorforge.db.repositories import StudioRepository

    repo = StudioRepository(db)
    active = repo.get_active_prompt_version(role)
    current_best = float(active["eval_score"] or 0.0) if active else 0.0
    if eval_score <= current_best:
        typer.echo(f"Rejected: candidate {eval_score:.1f} <= active {current_best:.1f}")
        raise typer.Exit(code=1)
    pv_id = repo.create_prompt_version(
        agent_role=role,
        version_tag=version_tag,
        template_text=f"Promoted from eval score {eval_score:.1f}",
        eval_score=eval_score,
        activate=True,
    )
    typer.echo(f"Promoted {role} -> {version_tag} (id={pv_id}, score={eval_score:.1f})")


@app.command("youtube-auth")
def youtube_auth(
    account: str = typer.Option("default", help="Keyring account label."),
    client_id: str = typer.Option(..., prompt=True, help="Google OAuth2 Desktop client_id."),
    client_secret: str = typer.Option(..., prompt=True, hide_input=True, help="Google OAuth2 client_secret."),
    refresh_token: str = typer.Option(..., prompt=True, hide_input=True, help="OAuth2 refresh_token."),
) -> None:
    """Store YouTube OAuth2 credentials securely in Windows Credential Manager."""
    from creatorforge.youtube.auth import YouTubeCredentialStore, YouTubeTokens

    YouTubeCredentialStore().save(
        account,
        YouTubeTokens(access_token="", refresh_token=refresh_token, client_id=client_id, client_secret=client_secret),
    )
    typer.echo(f"Saved YouTube credentials for '{account}' in Windows Credential Manager.")


@app.command("serve")
def serve(host: str = "127.0.0.1", port: int = 8420) -> None:
    """Start the CreatorForge local web dashboard."""
    uvicorn.run("creatorforge.api.app:create_app", factory=True, host=host, port=port, reload=False)


if __name__ == "__main__":
    app()
