# CreatorForge Architecture (Modular Monolith)

## 1. Module Boundaries
- `creatorforge.config`: Settings & `ModelRegistry` with `commercial_safe` enforcement.
- `creatorforge.db`: SQLite (WAL mode) storing projects, episodes, scenes, asset licenses, prompt versions, feedback diffs, memory lessons, and audit logs.
- `creatorforge.gpu`: `VRAMLeaseManager` mutex + Ollama/ComfyUI eviction hooks + `nvidia-smi` telemetry.
- `creatorforge.llm`: Async Ollama client (`127.0.0.1:11434`) supporting structured JSON schemas, tool calling, and `keep_alive: 0` immediate VRAM release.
- `creatorforge.api`: FastAPI + HTMX localhost dashboard (`127.0.0.1:8420`).

## 2. Security & Copyleft Isolation
- GPL-3.0 / AGPL-3.0 tools (`ComfyUI`, `piper1-gpl`, `SearXNG`) run strictly as isolated localhost sidecars or subprocesses.
- YouTube OAuth2 tokens are stored in Windows Credential Manager (`keyring`), never in SQLite or `.env`.
