# AGENTS.md — AI Coding Agent Constitution for CreatorForge

Welcome, AI coding agent (Antigravity, Codex, Claude Code, or LocalAgentBridge). Follow these non-negotiable invariants on every change.

## 1. Core Architectural Invariants
1. **Hexagonal Boundaries (`test_architecture_fitness.py`):**
   - `creatorforge.ports` MUST NEVER import concrete adapters (`llm`, `media`, `research`, `youtube`, `bridge`).
   - `creatorforge.pipeline.orchestrator` MUST depend on `ports.contracts`, never concrete `OllamaClient`, `ComfyUIClient`, or `YouTubeClient`.
2. **Sequential 8 GB VRAM Budget:**
   - Every GPU-resident workload (`OllamaClient`, `ComfyUIClient`, `Qwen3TTSBackend`, `WhisperSubtitleEngine`, `Wan21ComfyAdapter`) MUST acquire `VRAMLeaseManager.lease(...)` and evict memory on exit.
3. **Commercial License Gate:**
   - Never register or enable non-commercial weights (`CPML`, `CC-BY-NC`, `Flux.1-dev`) with `commercial_safe: true`.
4. **Human Approval Gates:**
   - Never bypass Gate 1 (`topic_approved`), Gate 2 (`script_approved`), or Gate 3 (`publish_approved`).

## 2. How to Add a New Model or Plugin in 3 Steps
- **New LLM/TTS/Image/Video Model:** Add an entry in `config/model_registry.yaml` with `license`, `commercial_safe`, `vram_mb`, `capability_tier`, and `capabilities`. `ModelRouter` will automatically adopt higher-tier models that fit VRAM.
- **New Domain Adapter:** Implement the matching `Protocol` in `src/creatorforge/ports/contracts.py`, register it in `PluginRegistry` (or `pyproject.toml` `[project.entry-points."creatorforge.plugins"]`), and select it in `config/plugins.yaml`.
- **Prompt Changes:** Edit `config/prompts/agents.yaml` and verify via `creatorforge eval`.

## 3. Mandatory Verification Before Any Commit
```powershell
.venv\Scripts\ruff.exe check src tests
.venv\Scripts\mypy.exe src
.venv\Scripts\pytest.exe -v
```
