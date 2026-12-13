# CreatorForge

**Fully Free, Local-First Autonomous AI YouTube Production Studio**

Designed for **Windows 11**, **NVIDIA RTX 4060 (8 GB VRAM)**, **Intel Core i5-12400F**, and **32 GB DDR5 RAM** with **$0 recurring runtime cost**.

## Core Principles
1. **Sequential 8 GB VRAM Scheduling:** `VRAMLeaseManager` enforces exclusive GPU access so Ollama (`qwen3:8b`), `Qwen3-TTS`, `faster-whisper`, and `ComfyUI` (`Flux.1-schnell` NF4) never collide or OOM.
2. **Commercial License Safety:** `config/model_registry.yaml` blocks non-commercial weights (`XTTS-v2`, `MMS-TTS-tur`, `Flux.1-dev`) and tracks every CC0/CC-BY asset in SQLite.
3. **Human-in-the-Loop (HITL) & YPP Compliance:** 3 mandatory approval gates (Topic, Script/Storyboard, Final Publish) prevent "Inauthentic Content" spam and auto-manage `containsSyntheticMedia` disclosure.

## Quickstart
```powershell
uv venv --python 3.12
.venv\Scripts\activate
uv pip install -e ".[dev]"
creatorforge doctor
creatorforge serve
```
