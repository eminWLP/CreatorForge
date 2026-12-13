# ADR-002: Sequential 8 GB VRAM Lease Scheduling

- **Status:** Accepted
- **Context:** The baseline workstation (RTX 4060 8 GB VRAM) cannot hold an 8B LLM (~5.4 GB) and Flux.1-schnell (~7.2 GB) or Qwen3-TTS (~3.2 GB) simultaneously.
- **Decision:** All GPU workloads acquire an exclusive `VRAMLeaseManager.lease(...)` mutex with explicit eviction callbacks (`keep_alive: 0` for Ollama, `/free` for ComfyUI, `torch.cuda.empty_cache()` for PyTorch).
- **Consequences:** Zero CUDA OOM crashes on 8 GB cards; automatic scaling when `ModelRouter` detects larger VRAM on future GPUs.
