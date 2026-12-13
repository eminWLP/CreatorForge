# ADR-001: Hexagonal Ports & Extensible Plugin Registry

- **Status:** Accepted
- **Context:** CreatorForge integrates rapidly evolving AI domains (LLMs, TTS, T2I, I2V, ASR, Stock Media, Publishers). Hardcoding concrete clients inside orchestration blocks future model upgrades.
- **Decision:** Define strict `Protocol` contracts in `creatorforge.ports.contracts` and resolve implementations dynamically via `PluginRegistry` (`config/plugins.yaml` + Python `entry_points`).
- **Consequences:** Any domain adapter can be swapped or extended by external packages without modifying `StudioOrchestrator`.
