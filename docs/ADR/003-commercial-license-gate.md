# ADR-003: Strict Commercial License Gate & YPP Compliance

- **Status:** Accepted
- **Context:** Many popular open-source AI weights (`XTTS-v2` CPML, `MMS-TTS` CC-BY-NC, `Flux.1-dev` NC) prohibit commercial YouTube monetization, and YouTube's "Inauthentic Content" policy penalizes mass-produced template videos.
- **Decision:** Enforce `commercial_safe: true` in `ModelRegistry` and `AssetLicenseLedger`, auto-append CC-BY attributions, flag `containsSyntheticMedia`, and require 3 human approval gates before `videos.insert`.
- **Consequences:** Zero accidental license violations or automated spam uploads.
