"""Policy, Copyright, and Quality Auditor for YPP compliance."""

from __future__ import annotations

from dataclasses import dataclass, field

from creatorforge.db.repositories import StudioRepository


@dataclass(slots=True)
class QAReport:
    """Result of automated YPP policy, licensing, and quality checks."""

    passed: bool
    blockers: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


class PolicyQAAuditor:
    """Enforces YouTube Inauthentic Content, AI disclosure, and asset license rules."""

    def audit_episode(self, repo: StudioRepository, episode_id: int) -> QAReport:
        ep = repo.get_episode(episode_id)
        assets = repo.list_assets(episode_id)
        blockers: list[str] = []
        warnings: list[str] = []

        script = (ep.get("script_text") or "").strip()
        if len(script.split()) < 25:
            blockers.append("Script is too short (<25 words); risks YPP 'Inauthentic Content' flag.")

        if not ep["topic_approved"]:
            blockers.append("Gate 1 (topic_approved) is not signed.")
        if not ep["script_approved"]:
            blockers.append("Gate 2 (script_approved) is not signed.")

        if not assets:
            warnings.append("No media assets registered in AssetLicenseLedger yet.")
        for asset in assets:
            if not asset["commercial_safe"]:
                blockers.append(
                    f"Non-commercial asset detected: {asset['file_path']} ({asset['license_type']})."
                )
            if asset["source_provider"] == "comfyui" and not ep["contains_synthetic_media"]:
                warnings.append(
                    "Episode uses ComfyUI imagery; verify if containsSyntheticMedia disclosure is required."
                )

        return QAReport(passed=len(blockers) == 0, blockers=blockers, warnings=warnings)
