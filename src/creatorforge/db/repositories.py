"""Typed data access repositories for CreatorForge."""

from __future__ import annotations

import json
from typing import Any

from creatorforge.db.database import Database


class StudioRepository:
    """Repository for projects, episodes, assets/licenses, feedback, and audit logs."""

    def __init__(self, db: Database) -> None:
        self.db = db

    def create_project(self, name: str, niche: str, channel_handle: str = "", language: str = "tr") -> int:
        with self.db.connect() as conn:
            cur = conn.execute(
                "INSERT INTO projects (name, channel_handle, language, niche) VALUES (?, ?, ?, ?)",
                (name, channel_handle, language, niche),
            )
            project_id = int(cur.lastrowid or 0)
            self._log(conn, "system", "create_project", "project", str(project_id), {"name": name})
            return project_id

    def list_projects(self) -> list[dict[str, Any]]:
        with self.db.connect() as conn:
            rows = conn.execute("SELECT * FROM projects ORDER BY id DESC").fetchall()
            return [dict(r) for r in rows]

    def create_episode(
        self,
        project_id: int,
        title: str,
        fmt: str = "short",
        contains_synthetic_media: bool = False,
    ) -> int:
        with self.db.connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO episodes (project_id, title, format, contains_synthetic_media)
                VALUES (?, ?, ?, ?)
                """,
                (project_id, title, fmt, int(contains_synthetic_media)),
            )
            ep_id = int(cur.lastrowid or 0)
            self._log(conn, "system", "create_episode", "episode", str(ep_id), {"title": title, "format": fmt})
            return ep_id

    def list_episodes(self, project_id: int | None = None) -> list[dict[str, Any]]:
        with self.db.connect() as conn:
            if project_id is not None:
                rows = conn.execute(
                    "SELECT * FROM episodes WHERE project_id = ? ORDER BY id DESC", (project_id,)
                ).fetchall()
            else:
                rows = conn.execute("SELECT * FROM episodes ORDER BY id DESC").fetchall()
            return [dict(r) for r in rows]

    def get_episode(self, episode_id: int) -> dict[str, Any]:
        with self.db.connect() as conn:
            row = conn.execute("SELECT * FROM episodes WHERE id = ?", (episode_id,)).fetchone()
            if row is None:
                raise KeyError(f"Episode {episode_id} not found")
            return dict(row)

    def update_episode_script(self, episode_id: int, script_text: str, status: str = "script_review") -> None:
        with self.db.connect() as conn:
            conn.execute(
                "UPDATE episodes SET script_text = ?, status = ?, updated_at = datetime('now') WHERE id = ?",
                (script_text, status, episode_id),
            )
            self._log(conn, "system", "update_script", "episode", str(episode_id), {"status": status})

    def set_episode_status(
        self, episode_id: int, status: str, *, youtube_video_id: str | None = None
    ) -> None:
        with self.db.connect() as conn:
            if youtube_video_id is not None:
                conn.execute(
                    "UPDATE episodes SET status = ?, youtube_video_id = ?, updated_at = datetime('now') WHERE id = ?",
                    (status, youtube_video_id, episode_id),
                )
            else:
                conn.execute(
                    "UPDATE episodes SET status = ?, updated_at = datetime('now') WHERE id = ?",
                    (status, episode_id),
                )
            self._log(conn, "system", "set_status", "episode", str(episode_id), {"status": status})

    def approve_gate(self, episode_id: int, gate: str, actor: str = "human") -> None:
        """Approve one of the 3 mandatory human gates: topic, script, or publish."""
        gate_col_map = {
            "topic": ("topic_approved", "topic_approved"),
            "script": ("script_approved", "script_approved"),
            "publish": ("publish_approved", "publish_authorized"),
        }
        if gate not in gate_col_map:
            raise ValueError(f"Invalid gate '{gate}'. Must be one of: {list(gate_col_map)}")
        col, next_status = gate_col_map[gate]
        with self.db.connect() as conn:
            conn.execute(
                f"UPDATE episodes SET {col} = 1, status = ?, updated_at = datetime('now') WHERE id = ?",
                (next_status, episode_id),
            )
            self._log(conn, actor, f"approve_{gate}", "episode", str(episode_id), {})

    def register_asset(
        self,
        *,
        episode_id: int | None,
        asset_type: str,
        file_path: str,
        source_provider: str,
        license_type: str,
        commercial_safe: bool,
        attribution_text: str = "",
        source_url: str = "",
    ) -> int:
        """Record an asset and its license metadata in the AssetLicenseLedger."""
        if not commercial_safe:
            raise ValueError(f"Cannot register non-commercial asset from {source_provider} ({license_type})")
        with self.db.connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO assets (
                    episode_id, asset_type, file_path, source_provider,
                    license_type, commercial_safe, attribution_text, source_url
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    episode_id,
                    asset_type,
                    file_path,
                    source_provider,
                    license_type,
                    int(commercial_safe),
                    attribution_text,
                    source_url,
                ),
            )
            return int(cur.lastrowid or 0)

    def get_episode_attributions(self, episode_id: int) -> list[str]:
        """Return all non-empty attribution strings required for an episode's description."""
        with self.db.connect() as conn:
            rows = conn.execute(
                """
                SELECT DISTINCT attribution_text FROM assets
                WHERE episode_id = ? AND attribution_text != ''
                ORDER BY id ASC
                """,
                (episode_id,),
            ).fetchall()
            return [r["attribution_text"] for r in rows]

    def record_feedback(
        self,
        episode_id: int,
        gate_name: str,
        category: str,
        original_text: str,
        corrected_text: str,
        notes: str = "",
    ) -> int:
        with self.db.connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO human_feedback (episode_id, gate_name, category, original_text, corrected_text, notes)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (episode_id, gate_name, category, original_text, corrected_text, notes),
            )
            fb_id = int(cur.lastrowid or 0)
            self._log(conn, "human", "record_feedback", "episode", str(episode_id), {"category": category})
            return fb_id

    def list_assets(self, episode_id: int) -> list[dict[str, Any]]:
        with self.db.connect() as conn:
            rows = conn.execute("SELECT * FROM assets WHERE episode_id = ? ORDER BY id ASC", (episode_id,)).fetchall()
            return [dict(r) for r in rows]

    def create_prompt_version(
        self,
        *,
        agent_role: str,
        version_tag: str,
        template_text: str,
        eval_score: float | None = None,
        activate: bool = False,
    ) -> int:
        with self.db.connect() as conn:
            if activate:
                conn.execute("UPDATE prompt_versions SET is_active = 0 WHERE agent_role = ?", (agent_role,))
            cur = conn.execute(
                """
                INSERT INTO prompt_versions (agent_role, version_tag, template_text, eval_score, is_active)
                VALUES (?, ?, ?, ?, ?)
                """,
                (agent_role, version_tag, template_text, eval_score, int(activate)),
            )
            pv_id = int(cur.lastrowid or 0)
            self._log(conn, "system", "create_prompt_version", "prompt_version", str(pv_id), {"role": agent_role, "tag": version_tag})
            return pv_id

    def activate_prompt_version(self, prompt_version_id: int) -> None:
        """Activate or roll back to a specific prompt_version."""
        with self.db.connect() as conn:
            row = conn.execute("SELECT agent_role FROM prompt_versions WHERE id = ?", (prompt_version_id,)).fetchone()
            if row is None:
                raise KeyError(f"Prompt version {prompt_version_id} not found")
            conn.execute("UPDATE prompt_versions SET is_active = 0 WHERE agent_role = ?", (row["agent_role"],))
            conn.execute("UPDATE prompt_versions SET is_active = 1 WHERE id = ?", (prompt_version_id,))
            self._log(conn, "human", "activate_prompt_version", "prompt_version", str(prompt_version_id), {})

    def get_active_prompt_version(self, agent_role: str) -> dict[str, Any] | None:
        with self.db.connect() as conn:
            row = conn.execute(
                "SELECT * FROM prompt_versions WHERE agent_role = ? AND is_active = 1 LIMIT 1",
                (agent_role,),
            ).fetchone()
            return dict(row) if row else None

    def add_memory_lesson(
        self,
        *,
        agent_role: str,
        lesson_text: str,
        source_feedback_id: int | None = None,
        confidence: float = 0.85,
    ) -> int:
        with self.db.connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO memory_lessons (agent_role, lesson_text, source_feedback_id, confidence)
                VALUES (?, ?, ?, ?)
                """,
                (agent_role, lesson_text, source_feedback_id, confidence),
            )
            return int(cur.lastrowid or 0)

    def search_lessons(self, agent_role: str, query: str = "", limit: int = 5) -> list[str]:
        """Retrieve relevant lessons using zero-VRAM SQLite FTS5 or recent high-confidence fallback."""
        with self.db.connect() as conn:
            cleaned = " ".join(w for w in query.strip().split() if w.isalnum())
            if cleaned:
                fts_query = " OR ".join(cleaned.split())
                rows = conn.execute(
                    """
                    SELECT m.lesson_text
                    FROM memory_lessons_fts f
                    JOIN memory_lessons m ON m.id = f.rowid
                    WHERE memory_lessons_fts MATCH ? AND m.agent_role = ?
                    ORDER BY rank LIMIT ?
                    """,
                    (fts_query, agent_role, limit),
                ).fetchall()
                if rows:
                    return [r["lesson_text"] for r in rows]
            rows = conn.execute(
                "SELECT lesson_text FROM memory_lessons WHERE agent_role = ? ORDER BY confidence DESC, id DESC LIMIT ?",
                (agent_role, limit),
            ).fetchall()
            return [r["lesson_text"] for r in rows]

    def list_audit_logs(self, limit: int = 50) -> list[dict[str, Any]]:
        with self.db.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM audit_logs ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
            return [dict(r) for r in rows]

    def create_job(self, *, episode_id: int | None, stage: str, message: str = "") -> int:
        with self.db.connect() as conn:
            cur = conn.execute(
                "INSERT INTO jobs (episode_id, stage, status, progress_pct, message) VALUES (?, ?, 'queued', 0, ?)",
                (episode_id, stage, message),
            )
            return int(cur.lastrowid or 0)

    def update_job(
        self,
        job_id: int,
        *,
        status: str,
        progress_pct: int = 0,
        message: str = "",
        error: str = "",
    ) -> None:
        with self.db.connect() as conn:
            conn.execute(
                """
                UPDATE jobs
                SET status = ?, progress_pct = ?, message = ?, error = ?, updated_at = datetime('now')
                WHERE id = ?
                """,
                (status, progress_pct, message, error, job_id),
            )

    def get_job(self, job_id: int) -> dict[str, Any]:
        with self.db.connect() as conn:
            row = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
            if row is None:
                raise KeyError(f"Job {job_id} not found")
            return dict(row)

    def list_jobs(self, limit: int = 20) -> list[dict[str, Any]]:
        with self.db.connect() as conn:
            rows = conn.execute("SELECT * FROM jobs ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
            return [dict(r) for r in rows]

    def _log(
        self,
        conn: Any,
        actor: str,
        action: str,
        target_type: str,
        target_id: str,
        details: dict[str, Any],
    ) -> None:
        conn.execute(
            """
            INSERT INTO audit_logs (actor, action, target_type, target_id, details_json)
            VALUES (?, ?, ?, ?, ?)
            """,
            (actor, action, target_type, target_id, json.dumps(details, ensure_ascii=False)),
        )
