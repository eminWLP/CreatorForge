PRAGMA journal_mode = WAL;
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS projects (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    channel_handle TEXT,
    language TEXT NOT NULL DEFAULT 'tr',
    niche TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS prompt_versions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    agent_role TEXT NOT NULL,
    version_tag TEXT NOT NULL,
    template_text TEXT NOT NULL,
    eval_score REAL,
    is_active INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    UNIQUE(agent_role, version_tag)
);

CREATE TABLE IF NOT EXISTS episodes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    project_id INTEGER NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    title TEXT NOT NULL,
    format TEXT NOT NULL CHECK(format IN ('short', 'long')),
    status TEXT NOT NULL DEFAULT 'ideation',
    topic_approved INTEGER NOT NULL DEFAULT 0,
    script_approved INTEGER NOT NULL DEFAULT 0,
    publish_approved INTEGER NOT NULL DEFAULT 0,
    contains_synthetic_media INTEGER NOT NULL DEFAULT 0,
    script_text TEXT,
    youtube_video_id TEXT,
    prompt_version_id INTEGER REFERENCES prompt_versions(id),
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    updated_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS storyboard_scenes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    episode_id INTEGER NOT NULL REFERENCES episodes(id) ON DELETE CASCADE,
    scene_index INTEGER NOT NULL,
    narration_text TEXT NOT NULL,
    visual_prompt TEXT NOT NULL,
    duration_sec REAL NOT NULL DEFAULT 4.0,
    asset_id INTEGER,
    UNIQUE(episode_id, scene_index)
);

CREATE TABLE IF NOT EXISTS assets (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    episode_id INTEGER REFERENCES episodes(id) ON DELETE SET NULL,
    asset_type TEXT NOT NULL CHECK(asset_type IN ('image', 'video', 'audio', 'music', 'subtitle', 'thumbnail')),
    file_path TEXT NOT NULL,
    source_provider TEXT NOT NULL,
    license_type TEXT NOT NULL,
    commercial_safe INTEGER NOT NULL DEFAULT 1,
    attribution_text TEXT DEFAULT '',
    source_url TEXT DEFAULT '',
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS human_feedback (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    episode_id INTEGER NOT NULL REFERENCES episodes(id) ON DELETE CASCADE,
    gate_name TEXT NOT NULL,
    category TEXT NOT NULL,
    original_text TEXT NOT NULL,
    corrected_text TEXT NOT NULL,
    notes TEXT DEFAULT '',
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS memory_lessons (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    agent_role TEXT NOT NULL,
    lesson_text TEXT NOT NULL,
    source_feedback_id INTEGER REFERENCES human_feedback(id) ON DELETE SET NULL,
    embedding_json TEXT DEFAULT '[]',
    confidence REAL NOT NULL DEFAULT 0.8,
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS audit_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    actor TEXT NOT NULL,
    action TEXT NOT NULL,
    target_type TEXT NOT NULL,
    target_id TEXT NOT NULL,
    details_json TEXT DEFAULT '{}',
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE VIRTUAL TABLE IF NOT EXISTS memory_lessons_fts USING fts5(
    agent_role,
    lesson_text,
    content='memory_lessons',
    content_rowid='id'
);

CREATE TRIGGER IF NOT EXISTS memory_lessons_ai AFTER INSERT ON memory_lessons BEGIN
    INSERT INTO memory_lessons_fts(rowid, agent_role, lesson_text)
    VALUES (new.id, new.agent_role, new.lesson_text);
END;

CREATE TRIGGER IF NOT EXISTS memory_lessons_ad AFTER DELETE ON memory_lessons BEGIN
    INSERT INTO memory_lessons_fts(memory_lessons_fts, rowid, agent_role, lesson_text)
    VALUES ('delete', old.id, old.agent_role, old.lesson_text);
END;

CREATE TABLE IF NOT EXISTS jobs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    episode_id INTEGER REFERENCES episodes(id) ON DELETE CASCADE,
    stage TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'queued' CHECK(status IN ('queued', 'running', 'completed', 'failed')),
    progress_pct INTEGER NOT NULL DEFAULT 0,
    message TEXT DEFAULT '',
    error TEXT DEFAULT '',
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    updated_at TEXT NOT NULL DEFAULT (datetime('now'))
);


