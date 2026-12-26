"""Small SQLite data layer (stdlib sqlite3; no ORM dependency)."""
from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from typing import Any, Iterator

from .config import DB_PATH, ensure_dirs

SCHEMA = """
PRAGMA foreign_keys = ON;
CREATE TABLE IF NOT EXISTS task_collections (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    description TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS tasks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    collection_id INTEGER REFERENCES task_collections(id) ON DELETE CASCADE,
    name TEXT NOT NULL,
    description TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS task_files (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    task_id INTEGER NOT NULL REFERENCES tasks(id) ON DELETE CASCADE,
    filename TEXT NOT NULL,
    stored_name TEXT NOT NULL,
    mime_type TEXT,
    size_bytes INTEGER NOT NULL,
    sort_order INTEGER NOT NULL,
    kind TEXT NOT NULL,
    page_count INTEGER NOT NULL DEFAULT 1,
    page_start INTEGER,
    page_end INTEGER,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS task_pages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    task_id INTEGER NOT NULL REFERENCES tasks(id) ON DELETE CASCADE,
    file_id INTEGER REFERENCES task_files(id) ON DELETE CASCADE,
    page_order INTEGER NOT NULL,
    file_page_index INTEGER NOT NULL,
    preview_path TEXT NOT NULL,
    width INTEGER,
    height INTEGER,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS parsing_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    task_id INTEGER NOT NULL REFERENCES tasks(id) ON DELETE CASCADE,
    strategy TEXT NOT NULL,
    strategy_label TEXT,
    status TEXT NOT NULL,
    queued_at TEXT,
    started_at TEXT,
    finished_at TEXT,
    heartbeat_at TEXT,
    worker_id TEXT,
    attempt INTEGER NOT NULL DEFAULT 0,
    duration_ms INTEGER,
    config_json TEXT,
    error TEXT,
    api_calls INTEGER NOT NULL DEFAULT 0,
    llm_calls INTEGER NOT NULL DEFAULT 0,
    other_calls INTEGER NOT NULL DEFAULT 0,
    total_tokens INTEGER NOT NULL DEFAULT 0,
    prompt_tokens INTEGER NOT NULL DEFAULT 0,
    completion_tokens INTEGER NOT NULL DEFAULT 0,
    cost_cny REAL NOT NULL DEFAULT 0,
    cost_usd REAL NOT NULL DEFAULT 0,
    total_pages INTEGER NOT NULL DEFAULT 0,
    question_count INTEGER NOT NULL DEFAULT 0,
    usage_json TEXT,
    result_json TEXT
);
CREATE TABLE IF NOT EXISTS run_questions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id INTEGER NOT NULL REFERENCES parsing_runs(id) ON DELETE CASCADE,
    sort_order INTEGER NOT NULL,
    question_no TEXT,
    page INTEGER,
    fragments_json TEXT NOT NULL,
    text TEXT,
    crop_path TEXT,
    raw_json TEXT
);
CREATE TABLE IF NOT EXISTS task_annotations (
    task_id INTEGER PRIMARY KEY REFERENCES tasks(id) ON DELETE CASCADE,
    questions_json TEXT NOT NULL,
    source TEXT NOT NULL DEFAULT 'manual',
    source_name TEXT NOT NULL DEFAULT '',
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS run_evaluations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    batch_id TEXT,
    task_id INTEGER NOT NULL REFERENCES tasks(id) ON DELETE CASCADE,
    run_id INTEGER NOT NULL REFERENCES parsing_runs(id) ON DELETE CASCADE,
    llm_enabled INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL,
    created_at TEXT NOT NULL,
    finished_at TEXT,
    duration_ms INTEGER,
    total_ref INTEGER NOT NULL DEFAULT 0,
    passed INTEGER NOT NULL DEFAULT 0,
    flagged INTEGER NOT NULL DEFAULT 0,
    llm_used INTEGER NOT NULL DEFAULT 0,
    llm_pass INTEGER NOT NULL DEFAULT 0,
    llm_fail INTEGER NOT NULL DEFAULT 0,
    result_json TEXT,
    error TEXT
);
CREATE TABLE IF NOT EXISTS evaluation_human_reviews (
    task_id INTEGER NOT NULL REFERENCES tasks(id) ON DELETE CASCADE,
    run_id INTEGER NOT NULL REFERENCES parsing_runs(id) ON DELETE CASCADE,
    order_idx INTEGER NOT NULL,
    question_no TEXT NOT NULL DEFAULT '',
    occurrence INTEGER NOT NULL DEFAULT 0,
    verdict TEXT NOT NULL CHECK(verdict IN ('pass','fail')),
    note TEXT NOT NULL DEFAULT '',
    reference_hash TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (run_id, order_idx)
);
CREATE INDEX IF NOT EXISTS idx_task_files_task ON task_files(task_id, sort_order);
CREATE TABLE IF NOT EXISTS evaluation_batch_items (
    batch_id TEXT NOT NULL,
    eval_id INTEGER NOT NULL REFERENCES run_evaluations(id) ON DELETE CASCADE,
    PRIMARY KEY (batch_id, eval_id)
);
CREATE INDEX IF NOT EXISTS idx_human_reviews_task ON evaluation_human_reviews(task_id, run_id);
CREATE INDEX IF NOT EXISTS idx_runs_eval_task ON run_evaluations(task_id, id DESC);
CREATE INDEX IF NOT EXISTS idx_runs_eval_batch ON run_evaluations(batch_id, id);
CREATE INDEX IF NOT EXISTS idx_runs_eval_run ON run_evaluations(run_id, id DESC);
CREATE INDEX IF NOT EXISTS idx_task_pages_task ON task_pages(task_id, page_order);
CREATE INDEX IF NOT EXISTS idx_runs_task ON parsing_runs(task_id, id DESC);
CREATE INDEX IF NOT EXISTS idx_runs_status ON parsing_runs(status, id);
CREATE INDEX IF NOT EXISTS idx_questions_run ON run_questions(run_id, sort_order);
"""


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def connect() -> sqlite3.Connection:
    ensure_dirs()
    conn = sqlite3.connect(str(DB_PATH), timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init_db() -> None:
    ensure_dirs()
    with connect() as conn:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.executescript(SCHEMA)
        cols = {r[1] for r in conn.execute("PRAGMA table_info(tasks)").fetchall()}
        if "collection_id" not in cols:
            conn.execute("ALTER TABLE tasks ADD COLUMN collection_id INTEGER REFERENCES task_collections(id) ON DELETE CASCADE")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_tasks_collection ON tasks(collection_id, created_at DESC)")
        run_cols = {r[1] for r in conn.execute("PRAGMA table_info(parsing_runs)").fetchall()}
        for col, ddl in (
            ("queued_at", "queued_at TEXT"),
            ("heartbeat_at", "heartbeat_at TEXT"),
            ("worker_id", "worker_id TEXT"),
            ("attempt", "attempt INTEGER NOT NULL DEFAULT 0"),
        ):
            if col not in run_cols:
                conn.execute(f"ALTER TABLE parsing_runs ADD COLUMN {ddl}")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_runs_status ON parsing_runs(status, id)")
        # Keep existing tasks reachable: put any ungrouped task into a default collection.
        n_ungrouped = conn.execute("SELECT COUNT(*) AS n FROM tasks WHERE collection_id IS NULL").fetchone()["n"]
        if n_ungrouped:
            ts = now_iso()
            row = conn.execute("SELECT id FROM task_collections ORDER BY id LIMIT 1").fetchone()
            if row:
                cid = int(row["id"])
            else:
                cur = conn.execute(
                    "INSERT INTO task_collections (name, description, created_at, updated_at) VALUES (?, ?, ?, ?)",
                    ("默认评测集", "系统自动创建的默认评测集", ts, ts),
                )
                cid = int(cur.lastrowid)
            conn.execute("UPDATE tasks SET collection_id=? WHERE collection_id IS NULL", (cid,))
        conn.commit()


@contextmanager
def db() -> Iterator[sqlite3.Connection]:
    conn = connect()
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def row_to_dict(row: sqlite3.Row | None) -> dict[str, Any] | None:
    return dict(row) if row is not None else None


def dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def loads(value: str | None, default: Any = None) -> Any:
    if not value:
        return default
    try:
        return json.loads(value)
    except Exception:
        return default


def media_url(relative_path: str | None) -> str | None:
    if not relative_path:
        return None
    return "/media/" + relative_path.replace("\\", "/").lstrip("/")