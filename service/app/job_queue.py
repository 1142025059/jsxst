"""Durable job-queue abstraction for parsing runs.

Local deployments use the SQLite ``parsing_runs`` table as the queue.  A
production deployment can replace this adapter with Redis/RabbitMQ/Celery
behind the same methods without changing HTTP API or worker logic.
"""
from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any, Protocol

from .config import QUEUE_BACKEND, STRATEGIES
from .db import db, dumps, now_iso


class JobQueue(Protocol):
    def enqueue(self, task_id: int, strategy: str, config: dict[str, Any] | None) -> int: ...
    def claim_next(
        self,
        worker_id: str,
        strategy: str | None = None,
        exclude_strategies: tuple[str, ...] = (),
    ) -> int | None: ...
    def heartbeat(self, run_id: int, worker_id: str) -> bool: ...
    def mark_failed(self, run_id: int, worker_id: str, error: str) -> bool: ...
    def recover_stale(self, stale_seconds: float, max_attempts: int) -> int: ...


class SqliteJobQueue:
    def enqueue(self, task_id: int, strategy: str, config: dict[str, Any] | None) -> int:
        if strategy not in STRATEGIES:
            raise ValueError(f"未知解析策略: {strategy}")
        with db() as conn:
            task = conn.execute("SELECT id FROM tasks WHERE id=?", (task_id,)).fetchone()
            if not task:
                raise ValueError("任务不存在")
            page_count = conn.execute(
                "SELECT COUNT(*) AS n FROM task_pages WHERE task_id=?", (task_id,)
            ).fetchone()["n"]
            if page_count == 0:
                raise ValueError("任务没有可解析的页面/文件")
            ts = now_iso()
            cur = conn.execute(
                """INSERT INTO parsing_runs
                   (task_id, strategy, strategy_label, status, queued_at, config_json,
                    total_pages, usage_json, attempt)
                   VALUES (?, ?, ?, 'queued', ?, ?, ?, '[]', 0)""",
                (task_id, strategy, STRATEGIES[strategy]["name"], ts,
                 dumps(config or {}), page_count),
            )
            return int(cur.lastrowid)

    def claim_next(
        self,
        worker_id: str,
        strategy: str | None = None,
        exclude_strategies: tuple[str, ...] = (),
    ) -> int | None:
        where = [
            "status='queued'",
            # 腾讯异步切题全局串行：只要存在任一 running 的腾讯 run，就不再认领新的腾讯 run；
            # workflow 等其他策略不受此限制。配合 BEGIN IMMEDIATE 防止多 Worker 竞争。
            "(strategy <> 'tencent_async' OR NOT EXISTS ("
            "SELECT 1 FROM parsing_runs AS active_tc "
            "WHERE active_tc.strategy='tencent_async' AND active_tc.status='running'"
            "))",
        ]
        params: list[Any] = []
        if strategy:
            where.append("strategy=?")
            params.append(strategy)
        if exclude_strategies:
            placeholders = ",".join("?" for _ in exclude_strategies)
            where.append(f"strategy NOT IN ({placeholders})")
            params.extend(exclude_strategies)
        with db() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                f"SELECT id FROM parsing_runs WHERE {' AND '.join(where)} ORDER BY id LIMIT 1",
                params,
            ).fetchone()
            if not row:
                return None
            run_id = int(row["id"])
            ts = now_iso()
            cur = conn.execute(
                """UPDATE parsing_runs
                   SET status='running', started_at=?, heartbeat_at=?, worker_id=?,
                       attempt=attempt+1, error=NULL
                   WHERE id=? AND status='queued'""",
                (ts, ts, worker_id, run_id),
            )
            return run_id if cur.rowcount == 1 else None

    def heartbeat(self, run_id: int, worker_id: str) -> bool:
        with db() as conn:
            cur = conn.execute(
                """UPDATE parsing_runs SET heartbeat_at=?
                   WHERE id=? AND worker_id=? AND status='running'""",
                (now_iso(), run_id, worker_id),
            )
            return cur.rowcount == 1

    def mark_failed(self, run_id: int, worker_id: str, error: str) -> bool:
        ts = now_iso()
        with db() as conn:
            cur = conn.execute(
                """UPDATE parsing_runs SET status='failed', finished_at=?, error=?
                   WHERE id=? AND worker_id=? AND status='running'""",
                (ts, (error or "worker failed")[:4000], run_id, worker_id),
            )
            return cur.rowcount == 1

    def recover_stale(self, stale_seconds: float, max_attempts: int) -> int:
        cutoff = (datetime.now().astimezone() - timedelta(seconds=stale_seconds)).isoformat(timespec="seconds")
        ts = now_iso()
        recovered = 0
        with db() as conn:
            rows = conn.execute(
                """SELECT id, attempt FROM parsing_runs
                   WHERE status='running' AND (heartbeat_at IS NULL OR heartbeat_at < ?)""",
                (cutoff,),
            ).fetchall()
            for row in rows:
                run_id = int(row["id"])
                attempt = int(row["attempt"] or 0)
                if attempt >= max_attempts:
                    conn.execute(
                        """UPDATE parsing_runs
                           SET status='failed', finished_at=?, error=?, worker_id=NULL
                           WHERE id=?""",
                        (ts, f"worker lease expired after {attempt} attempts", run_id),
                    )
                else:
                    conn.execute(
                        """UPDATE parsing_runs
                           SET status='queued', queued_at=?, started_at=NULL, heartbeat_at=NULL,
                               worker_id=NULL, error=NULL
                           WHERE id=?""",
                        (ts, run_id),
                    )
                recovered += 1
        return recovered


_QUEUE: JobQueue | None = None


def get_job_queue() -> JobQueue:
    global _QUEUE
    if _QUEUE is None:
        if QUEUE_BACKEND in ("sqlite", "db"):
            _QUEUE = SqliteJobQueue()
        else:
            raise RuntimeError(
                f"不支持的 JSXST_QUEUE_BACKEND={QUEUE_BACKEND!r}；生产队列适配器尚未配置"
            )
    return _QUEUE