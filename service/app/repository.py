"""Task/run repository abstraction.

``TaskRepository`` defines the async contract used by the HTTP API.  The local
adapter keeps SQLite/statement logic in this process and runs blocking calls
in a worker thread so the event loop stays responsive.  A production adapter
can use PostgreSQL/asyncpg behind the same interface.
"""
from __future__ import annotations

import asyncio
from typing import Any, Protocol

from .blob_storage import get_blob_storage
from .config import STRATEGIES, missing_credentials
from .db import db, init_db, now_iso
from .files import ALLOWED_EXTENSIONS, ingest_uploaded_file, media_url, refresh_page_order
from .runner import get_run_detail, run_summary


class NotFoundError(Exception):
    """Requested resource does not exist."""


class TaskRepository(Protocol):
    async def list_collections(self) -> list[dict[str, Any]]: ...
    async def create_collection(self, name: str, description: str) -> dict[str, Any]: ...
    async def get_collection(self, collection_id: int) -> dict[str, Any]: ...
    async def delete_collection(self, collection_id: int) -> dict[str, Any]: ...
    async def list_tasks(self, collection_id: int | None = None) -> list[dict[str, Any]]: ...
    async def create_task(self, name: str, description: str, collection_id: int | None,
                          payload: list[tuple[str, bytes, str | None]]) -> dict[str, Any]: ...
    async def get_task(self, task_id: int) -> dict[str, Any]: ...
    async def reorder_files(self, task_id: int, file_ids: list[int]) -> dict[str, Any]: ...
    async def delete_task(self, task_id: int) -> dict[str, Any]: ...
    async def list_task_runs(self, task_id: int) -> list[dict[str, Any]]: ...
    async def get_run(self, run_id: int) -> dict[str, Any]: ...
    async def get_runs_batch(self, run_ids: list[int]) -> list[dict[str, Any]]: ...


class SqliteTaskRepository:
    def __init__(self) -> None:
        init_db()

    async def _call(self, fn, *args, **kwargs):
        return await asyncio.to_thread(fn, *args, **kwargs)

    # ---------- collections ----------
    @staticmethod
    def _collection_summary(conn, row) -> dict[str, Any]:
        cid = int(row["id"])
        task_count = conn.execute(
            "SELECT COUNT(*) AS n FROM tasks WHERE collection_id=?", (cid,)
        ).fetchone()["n"]
        parsed_count = conn.execute(
            "SELECT COUNT(*) AS n FROM tasks t WHERE t.collection_id=? AND EXISTS ("
            "SELECT 1 FROM parsing_runs r WHERE r.task_id=t.id AND r.status='success')",
            (cid,),
        ).fetchone()["n"]
        page_count = conn.execute(
            "SELECT COUNT(*) AS n FROM task_pages tp JOIN tasks t ON t.id=tp.task_id WHERE t.collection_id=?",
            (cid,),
        ).fetchone()["n"]
        return {
            "id": cid,
            "name": row["name"],
            "description": row["description"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
            "task_count": task_count,
            "parsed_count": parsed_count,
            "page_count": page_count,
        }

    @staticmethod
    def _default_collection_id(conn) -> int:
        row = conn.execute("SELECT id FROM task_collections ORDER BY id LIMIT 1").fetchone()
        if row:
            return int(row["id"])
        ts = now_iso()
        cur = conn.execute(
            "INSERT INTO task_collections (name, description, created_at, updated_at) VALUES (?, ?, ?, ?)",
            ("默认任务集合", "", ts, ts),
        )
        return int(cur.lastrowid)

    @classmethod
    def _resolve_collection_id(cls, conn, collection_id: int | None) -> int:
        if collection_id is None:
            return cls._default_collection_id(conn)
        row = conn.execute("SELECT id FROM task_collections WHERE id=?", (int(collection_id),)).fetchone()
        if not row:
            raise NotFoundError("任务集合不存在")
        return int(row["id"])

    def _list_collections(self) -> list[dict[str, Any]]:
        with db() as conn:
            rows = conn.execute("SELECT * FROM task_collections ORDER BY created_at DESC, id DESC").fetchall()
            return [self._collection_summary(conn, r) for r in rows]

    def _create_collection(self, name: str, description: str) -> dict[str, Any]:
        name = name.strip()
        if not name:
            raise ValueError("任务集合名称不能为空")
        with db() as conn:
            ts = now_iso()
            cur = conn.execute(
                "INSERT INTO task_collections (name, description, created_at, updated_at) VALUES (?, ?, ?, ?)",
                (name, description.strip(), ts, ts),
            )
            cid = int(cur.lastrowid)
            row = conn.execute("SELECT * FROM task_collections WHERE id=?", (cid,)).fetchone()
            return self._collection_summary(conn, row)

    def _get_collection(self, collection_id: int) -> dict[str, Any]:
        with db() as conn:
            row = conn.execute("SELECT * FROM task_collections WHERE id=?", (collection_id,)).fetchone()
            if not row:
                raise NotFoundError("任务集合不存在")
            out = self._collection_summary(conn, row)
            out["tasks"] = self._task_list_rows(conn, collection_id)
            return out

    def _delete_collection(self, collection_id: int) -> dict[str, Any]:
        with db() as conn:
            row = conn.execute("SELECT id FROM task_collections WHERE id=?", (collection_id,)).fetchone()
            if not row:
                raise NotFoundError("任务集合不存在")
            task_ids = [int(r["id"]) for r in conn.execute(
                "SELECT id FROM tasks WHERE collection_id=?", (collection_id,)
            ).fetchall()]
            run_ids: list[int] = []
            if task_ids:
                marks = ",".join("?" for _ in task_ids)
                run_ids = [int(r["id"]) for r in conn.execute(
                    f"SELECT id FROM parsing_runs WHERE task_id IN ({marks})", task_ids
                ).fetchall()]
                conn.execute(f"DELETE FROM tasks WHERE id IN ({marks})", task_ids)
            conn.execute("DELETE FROM task_collections WHERE id=?", (collection_id,))
        store = get_blob_storage()
        for tid in task_ids:
            store.delete_prefix(f"uploads/task_{tid}")
        for rid in run_ids:
            store.delete_prefix(f"runs/run_{rid}")
        return {"ok": True, "deleted_tasks": len(task_ids)}

    # ---------- tasks ----------
    @staticmethod
    def _latest_runs_by_strategy(conn, task_id: int) -> list[dict[str, Any]]:
        rows = conn.execute(
            """SELECT r.* FROM parsing_runs r
               WHERE r.task_id=? AND r.id = (
                   SELECT MAX(r2.id) FROM parsing_runs r2
                   WHERE r2.task_id = r.task_id AND r2.strategy = r.strategy
               )
               ORDER BY r.id DESC""",
            (task_id,),
        ).fetchall()
        return [dict(r) for r in rows]

    def _task_detail(self, conn, task_id: int) -> dict[str, Any]:
        task = conn.execute("SELECT * FROM tasks WHERE id=?", (task_id,)).fetchone()
        if not task:
            raise NotFoundError("任务不存在")
        files = [dict(r) for r in conn.execute(
            "SELECT * FROM task_files WHERE task_id=? ORDER BY sort_order, id", (task_id,)
        ).fetchall()]
        pages = [dict(r) for r in conn.execute(
            "SELECT * FROM task_pages WHERE task_id=? ORDER BY page_order", (task_id,)
        ).fetchall()]
        runs_rows = self._latest_runs_by_strategy(conn, task_id)

        pages_out = []
        for p in pages:
            pages_out.append({
                "id": p["id"],
                "file_id": p["file_id"],
                "page_order": p["page_order"],
                "file_page_index": p["file_page_index"],
                "width": p["width"],
                "height": p["height"],
                "preview_url": media_url(p["preview_path"]),
            })
        pages_by_file: dict[int, list[dict]] = {}
        for p in pages_out:
            pages_by_file.setdefault(p["file_id"], []).append(p)
        files_out = []
        for f in files:
            fd = {
                "id": f["id"],
                "task_id": f["task_id"],
                "filename": f["filename"],
                "kind": f["kind"],
                "mime_type": f["mime_type"],
                "size_bytes": f["size_bytes"],
                "sort_order": f["sort_order"],
                "page_count": f["page_count"],
                "page_start": f["page_start"],
                "page_end": f["page_end"],
                "created_at": f["created_at"],
                "download_url": media_url(f"uploads/task_{task_id}/files/{f['stored_name']}"),
                "pages": pages_by_file.get(f["id"], []),
            }
            files_out.append(fd)

        strategies_out = []
        for sid, s in STRATEGIES.items():
            missing = missing_credentials(sid)
            strategies_out.append({
                **s,
                "available": len(missing) == 0,
                "missing_env": missing,
            })

        return {
            "task": {
                "id": task["id"],
                "collection_id": task["collection_id"],
                "name": task["name"],
                "description": task["description"],
                "created_at": task["created_at"],
                "updated_at": task["updated_at"],
                "file_count": len(files_out),
                "page_count": len(pages_out),
            },
            "files": files_out,
            "pages": pages_out,
            "runs": [run_summary(r) for r in runs_rows],
            "strategies": strategies_out,
        }

    def _task_list_rows(self, conn, collection_id: int | None = None) -> list[dict[str, Any]]:
        if collection_id is None:
            rows = conn.execute("SELECT * FROM tasks ORDER BY created_at DESC, id DESC").fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM tasks WHERE collection_id=? ORDER BY created_at DESC, id DESC",
                (collection_id,),
            ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["file_count"] = conn.execute(
                "SELECT COUNT(*) AS n FROM task_files WHERE task_id=?", (r["id"],)
            ).fetchone()["n"]
            d["page_count"] = conn.execute(
                "SELECT COUNT(*) AS n FROM task_pages WHERE task_id=?", (r["id"],)
            ).fetchone()["n"]
            last = conn.execute(
                "SELECT id, strategy, strategy_label, status, duration_ms, api_calls, cost_cny, question_count "
                "FROM parsing_runs WHERE task_id=? ORDER BY id DESC LIMIT 1", (r["id"],)
            ).fetchone()
            d["last_run"] = dict(last) if last else None
            out.append(d)
        return out

    def _list_tasks(self, collection_id: int | None = None) -> list[dict[str, Any]]:
        with db() as conn:
            if collection_id is not None:
                exists = conn.execute("SELECT id FROM task_collections WHERE id=?", (collection_id,)).fetchone()
                if not exists:
                    raise NotFoundError("任务集合不存在")
            return self._task_list_rows(conn, collection_id)

    def _get_task(self, task_id: int) -> dict[str, Any]:
        with db() as conn:
            return self._task_detail(conn, task_id)

    def _create_task_from_payload(self, name: str, description: str,
                                  payload: list[tuple[str, bytes, str | None]],
                                  collection_id: int | None = None) -> dict[str, Any]:
        task_id: int | None = None
        store = get_blob_storage()
        try:
            with db() as conn:
                cid = self._resolve_collection_id(conn, collection_id)
                ts = now_iso()
                cur = conn.execute(
                    "INSERT INTO tasks (collection_id, name, description, created_at, updated_at) VALUES (?, ?, ?, ?, ?)",
                    (cid, name, description, ts, ts),
                )
                task_id = int(cur.lastrowid)
                for idx, (filename, content, mime) in enumerate(payload, 1):
                    info = ingest_uploaded_file(task_id, filename, content, mime, idx)
                    fcur = conn.execute(
                        """INSERT INTO task_files (task_id, filename, stored_name, mime_type, size_bytes,
                           sort_order, kind, page_count, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                        (task_id, info["filename"], info["stored_name"], info["mime_type"], info["size_bytes"],
                         idx, info["kind"], info["page_count"], ts),
                    )
                    file_id = int(fcur.lastrowid)
                    for p in info["pages"]:
                        conn.execute(
                            """INSERT INTO task_pages (task_id, file_id, page_order, file_page_index,
                               preview_path, width, height, created_at) VALUES (?, ?, 0, ?, ?, ?, ?, ?)""",
                            (task_id, file_id, p["file_page_index"], p["preview_path"],
                             p["width"], p["height"], ts),
                        )
                refresh_page_order(conn, task_id)
                now = now_iso()
                conn.execute("UPDATE tasks SET updated_at=? WHERE id=?", (now, task_id))
                conn.execute("UPDATE task_collections SET updated_at=? WHERE id=?", (now, cid))
                return self._task_detail(conn, task_id)
        except Exception:
            if task_id:
                store.delete_prefix(f"uploads/task_{task_id}")
            raise

    def _reorder_files(self, task_id: int, file_ids: list[int]) -> dict[str, Any]:
        with db() as conn:
            exists = conn.execute("SELECT id FROM tasks WHERE id=?", (task_id,)).fetchone()
            if not exists:
                raise NotFoundError("任务不存在")
            current_ids = [int(r["id"]) for r in conn.execute(
                "SELECT id FROM task_files WHERE task_id=? ORDER BY sort_order, id", (task_id,)
            ).fetchall()]
            if sorted(current_ids) != sorted(int(x) for x in file_ids) or len(file_ids) != len(set(file_ids)):
                raise ValueError("file_ids 必须包含且仅包含该任务的全部文件")
            for idx, fid in enumerate(file_ids, 1):
                conn.execute("UPDATE task_files SET sort_order=? WHERE id=? AND task_id=?", (idx, int(fid), task_id))
            refresh_page_order(conn, task_id)
            conn.execute("UPDATE tasks SET updated_at=? WHERE id=?", (now_iso(), task_id))
            return self._task_detail(conn, task_id)

    def _delete_task(self, task_id: int) -> dict[str, Any]:
        with db() as conn:
            exists = conn.execute("SELECT id FROM tasks WHERE id=?", (task_id,)).fetchone()
            if not exists:
                raise NotFoundError("任务不存在")
            run_ids = [int(r["id"]) for r in conn.execute(
                "SELECT id FROM parsing_runs WHERE task_id=?", (task_id,)
            ).fetchall()]
            conn.execute("DELETE FROM tasks WHERE id=?", (task_id,))
        store = get_blob_storage()
        store.delete_prefix(f"uploads/task_{task_id}")
        for rid in run_ids:
            store.delete_prefix(f"runs/run_{rid}")
        return {"ok": True}

    # ---------- runs ----------
    def _list_task_runs(self, task_id: int) -> list[dict[str, Any]]:
        with db() as conn:
            exists = conn.execute("SELECT id FROM tasks WHERE id=?", (task_id,)).fetchone()
            if not exists:
                raise NotFoundError("任务不存在")
            return [run_summary(r) for r in self._latest_runs_by_strategy(conn, task_id)]

    def _list_task_run_history(self, task_id: int) -> list[dict[str, Any]]:
        with db() as conn:
            exists = conn.execute("SELECT id FROM tasks WHERE id=?", (task_id,)).fetchone()
            if not exists:
                raise NotFoundError("任务不存在")
            rows = conn.execute(
                "SELECT * FROM parsing_runs WHERE task_id=? ORDER BY id DESC LIMIT 500",
                (task_id,),
            ).fetchall()
            return [run_summary(dict(r)) for r in rows]

    def _get_run(self, run_id: int) -> dict[str, Any]:
        with db() as conn:
            detail = get_run_detail(conn, run_id)
            if detail is None:
                raise NotFoundError("运行记录不存在")
            return detail

    def _get_runs_batch(self, run_ids: list[int]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        with db() as conn:
            for rid in run_ids:
                row = conn.execute("SELECT * FROM parsing_runs WHERE id=?", (rid,)).fetchone()
                if row:
                    out.append(run_summary(dict(row)))
        return out

    # ---------- async public API ----------
    async def list_collections(self): return await self._call(self._list_collections)
    async def create_collection(self, name: str, description: str): return await self._call(self._create_collection, name, description)
    async def get_collection(self, collection_id: int): return await self._call(self._get_collection, collection_id)
    async def delete_collection(self, collection_id: int): return await self._call(self._delete_collection, collection_id)
    async def list_tasks(self, collection_id: int | None = None): return await self._call(self._list_tasks, collection_id)
    async def create_task(self, name: str, description: str, collection_id: int | None,
                          payload: list[tuple[str, bytes, str | None]]): return await self._call(
        self._create_task_from_payload, name, description, payload, collection_id
    )
    async def get_task(self, task_id: int): return await self._call(self._get_task, task_id)
    async def reorder_files(self, task_id: int, file_ids: list[int]): return await self._call(self._reorder_files, task_id, file_ids)
    async def delete_task(self, task_id: int): return await self._call(self._delete_task, task_id)
    async def list_task_runs(self, task_id: int): return await self._call(self._list_task_runs, task_id)
    async def list_task_run_history(self, task_id: int): return await self._call(self._list_task_run_history, task_id)
    async def get_run(self, run_id: int): return await self._call(self._get_run, run_id)
    async def get_runs_batch(self, run_ids: list[int]): return await self._call(self._get_runs_batch, run_ids)


_REPOSITORY: TaskRepository | None = None


def get_repository() -> TaskRepository:
    global _REPOSITORY
    if _REPOSITORY is None:
        _REPOSITORY = SqliteTaskRepository()
    return _REPOSITORY