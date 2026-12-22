"""jsxst FastAPI backend: tasks, uploads, parsing runs, SQLite storage."""
from __future__ import annotations

import shutil
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .config import (
    DATA_DIR,
    FRONTEND_DIR,
    PRICING_ROWS,
    RUN_DIR,
    STRATEGIES,
    UPLOAD_DIR,
    ensure_dirs,
    ensure_runtime_env,
    missing_credentials,
)
from .db import db, init_db, loads, now_iso
from .files import (
    ALLOWED_EXTENSIONS,
    ingest_uploaded_file,
    media_url,
    refresh_page_order,
)
from .runner import execute_run, get_run_detail, run_summary

MAX_UPLOAD_FILE_BYTES = 80 * 1024 * 1024


@asynccontextmanager
async def lifespan(app: FastAPI):
    ensure_runtime_env()
    ensure_dirs()
    init_db()
    yield


app = FastAPI(title="jsxst 试卷切题工作台", version="0.1.0", lifespan=lifespan)
ensure_dirs()
app.mount("/media", StaticFiles(directory=str(DATA_DIR)), name="media")
if (FRONTEND_DIR / "index.html").exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


class ReorderBody(BaseModel):
    file_ids: list[int]


class RunBody(BaseModel):
    strategy: str
    config: dict[str, Any] | None = None


class CollectionBody(BaseModel):
    name: str
    description: str = ""


def _collection_summary(conn, row) -> dict[str, Any]:
    cid = row["id"]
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


def _resolve_collection_id(conn, collection_id: int | None) -> int:
    if collection_id is None:
        return _default_collection_id(conn)
    row = conn.execute("SELECT id FROM task_collections WHERE id=?", (int(collection_id),)).fetchone()
    if not row:
        raise HTTPException(status_code=404, detail="任务集合不存在")
    return int(row["id"])


@app.get("/api/collections")
def list_collections():
    with db() as conn:
        rows = conn.execute("SELECT * FROM task_collections ORDER BY created_at DESC, id DESC").fetchall()
        return [_collection_summary(conn, r) for r in rows]


@app.post("/api/collections")
def create_collection(body: CollectionBody):
    name = body.name.strip()
    if not name:
        raise HTTPException(status_code=400, detail="任务集合名称不能为空")
    with db() as conn:
        ts = now_iso()
        cur = conn.execute(
            "INSERT INTO task_collections (name, description, created_at, updated_at) VALUES (?, ?, ?, ?)",
            (name, body.description.strip(), ts, ts),
        )
        cid = int(cur.lastrowid)
        row = conn.execute("SELECT * FROM task_collections WHERE id=?", (cid,)).fetchone()
        return _collection_summary(conn, row)


@app.get("/api/collections/{collection_id}")
def get_collection(collection_id: int):
    with db() as conn:
        row = conn.execute("SELECT * FROM task_collections WHERE id=?", (collection_id,)).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="任务集合不存在")
        out = _collection_summary(conn, row)
        out["tasks"] = _task_list_rows(conn, collection_id)
        return out


@app.delete("/api/collections/{collection_id}")
def delete_collection(collection_id: int):
    with db() as conn:
        row = conn.execute("SELECT id FROM task_collections WHERE id=?", (collection_id,)).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="任务集合不存在")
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
    for tid in task_ids:
        shutil.rmtree(UPLOAD_DIR / f"task_{tid}", ignore_errors=True)
    for rid in run_ids:
        shutil.rmtree(RUN_DIR / f"run_{rid}", ignore_errors=True)
    return {"ok": True, "deleted_tasks": len(task_ids)}


def _latest_runs_by_strategy(conn, task_id: int) -> list[dict[str, Any]]:
    """Return only the latest parsing run for each strategy of a task.

    The online workspace exposes the current result per strategy rather than
    historical versions, so multiple runs of the same strategy collapse to the
    newest run id while different strategies remain selectable.
    """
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


def _task_detail(conn, task_id: int) -> dict[str, Any]:
    task = conn.execute("SELECT * FROM tasks WHERE id=?", (task_id,)).fetchone()
    if not task:
        raise HTTPException(status_code=404, detail="任务不存在")
    files = [dict(r) for r in conn.execute(
        "SELECT * FROM task_files WHERE task_id=? ORDER BY sort_order, id", (task_id,)
    ).fetchall()]
    pages = [dict(r) for r in conn.execute(
        "SELECT * FROM task_pages WHERE task_id=? ORDER BY page_order", (task_id,)
    ).fetchall()]
    runs_rows = _latest_runs_by_strategy(conn, task_id)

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


@app.get("/api/health")
def health():
    return {"ok": True, "time": now_iso(), "strategies": list(STRATEGIES)}


@app.get("/api/strategies")
def strategies():
    out = []
    for sid, s in STRATEGIES.items():
        missing = missing_credentials(sid)
        out.append({**s, "available": len(missing) == 0, "missing_env": missing})
    return out


@app.get("/api/pricing")
def pricing():
    return {"rows": PRICING_ROWS}


def _task_list_rows(conn, collection_id: int | None = None) -> list[dict[str, Any]]:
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


@app.get("/api/tasks")
def list_tasks(collection_id: int | None = None):
    with db() as conn:
        if collection_id is not None:
            exists = conn.execute("SELECT id FROM task_collections WHERE id=?", (collection_id,)).fetchone()
            if not exists:
                raise HTTPException(status_code=404, detail="任务集合不存在")
        return _task_list_rows(conn, collection_id)


def _create_task_from_payload(name: str, description: str, payload: list[tuple[str, bytes, str | None]],
                              collection_id: int | None = None) -> dict:
    task_id = None
    try:
        with db() as conn:
            cid = _resolve_collection_id(conn, collection_id)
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
            detail = _task_detail(conn, task_id)
        return detail
    except HTTPException:
        if task_id:
            shutil.rmtree(UPLOAD_DIR / f"task_{task_id}", ignore_errors=True)
        raise
    except Exception as exc:
        if task_id:
            shutil.rmtree(UPLOAD_DIR / f"task_{task_id}", ignore_errors=True)
        raise HTTPException(status_code=400, detail=f"上传处理失败: {exc}")


async def _read_upload_payload(files: list[UploadFile], *, pdf_only: bool = False) -> list[tuple[str, bytes, str | None]]:
    payload: list[tuple[str, bytes, str | None]] = []
    for idx, uf in enumerate(files, 1):
        filename = uf.filename or f"file{idx}"
        suffix = ("." + filename.rsplit(".", 1)[-1].lower()) if "." in filename else ""
        if pdf_only and suffix != ".pdf":
            raise HTTPException(status_code=400, detail=f"批量上传只支持 PDF 文件: {filename}")
        if suffix not in ALLOWED_EXTENSIONS:
            raise HTTPException(status_code=400, detail=f"不支持的文件类型: {filename}（仅支持图片和 PDF）")
        content = await uf.read()
        if len(content) == 0:
            raise HTTPException(status_code=400, detail=f"空文件: {filename}")
        if len(content) > MAX_UPLOAD_FILE_BYTES:
            raise HTTPException(status_code=400, detail=f"文件过大（>80MB）: {filename}")
        payload.append((filename, content, uf.content_type))
    return payload


@app.post("/api/tasks")
async def create_task(
    name: str = Form(...),
    description: str = Form(""),
    collection_id: int | None = Form(None),
    files: list[UploadFile] = File(...),
):
    name = name.strip()
    if not name:
        raise HTTPException(status_code=400, detail="任务名称不能为空")
    if not files:
        raise HTTPException(status_code=400, detail="请至少上传一个图片或 PDF 文件")
    payload = await _read_upload_payload(files)
    return _create_task_from_payload(name, description.strip(), payload, collection_id)


@app.post("/api/tasks/batch")
async def create_tasks_batch(
    collection_id: int | None = Form(None),
    files: list[UploadFile] = File(...),
):
    if not files:
        raise HTTPException(status_code=400, detail="请至少选择一个 PDF 文件")
    payload = await _read_upload_payload(files, pdf_only=True)
    created = []
    for idx, (filename, content, mime) in enumerate(payload, 1):
        task_name = Path(filename).stem.strip() or f"批量任务_{idx}"
        created.append(_create_task_from_payload(task_name, "批量上传 PDF", [(filename, content, mime)], collection_id))
    return {"count": len(created), "tasks": created}


@app.get("/api/tasks/{task_id}")
def get_task(task_id: int):
    with db() as conn:
        return _task_detail(conn, task_id)


@app.put("/api/tasks/{task_id}/files/order")
def reorder_files(task_id: int, body: ReorderBody):
    with db() as conn:
        exists = conn.execute("SELECT id FROM tasks WHERE id=?", (task_id,)).fetchone()
        if not exists:
            raise HTTPException(status_code=404, detail="任务不存在")
        current_ids = [r["id"] for r in conn.execute(
            "SELECT id FROM task_files WHERE task_id=? ORDER BY sort_order, id", (task_id,)
        ).fetchall()]
        if sorted(current_ids) != sorted(body.file_ids) or len(body.file_ids) != len(set(body.file_ids)):
            raise HTTPException(status_code=400, detail="file_ids 必须包含且仅包含该任务的全部文件")
        for idx, fid in enumerate(body.file_ids, 1):
            conn.execute("UPDATE task_files SET sort_order=? WHERE id=? AND task_id=?", (idx, fid, task_id))
        refresh_page_order(conn, task_id)
        conn.execute("UPDATE tasks SET updated_at=? WHERE id=?", (now_iso(), task_id))
        return _task_detail(conn, task_id)


@app.delete("/api/tasks/{task_id}")
def delete_task(task_id: int):
    with db() as conn:
        exists = conn.execute("SELECT id FROM tasks WHERE id=?", (task_id,)).fetchone()
        if not exists:
            raise HTTPException(status_code=404, detail="任务不存在")
        run_ids = [r["id"] for r in conn.execute("SELECT id FROM parsing_runs WHERE task_id=?", (task_id,)).fetchall()]
        conn.execute("DELETE FROM tasks WHERE id=?", (task_id,))
    shutil.rmtree(UPLOAD_DIR / f"task_{task_id}", ignore_errors=True)
    for rid in run_ids:
        shutil.rmtree(RUN_DIR / f"run_{rid}", ignore_errors=True)
    return {"ok": True}


@app.post("/api/tasks/{task_id}/runs")
def create_run(task_id: int, body: RunBody):
    if body.strategy not in STRATEGIES:
        raise HTTPException(status_code=400, detail=f"未知解析策略: {body.strategy}")
    try:
        run_id = execute_run(task_id, body.strategy, body.config or {})
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    with db() as conn:
        detail = get_run_detail(conn, run_id)
        if detail is None:
            raise HTTPException(status_code=500, detail="运行记录创建失败")
        return detail


@app.get("/api/tasks/{task_id}/runs")
def list_task_runs(task_id: int):
    with db() as conn:
        exists = conn.execute("SELECT id FROM tasks WHERE id=?", (task_id,)).fetchone()
        if not exists:
            raise HTTPException(status_code=404, detail="任务不存在")
        rows = _latest_runs_by_strategy(conn, task_id)
        return [run_summary(r) for r in rows]


@app.get("/api/runs/{run_id}")
def get_run(run_id: int):
    with db() as conn:
        detail = get_run_detail(conn, run_id)
        if detail is None:
            raise HTTPException(status_code=404, detail="运行记录不存在")
        return detail


@app.get("/")
def index():
    idx = FRONTEND_DIR / "index.html"
    if not idx.exists():
        return {"message": "jsxst backend is running; frontend not built"}
    return FileResponse(str(idx))