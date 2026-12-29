"""jsxst FastAPI backend: async API layer.

Long-running parsing is never executed inside an HTTP request. ``POST /runs``
creates a durable queued run and returns 202 immediately; a separate worker
process claims and executes it.
"""
from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .blob_storage import get_blob_storage
from .config import (
    APP_PROFILE,
    BLOB_BACKEND,
    DB_BACKEND,
    FRONTEND_DIR,
    PRICING_ROWS,
    QUEUE_BACKEND,
    STRATEGIES,
    ensure_dirs,
    ensure_runtime_env,
    missing_credentials,
)
from .db import init_db, now_iso
from .files import ALLOWED_EXTENSIONS
from .job_queue import get_job_queue
from .repository import NotFoundError, get_repository

MAX_UPLOAD_FILE_BYTES = 80 * 1024 * 1024


@asynccontextmanager
async def lifespan(app: FastAPI):
    ensure_runtime_env()
    ensure_dirs()
    init_db()
    get_repository()
    yield


app = FastAPI(title="jsxst 试卷切题工作台", version="0.2.0", lifespan=lifespan)
ensure_dirs()
if (FRONTEND_DIR / "index.html").exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


@app.middleware("http")
async def _no_cache_frontend(request, call_next):
    """Always serve the latest frontend shell/assets.

    A stale cached app.js may still expect the old synchronous POST /runs
    response and wrongly report a queued run as failed while the worker later
    finishes it successfully.
    """
    response = await call_next(request)
    path = request.url.path
    if path == "/" or path.startswith("/static/"):
        response.headers["Cache-Control"] = "no-store, max-age=0"
    return response


@app.exception_handler(NotFoundError)
async def _not_found_handler(_request, exc: NotFoundError):
    return JSONResponse(status_code=404, content={"detail": str(exc)})


class ReorderBody(BaseModel):
    file_ids: list[int]


class RunBody(BaseModel):
    strategy: str
    config: dict[str, Any] | None = None


class CollectionBody(BaseModel):
    name: str
    description: str = ""


class RunEvalBody(BaseModel):
    llm: bool = False


class HumanReviewBody(BaseModel):
    order_idx: int
    verdict: str | None = None
    note: str = ""


class AnnotationBody(BaseModel):
    questions: list[dict[str, Any]]


class CollectionEvalBody(BaseModel):
    llm: bool = False
    task_ids: list[int] | None = None
    strategy: str | None = None


# ---------- static media via blob storage ----------
@app.get("/media/{path:path}")
def media(path: str):
    store = get_blob_storage()
    try:
        local = store.local_path(path)
    except ValueError:
        raise HTTPException(status_code=400, detail="非法媒体路径")
    if not local.is_file():
        raise HTTPException(status_code=404, detail="媒体文件不存在")
    return FileResponse(str(local))


# ---------- collections ----------
@app.get("/api/collections")
async def list_collections():
    return await get_repository().list_collections()


@app.post("/api/collections")
async def create_collection(body: CollectionBody):
    try:
        return await get_repository().create_collection(body.name, body.description)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/api/collections/{collection_id}")
async def get_collection(collection_id: int):
    return await get_repository().get_collection(collection_id)


@app.delete("/api/collections/{collection_id}")
async def delete_collection(collection_id: int):
    try:
        return await get_repository().delete_collection(collection_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


# ---------- health / metadata ----------
@app.get("/api/health")
async def health():
    return {
        "ok": True,
        "time": now_iso(),
        "strategies": list(STRATEGIES),
        "profile": APP_PROFILE,
        "backends": {"db": DB_BACKEND, "queue": QUEUE_BACKEND, "blob": BLOB_BACKEND},
    }


@app.get("/api/strategies")
async def strategies():
    out = []
    for sid, s in STRATEGIES.items():
        missing = missing_credentials(sid)
        out.append({**s, "available": len(missing) == 0, "missing_env": missing})
    return out


@app.get("/api/strategies/{strategy_id}")
async def strategy_detail(strategy_id: str):
    """Strategy detail: workflow stages, live prompt files, models and config fields."""
    from .strategy_details import get_strategy_detail
    detail = await asyncio.to_thread(get_strategy_detail, strategy_id)
    if detail is None:
        raise HTTPException(status_code=404, detail="未找到切题策略")
    return detail


@app.get("/api/parse-preferences")
async def parse_preferences():
    """Last-used parsing hyperparameters (latest run per strategy + latest strategy)."""
    from .db import db, loads
    with db() as conn:
        rows = conn.execute(
            """SELECT r.strategy, r.config_json
               FROM parsing_runs r
               WHERE r.id = (SELECT MAX(r2.id) FROM parsing_runs r2 WHERE r2.strategy = r.strategy)
               ORDER BY r.id DESC"""
        ).fetchall()
    configs: dict[str, dict] = {}
    latest_strategy = None
    for row in rows:
        sid = str(row["strategy"] or "")
        if not sid:
            continue
        if latest_strategy is None:
            latest_strategy = sid
        cfg = loads(row["config_json"], {}) or {}
        if isinstance(cfg, dict):
            configs[sid] = cfg
    return {"strategy": latest_strategy, "configs": configs}


@app.get("/api/pricing")
async def pricing():
    return {"rows": PRICING_ROWS}


@app.get("/api/monitor/overview")
async def monitor_overview(
    days: int = Query(7, ge=1, le=90),
    page: int = Query(1, ge=1),
    page_size: int = Query(20, ge=1, le=100),
):
    from .monitor import get_monitor_overview
    return await asyncio.to_thread(get_monitor_overview, days, page, page_size)


# ---------- tasks ----------
@app.get("/api/tasks")
async def list_tasks(collection_id: int | None = None):
    return await get_repository().list_tasks(collection_id)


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
    name: str = Form(""),
    description: str = Form(""),
    collection_id: int | None = Form(None),
    files: list[UploadFile] = File(...),
):
    name = (name or "").strip()
    if not files:
        raise HTTPException(status_code=400, detail="请至少上传一个图片或 PDF 文件")
    payload = await _read_upload_payload(files)
    if not name:
        name = Path(payload[0][0]).stem.strip() or "未命名任务"
    try:
        return await get_repository().create_task(name, description.strip(), collection_id, payload)
    except NotFoundError:
        raise
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"上传处理失败: {exc}")


@app.post("/api/tasks/batch")
async def create_tasks_batch(
    collection_id: int | None = Form(None),
    files: list[UploadFile] = File(...),
):
    if not files:
        raise HTTPException(status_code=400, detail="请至少选择一个 PDF 文件")
    payload = await _read_upload_payload(files, pdf_only=True)
    repo = get_repository()
    created = []
    for idx, (filename, content, mime) in enumerate(payload, 1):
        task_name = Path(filename).stem.strip() or f"批量任务_{idx}"
        try:
            created.append(await repo.create_task(task_name, "批量上传 PDF", collection_id, [(filename, content, mime)]))
        except NotFoundError:
            raise
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"上传处理失败（{filename}）: {exc}")
    return {"count": len(created), "tasks": created}


@app.get("/api/tasks/{task_id}")
async def get_task(task_id: int):
    return await get_repository().get_task(task_id)


@app.put("/api/tasks/{task_id}/files/order")
async def reorder_files(task_id: int, body: ReorderBody):
    try:
        return await get_repository().reorder_files(task_id, body.file_ids)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.delete("/api/tasks/{task_id}")
async def delete_task(task_id: int):
    return await get_repository().delete_task(task_id)


# ---------- parsing runs (queued) ----------
@app.post("/api/tasks/{task_id}/runs", status_code=202)
async def create_run(task_id: int, body: RunBody):
    if body.strategy not in STRATEGIES:
        raise HTTPException(status_code=400, detail=f"未知解析策略: {body.strategy}")
    try:
        run_id = await asyncio.to_thread(
            get_job_queue().enqueue, task_id, body.strategy, body.config or {}
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    detail = await get_repository().get_run(run_id)
    return detail


@app.get("/api/tasks/{task_id}/runs")
async def list_task_runs(task_id: int):
    return await get_repository().list_task_runs(task_id)


@app.get("/api/tasks/{task_id}/runs/history")
async def list_task_run_history(task_id: int):
    return await get_repository().list_task_run_history(task_id)


@app.get("/api/runs/batch")
async def get_runs_batch(ids: str = Query(..., description="逗号分隔的 run id")):
    try:
        run_ids = [int(x) for x in ids.split(",") if x.strip()]
    except ValueError:
        raise HTTPException(status_code=400, detail="ids 必须是逗号分隔的整数")
    if len(run_ids) > 500:
        raise HTTPException(status_code=400, detail="一次最多查询 500 个 run")
    return await get_repository().get_runs_batch(run_ids)


@app.get("/api/runs/{run_id}")
async def get_run(run_id: int):
    return await get_repository().get_run(run_id)


@app.get("/api/runs/{run_id}/trace")
async def get_run_trace_api(run_id: int):
    """Workflow stage-by-stage trace (OCR -> blocks -> grouping -> clean -> ownership -> delivery)."""
    from .workflow_trace import build_run_trace
    try:
        return await asyncio.to_thread(build_run_trace, run_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@app.get("/api/runs/{run_id}/trace/artifact")
async def get_run_trace_artifact_api(run_id: int, path: str = Query(..., description="workflow 目录下的相对路径")):
    """Open a raw workflow artifact referenced by the trace view."""
    from .workflow_trace import resolve_trace_artifact
    try:
        artifact = await asyncio.to_thread(resolve_trace_artifact, run_id, path)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    if artifact is None:
        raise HTTPException(status_code=404, detail="Trace 产物文件不存在")
    return FileResponse(str(artifact))


@app.get("/api/runs/{run_id}/trace/state")
async def get_run_trace_state_api(
    run_id: int,
    page: int = Query(1, ge=1),
    stage: str = Query(..., description="状态图阶段：ocr/candidates/grouping/ownership/delivery"),
):
    """Return the exact candidate input image, or render other Trace states."""
    from .workflow_trace_states import STATE_IDS, candidate_input_image, render_state_image
    from .tencent_trace_states import TENCENT_STATE_IDS, render_tencent_state_image
    if stage in TENCENT_STATE_IDS:
        try:
            content = await asyncio.to_thread(render_tencent_state_image, run_id, page, stage)
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        return Response(content=content, media_type="image/png", headers={"Cache-Control": "private, max-age=300"})
    if stage not in STATE_IDS:
        raise HTTPException(status_code=400, detail=f"不支持的状态图阶段：{stage}")
    try:
        if stage == "candidates":
            actual = await asyncio.to_thread(candidate_input_image, run_id, page)
            if actual is not None:
                return FileResponse(
                    str(actual),
                    media_type="image/jpeg",
                    headers={"Cache-Control": "private, max-age=300"},
                )
        content = await asyncio.to_thread(render_state_image, run_id, page, stage)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    return Response(content=content, media_type="image/png", headers={"Cache-Control": "private, max-age=300"})


# ---------- standard annotations + one-click evaluation ----------
@app.get("/api/tasks/{task_id}/reference")
async def get_task_reference_api(task_id: int):
    from .references import get_task_reference
    ref = await asyncio.to_thread(get_task_reference, task_id)
    return ref or {"available": False, "task_id": task_id, "message": "该任务尚未标注"}


@app.get("/api/tasks/{task_id}/annotation")
async def get_task_annotation_api(task_id: int):
    from .references import get_task_reference
    ref = await asyncio.to_thread(get_task_reference, task_id)
    return ref or {"available": False, "task_id": task_id, "message": "该任务尚未标注"}


@app.put("/api/tasks/{task_id}/annotation")
async def save_task_annotation_api(task_id: int, body: AnnotationBody):
    from .references import save_task_annotation
    try:
        return await asyncio.to_thread(save_task_annotation, task_id, body.questions, "manual", "手动框选")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.delete("/api/tasks/{task_id}/annotation")
async def delete_task_annotation_api(task_id: int):
    from .references import delete_task_annotation
    return await asyncio.to_thread(delete_task_annotation, task_id)


@app.post("/api/tasks/{task_id}/annotation/import")
async def import_task_annotation_api(task_id: int, file: UploadFile = File(...)):
    from .references import import_task_annotation
    filename = file.filename or "annotation.json"
    if not filename.lower().endswith(".json"):
        raise HTTPException(status_code=400, detail="标注文件必须是 .json 文件")
    raw = await file.read()
    try:
        return await asyncio.to_thread(import_task_annotation, task_id, raw, filename)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/collections/{collection_id}/annotations/batch-import")
async def batch_import_collection_annotations_api(collection_id: int, files: list[UploadFile] = File(...)):
    from .references import batch_import_annotations
    if not files:
        raise HTTPException(status_code=400, detail="请选择标注文件夹或标注 JSON 文件")
    payload: list[tuple[str, bytes]] = []
    for f in files:
        name = f.filename or ""
        raw = await f.read()
        payload.append((name, raw))
    try:
        return await asyncio.to_thread(batch_import_annotations, collection_id, payload)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/api/tasks/{task_id}/reference/crop")
async def get_reference_crop_api(task_id: int, question_no: str = Query(...), occurrence: int = 0):
    from .evaluation import render_reference_crop_jpeg
    data = await asyncio.to_thread(render_reference_crop_jpeg, task_id, question_no, occurrence)
    if not data:
        raise HTTPException(status_code=404, detail="没有可展示的标准标注裁剪图")
    return Response(content=data, media_type="image/jpeg", headers={"Cache-Control": "no-store"})


@app.post("/api/runs/{run_id}/evaluate", status_code=202)
async def evaluate_run_api(run_id: int, body: RunEvalBody):
    from .evaluation import start_single_evaluation
    try:
        return await asyncio.to_thread(start_single_evaluation, run_id, bool(body.llm))
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@app.get("/api/runs/{run_id}/compare")
async def compare_question_api(run_id: int, question_no: str = Query(...), occurrence: int = 0,
                               side: str = Query("ref", pattern="^(ref|pred)$"),
                               order_idx: int | None = None):
    from .evaluation import render_compare_jpeg
    data = await asyncio.to_thread(render_compare_jpeg, run_id, question_no, occurrence, side, order_idx)
    if not data:
        raise HTTPException(status_code=404, detail="没有可展示的题目裁剪图")
    return Response(content=data, media_type="image/jpeg", headers={"Cache-Control": "no-store"})


@app.get("/api/runs/{run_id}/evaluations")
async def list_run_evaluations_api(run_id: int):
    from .evaluation import list_run_evaluations
    return await asyncio.to_thread(list_run_evaluations, run_id)


@app.get("/api/evaluations/{eval_id}")
async def get_evaluation_api(eval_id: int):
    from .evaluation import get_evaluation
    try:
        return await asyncio.to_thread(get_evaluation, eval_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@app.post("/api/evaluations/{eval_id}/human-reviews")
async def set_human_review_api(eval_id: int, body: HumanReviewBody):
    from .evaluation import set_human_review
    try:
        return await asyncio.to_thread(set_human_review, eval_id, body.order_idx, body.verdict, body.note)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/api/collections/{collection_id}/evaluation-options")
async def collection_evaluation_options_api(collection_id: int, task_ids: str | None = Query(None)):
    from .evaluation import collection_evaluation_options
    ids = None
    if task_ids:
        try:
            ids = [int(x) for x in task_ids.split(",") if x.strip()]
        except ValueError:
            raise HTTPException(status_code=400, detail="task_ids 必须是逗号分隔的整数")
    return await asyncio.to_thread(collection_evaluation_options, collection_id, ids)


@app.post("/api/collections/{collection_id}/evaluate", status_code=202)
async def evaluate_collection_api(collection_id: int, body: CollectionEvalBody):
    from .evaluation import start_collection_evaluation
    try:
        return await asyncio.to_thread(
            start_collection_evaluation, collection_id, bool(body.llm), body.task_ids, body.strategy
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/api/evaluation-batches/{batch_id}")
async def get_evaluation_batch_api(batch_id: str):
    from .evaluation import get_batch
    try:
        return await asyncio.to_thread(get_batch, batch_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@app.get("/")
async def index():
    idx = FRONTEND_DIR / "index.html"
    if not idx.exists():
        return {"message": "jsxst backend is running; frontend not built"}
    return FileResponse(str(idx))