"""Parsing run execution and persistence for background workers."""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from .blob_storage import get_blob_storage
from .config import DATA_DIR, RUN_DIR, STRATEGIES
from .db import db, dumps, loads, now_iso
from .files import crop_image_from_pages, get_page_previews, media_url
from .strategies.common import StrategyError, StrategyResult
from .strategies.tencent import run_tencent_async
from .strategies.aliyun_cut import run_aliyun_cut
from .strategies.workflow import run_workflow
from .strategies.workflow2 import run_workflow2
from .strategies.agent_react import run_agent_react

LLM_PROVIDERS = {"dashscope", "deepseek", "openai", "qwen", "tencent_llm"}


def _summarize_usage(usage: list[dict[str, Any]]) -> dict[str, Any]:
    api_calls = sum(int(u.get("calls") or 0) for u in usage)
    llm_calls = sum(int(u.get("calls") or 0) for u in usage if u.get("provider") in LLM_PROVIDERS)
    total_tokens = sum(int(u.get("total_tokens") or 0) for u in usage)
    prompt_tokens = sum(int(u.get("prompt_tokens") or 0) for u in usage)
    completion_tokens = sum(int(u.get("completion_tokens") or 0) for u in usage)
    cost_cny = round(sum(float(u.get("cost_cny") or 0.0) for u in usage), 6)
    cost_usd = round(sum(float(u.get("cost_usd") or 0.0) for u in usage), 8)
    return {
        "api_calls": api_calls,
        "llm_calls": llm_calls,
        "other_calls": max(0, api_calls - llm_calls),
        "total_tokens": total_tokens,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "cost_cny": cost_cny,
        "cost_usd": cost_usd,
    }


def process_run(run_id: int) -> None:
    """Execute one already-claimed run and persist its outcome."""
    with db() as conn:
        row = conn.execute("SELECT * FROM parsing_runs WHERE id=?", (run_id,)).fetchone()
        if not row:
            return
        task_id = int(row["task_id"])
        strategy = str(row["strategy"])
        config = loads(row["config_json"], {}) or {}
        page_rows = get_page_previews(conn, task_id)

    store = get_blob_storage()
    for p in page_rows:
        p["local_preview_path"] = str(store.local_path(p["preview_path"]))

    run_dir = RUN_DIR / f"run_{run_id}"
    run_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    result: StrategyResult | None = None
    error: str | None = None
    usage_records: list[dict[str, Any]] = []
    try:
        if strategy == "tencent_async":
            result = run_tencent_async(page_rows, run_dir, config)
        elif strategy == "aliyun_cut":
            result = run_aliyun_cut(page_rows, run_dir, config)
        elif strategy == "workflow_7bad":
            result = run_workflow(page_rows, run_dir, config)
        elif strategy == "workflow2":
            result = run_workflow2(page_rows, run_dir, config)
        elif strategy == "agent_react":
            result = run_agent_react(page_rows, run_dir, config)
        else:
            raise StrategyError(f"未知解析策略: {strategy}")
        usage_records = result.usage
    except Exception as exc:
        error = str(exc) or f"{type(exc).__name__}"
        if isinstance(exc, StrategyError):
            usage_records = exc.usage
        elif hasattr(exc, "usage"):
            usage_records = getattr(exc, "usage") or []

    duration_ms = round((time.perf_counter() - t0) * 1000)
    if result is not None and isinstance(result.meta, dict):
        # OCR result reuse must also reuse the original OCR wall time in total run duration,
        # so reported run timing reflects a full OCR run instead of getting an artificial speedup.
        duration_ms += max(0, int(result.meta.get("ocr_reused_wall_ms") or 0))
    finished_at = now_iso()
    totals = _summarize_usage(usage_records)

    if result is not None:
        # generate one stacked crop per question from original ordered page previews
        page_preview_paths = {int(p["page_order"]): Path(p["local_preview_path"]) for p in page_rows}
        crops_dir = run_dir / "crops"
        crops_dir.mkdir(parents=True, exist_ok=True)
        for q in result.questions:
            if q.get("crop_path"):
                continue
            crop_rel = None
            if q.get("fragments"):
                crop_path = crops_dir / f"q_{int(q['order']):03d}.png"
                try:
                    crop_image_from_pages(page_preview_paths, q["fragments"], crop_path)
                    if crop_path.exists():
                        crop_rel = str(crop_path.relative_to(DATA_DIR)).replace("\\", "/")
                except Exception:
                    crop_rel = None
            q["crop_path"] = crop_rel

        with db() as conn:
            conn.execute("DELETE FROM run_questions WHERE run_id=?", (run_id,))
            for q in result.questions:
                conn.execute(
                    """INSERT INTO run_questions (run_id, sort_order, question_no, page,
                       fragments_json, text, crop_path, raw_json)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        run_id,
                        int(q.get("order") or 0),
                        str(q.get("question_no") or ""),
                        int(q.get("page") or 1) if q.get("page") is not None else None,
                        dumps(q.get("fragments") or []),
                        q.get("text") or "",
                        q.get("crop_path"),
                        dumps({k: v for k, v in q.items() if k not in ("fragments",)}),
                    ),
                )
            conn.execute(
                """UPDATE parsing_runs SET status='success', finished_at=?, duration_ms=?,
                   error=NULL, api_calls=?, llm_calls=?, other_calls=?,
                   total_tokens=?, prompt_tokens=?, completion_tokens=?,
                   cost_cny=?, cost_usd=?, total_pages=?, question_count=?,
                   usage_json=?, result_json=? WHERE id=?""",
                (
                    finished_at, duration_ms, totals["api_calls"], totals["llm_calls"], totals["other_calls"],
                    totals["total_tokens"], totals["prompt_tokens"], totals["completion_tokens"],
                    totals["cost_cny"], totals["cost_usd"], int(result.total_pages or len(page_rows)),
                    len(result.questions), dumps(usage_records), dumps(result.meta or {}), run_id,
                ),
            )
    else:
        with db() as conn:
            conn.execute(
                """UPDATE parsing_runs SET status='failed', finished_at=?, duration_ms=?,
                   error=?, api_calls=?, llm_calls=?, other_calls=?,
                   total_tokens=?, prompt_tokens=?, completion_tokens=?,
                   cost_cny=?, cost_usd=?, question_count=0,
                   usage_json=?, result_json='{}' WHERE id=?""",
                (
                    finished_at, duration_ms, (error or "unknown error")[:4000],
                    totals["api_calls"], totals["llm_calls"], totals["other_calls"],
                    totals["total_tokens"], totals["prompt_tokens"], totals["completion_tokens"],
                    totals["cost_cny"], totals["cost_usd"], dumps(usage_records), run_id,
                ),
            )


def run_summary(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": row["id"],
        "task_id": row["task_id"],
        "strategy": row["strategy"],
        "strategy_label": row["strategy_label"] or (STRATEGIES.get(row["strategy"], {}) or {}).get("name", row["strategy"]),
        "status": row["status"],
        "queued_at": row.get("queued_at") if isinstance(row, dict) else row["queued_at"],
        "started_at": row["started_at"],
        "finished_at": row["finished_at"],
        "heartbeat_at": row["heartbeat_at"] if "heartbeat_at" in row.keys() else None,
        "worker_id": row["worker_id"] if "worker_id" in row.keys() else None,
        "attempt": row["attempt"] if "attempt" in row.keys() else 0,
        "duration_ms": row["duration_ms"],
        "error": row["error"],
        "api_calls": row["api_calls"],
        "llm_calls": row["llm_calls"],
        "other_calls": row["other_calls"],
        "total_tokens": row["total_tokens"],
        "prompt_tokens": row["prompt_tokens"],
        "completion_tokens": row["completion_tokens"],
        "cost_cny": row["cost_cny"],
        "cost_usd": row["cost_usd"],
        "total_pages": row["total_pages"],
        "question_count": row["question_count"],
    }


def get_run_detail(conn, run_id: int) -> dict[str, Any] | None:
    row = conn.execute("SELECT * FROM parsing_runs WHERE id=?", (run_id,)).fetchone()
    if not row:
        return None
    d = run_summary(dict(row))
    d["config"] = loads(row["config_json"], {})
    d["usage"] = loads(row["usage_json"], [])
    d["meta"] = loads(row["result_json"], {})
    qrows = conn.execute(
        "SELECT * FROM run_questions WHERE run_id=? ORDER BY sort_order, id", (run_id,)
    ).fetchall()
    qs = []
    for qr in qrows:
        qd = dict(qr)
        qd["fragments"] = loads(qd.pop("fragments_json"), [])
        qd["raw"] = loads(qd.pop("raw_json"), {})
        qd["crop_url"] = media_url(qd.get("crop_path"))
        qs.append(qd)
    d["questions"] = qs
    return d