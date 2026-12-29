"""Read-only operational statistics for the monitoring page.

The monitor is intentionally derived from the durable SQLite tables, so it
survives service restarts and does not keep a second in-memory counter that can
drift from the real run history.
"""
from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any

from .db import db, now_iso


def _safe_int(value: Any) -> int:
    try:
        return int(value or 0)
    except (TypeError, ValueError):
        return 0


def _safe_float(value: Any) -> float:
    try:
        return float(value or 0)
    except (TypeError, ValueError):
        return 0.0


def _normalize_aggregate(row: Any) -> dict[str, Any]:
    return {
        "runs": _safe_int(row["runs"]),
        "success": _safe_int(row["success"]),
        "failed": _safe_int(row["failed"]),
        "running": _safe_int(row["running"]),
        "queued": _safe_int(row["queued"]),
        "api_calls": _safe_int(row["api_calls"]),
        "llm_calls": _safe_int(row["llm_calls"]),
        "other_calls": _safe_int(row["other_calls"]),
        "tokens": _safe_int(row["tokens"]),
        "cost_cny": round(_safe_float(row["cost_cny"]), 6),
        "avg_duration_ms": round(_safe_float(row["avg_duration_ms"]), 1) if row["avg_duration_ms"] is not None else None,
    }


_AGG_SELECT = """
    COUNT(*) AS runs,
    SUM(CASE WHEN status = 'success' THEN 1 ELSE 0 END) AS success,
    SUM(CASE WHEN status = 'failed' THEN 1 ELSE 0 END) AS failed,
    SUM(CASE WHEN status = 'running' THEN 1 ELSE 0 END) AS running,
    SUM(CASE WHEN status = 'queued' THEN 1 ELSE 0 END) AS queued,
    COALESCE(SUM(api_calls), 0) AS api_calls,
    COALESCE(SUM(llm_calls), 0) AS llm_calls,
    COALESCE(SUM(other_calls), 0) AS other_calls,
    COALESCE(SUM(total_tokens), 0) AS tokens,
    COALESCE(SUM(cost_cny), 0) AS cost_cny,
    AVG(CASE WHEN status = 'success' AND duration_ms IS NOT NULL THEN duration_ms END) AS avg_duration_ms
"""

# 已废弃方案不纳入运行监控统计：Agent 视觉提取、旧版 7 bad case 验证工作流。
# 当前“切题工作流”的 strategy 同为 workflow_7bad，但 label 为“切题工作流”，因此按 label 区分旧验证版。
_ACTIVE_RUN_FILTER = """
    NOT (
        strategy = 'agent_vision'
        OR (strategy = 'workflow_7bad' AND COALESCE(strategy_label, '') LIKE '%7 bad case%')
    )
"""


def _query_overview(days: int, page: int, page_size: int) -> dict[str, Any]:
    today = datetime.now().astimezone().date()
    today_text = today.isoformat()
    first_day = today - timedelta(days=max(0, days - 1))

    with db() as conn:
        total = _normalize_aggregate(conn.execute(
            f"SELECT {_AGG_SELECT} FROM parsing_runs WHERE {_ACTIVE_RUN_FILTER}"
        ).fetchone())
        today_row = _normalize_aggregate(conn.execute(
            f"""
            SELECT {_AGG_SELECT}
            FROM parsing_runs
            WHERE {_ACTIVE_RUN_FILTER}
              AND substr(COALESCE(queued_at, started_at, finished_at), 1, 10) = ?
            """,
            (today_text,),
        ).fetchone())

        daily_rows = conn.execute(
            f"""
            SELECT
                substr(COALESCE(queued_at, started_at, finished_at), 1, 10) AS day,
                {_AGG_SELECT}
            FROM parsing_runs
            WHERE {_ACTIVE_RUN_FILTER}
              AND substr(COALESCE(queued_at, started_at, finished_at), 1, 10) >= ?
              AND substr(COALESCE(queued_at, started_at, finished_at), 1, 10) <= ?
            GROUP BY day
            ORDER BY day ASC
            """,
            (first_day.isoformat(), today_text),
        ).fetchall()
        daily_by_day = {str(r["day"]): _normalize_aggregate(r) for r in daily_rows}

        strategy_rows = conn.execute(
            f"""
            SELECT
                COALESCE(strategy_label, strategy) AS label,
                strategy,
                {_AGG_SELECT}
            FROM parsing_runs
            WHERE {_ACTIVE_RUN_FILTER}
            GROUP BY strategy, COALESCE(strategy_label, strategy)
            ORDER BY runs DESC, strategy ASC
            """
        ).fetchall()

        runs_total = _safe_int(conn.execute(
            f"SELECT COUNT(*) AS n FROM parsing_runs WHERE {_ACTIVE_RUN_FILTER}"
        ).fetchone()["n"])
        total_pages = max(1, (runs_total + page_size - 1) // page_size)
        # Clamp an out-of-range page (e.g. after deleting runs) to the last page.
        page_no = max(1, min(page, total_pages))
        run_rows = conn.execute(
            f"""
            SELECT
                r.id AS run_id,
                r.task_id,
                t.name AS task_name,
                t.collection_id,
                r.strategy,
                COALESCE(r.strategy_label, r.strategy) AS strategy_label,
                r.status,
                r.queued_at,
                r.started_at,
                r.finished_at,
                r.duration_ms,
                r.question_count,
                r.total_pages,
                r.api_calls,
                r.llm_calls,
                r.other_calls,
                r.total_tokens,
                r.cost_cny,
                r.error
            FROM parsing_runs r
            LEFT JOIN tasks t ON t.id = r.task_id
            WHERE NOT (
                r.strategy = 'agent_vision'
                OR (r.strategy = 'workflow_7bad' AND COALESCE(r.strategy_label, '') LIKE '%7 bad case%')
            )
            ORDER BY COALESCE(r.started_at, r.queued_at, r.finished_at) DESC, r.id DESC
            LIMIT ? OFFSET ?
            """,
            (page_size, (page_no - 1) * page_size),
        ).fetchall()

        eval_total = conn.execute("SELECT COUNT(*) AS n FROM run_evaluations").fetchone()["n"]
        eval_today = conn.execute(
            """
            SELECT COUNT(*) AS n,
                   COALESCE(SUM(llm_used), 0) AS llm_used,
                   COALESCE(SUM(llm_pass), 0) AS llm_pass,
                   COALESCE(SUM(llm_fail), 0) AS llm_fail
            FROM run_evaluations
            WHERE substr(COALESCE(created_at, finished_at), 1, 10) = ?
            """,
            (today_text,),
        ).fetchone()

    daily: list[dict[str, Any]] = []
    for idx in range(days):
        day = (first_day + timedelta(days=idx)).isoformat()
        agg = daily_by_day.get(day) or _normalize_aggregate({
            "runs": 0, "success": 0, "failed": 0, "running": 0, "queued": 0,
            "api_calls": 0, "llm_calls": 0, "other_calls": 0, "tokens": 0,
            "cost_cny": 0, "avg_duration_ms": None,
        })
        daily.append({"date": day, **agg})

    strategies = []
    for row in strategy_rows:
        item = _normalize_aggregate(row)
        item.update({
            "strategy": row["strategy"],
            "label": row["label"],
        })
        strategies.append(item)

    runs = []
    for row in run_rows:
        item = dict(row)
        item["api_calls"] = _safe_int(item.get("api_calls"))
        item["llm_calls"] = _safe_int(item.get("llm_calls"))
        item["other_calls"] = _safe_int(item.get("other_calls"))
        item["total_tokens"] = _safe_int(item.get("total_tokens"))
        item["question_count"] = _safe_int(item.get("question_count"))
        item["total_pages"] = _safe_int(item.get("total_pages"))
        item["duration_ms"] = _safe_int(item.get("duration_ms")) if item.get("duration_ms") is not None else None
        item["cost_cny"] = round(_safe_float(item.get("cost_cny")), 6)
        runs.append(item)

    completed = total["success"] + total["failed"]
    success_rate = round(total["success"] / completed * 100, 1) if completed else None

    return {
        "generated_at": now_iso(),
        "today": today_text,
        "days": days,
        "summary": {
            **total,
            "today_runs": today_row["runs"],
            "today_success": today_row["success"],
            "today_failed": today_row["failed"],
            "today_api_calls": today_row["api_calls"],
            "today_llm_calls": today_row["llm_calls"],
            "today_other_calls": today_row["other_calls"],
            "today_tokens": today_row["tokens"],
            "today_cost_cny": today_row["cost_cny"],
            "today_avg_duration_ms": today_row["avg_duration_ms"],
            "success_rate": success_rate,
            "evaluations_total": _safe_int(eval_total),
            "evaluations_today": _safe_int(eval_today["n"]),
            "eval_llm_used_today": _safe_int(eval_today["llm_used"]),
            "eval_llm_pass_today": _safe_int(eval_today["llm_pass"]),
            "eval_llm_fail_today": _safe_int(eval_today["llm_fail"]),
        },
        "daily": daily,
        "strategies": strategies,
        "runs": runs,
        "runs_pagination": {
            "page": page_no,
            "page_size": page_size,
            "total": runs_total,
            "total_pages": total_pages,
        },
    }


def get_monitor_overview(days: int = 7, page: int = 1, page_size: int = 20) -> dict[str, Any]:
    return _query_overview(
        days=max(1, min(90, int(days))),
        page=max(1, int(page)),
        page_size=max(1, min(100, int(page_size))),
    )