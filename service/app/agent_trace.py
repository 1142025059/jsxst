"""Read-only execution Trace for the 切题 Agent (agent_react strategy).

Reads ``service/data/runs/run_<id>/agent_react/trace.json`` plus observation
images / final crops under the same run directory and returns one payload for
the Trace modal:

    initial input (pages + initial qwen3.5-ocr regions)
      -> step timeline (thought / action / action_input / observation / images)
      -> final finish result + delivery crops

No external calls, no run data mutation.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any
from urllib.parse import quote

from .config import DATA_DIR, RUN_DIR

SCHEMA_VERSION = 2
STRATEGY_ID = "agent_react"


def _load_json(path: Path, default: Any = None) -> Any:
    try:
        if path.is_file():
            return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        pass
    return default


def _media_url(path: Path | None) -> str | None:
    if path is None:
        return None
    try:
        p = Path(path).resolve()
        rel = p.relative_to(DATA_DIR.resolve()).as_posix()
    except Exception:
        return None
    return f"/media/{rel}"


def _artifact_url(run_id: int, rel: str) -> str:
    return f"/api/runs/{int(run_id)}/trace/artifact?path={quote(str(rel).replace(chr(92), '/'))}"


def _artifact(run_id: int, run_dir: Path, rel: str, label: str) -> dict[str, Any] | None:
    rel = str(rel or "").replace("\\", "/")
    if not rel:
        return None
    p = run_dir / rel
    if not p.is_file():
        return None
    return {
        "label": label,
        "path": rel,
        "url": _artifact_url(run_id, rel),
    }


def _safe_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except Exception:
        return default


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except Exception:
        return default


def _sum_usage(events: Any) -> dict[str, int]:
    prompt = completion = total = cached = 0
    for ev in events or []:
        if not isinstance(ev, dict):
            continue
        usage = ev.get("usage") if isinstance(ev.get("usage"), dict) else ev
        prompt += _safe_int(usage.get("prompt_tokens"))
        completion += _safe_int(usage.get("completion_tokens"))
        total += _safe_int(usage.get("total_tokens"))
        details = usage.get("prompt_tokens_details")
        if isinstance(details, dict):
            cached += _safe_int(details.get("cached_tokens"))
    if total == 0:
        total = prompt + completion
    return {"prompt_tokens": prompt, "completion_tokens": completion,
            "total_tokens": total, "cached_tokens": cached}


def _norm_bbox(box: Any) -> list[float] | None:
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        return None
    vals = []
    for v in box:
        try:
            vals.append(float(v))
        except Exception:
            return None
    return vals


def build_agent_run_trace(run_id: int, row: dict[str, Any]) -> dict[str, Any]:
    run_id = int(run_id)
    run_dir = RUN_DIR / f"run_{run_id}"
    work = run_dir / "agent_react"
    base = {
        "available": False,
        "schema_version": SCHEMA_VERSION,
        "kind": STRATEGY_ID,
        "run_id": run_id,
        "task_id": row.get("task_id"),
        "task_name": row.get("task_name"),
        "strategy": str(row.get("strategy") or STRATEGY_ID),
        "strategy_label": "切题 Agent",
    }
    trace_path = work / "trace.json"
    doc = _load_json(trace_path)
    if not isinstance(doc, dict):
        return {**base, "reason": "未找到 agent_react/trace.json（可能运行尚未开始、运行失败或产物已清理）"}

    # ---------- initial input pages ----------
    raw_pages = doc.get("pages") if isinstance(doc.get("pages"), list) else []
    initial_raw = doc.get("initial_regions") if isinstance(doc.get("initial_regions"), dict) else {}
    page_numbers: list[int] = []
    for idx, p in enumerate(raw_pages, 1):
        if not isinstance(p, dict):
            continue
        pno = _safe_int(p.get("page"), idx)
        if pno > 0 and pno not in page_numbers:
            page_numbers.append(pno)
    for k in initial_raw.keys():
        pno = _safe_int(k)
        if pno > 0 and pno not in page_numbers:
            page_numbers.append(pno)
    page_numbers.sort()
    if not page_numbers:
        page_numbers = [1]

    pages: list[dict[str, Any]] = []
    meta_by_page = { _safe_int(p.get("page")): p for p in raw_pages if isinstance(p, dict) }
    for pno in page_numbers:
        meta = meta_by_page.get(pno) or {}
        input_path = work / "input" / f"page{int(pno):04d}.jpg"
        if not input_path.is_file():
            cand = Path(str(meta.get("path") or ""))
            input_path = cand if cand.is_file() else input_path
        ir = initial_raw.get(str(pno)) if isinstance(initial_raw.get(str(pno)), dict) else {}
        raw_boxes = ir.get("boxes") if isinstance(ir.get("boxes"), list) else []
        boxes = [b for b in (_norm_bbox(x) for x in raw_boxes) if b is not None]
        raw_text = str(ir.get("raw_text") or "")
        pages.append({
            "page": pno,
            "width": _safe_int(ir.get("width") or meta.get("width")),
            "height": _safe_int(ir.get("height") or meta.get("height")),
            "url": _media_url(input_path),
            "initial_regions": boxes,
            "initial_box_count": len(boxes),
            "initial_error": ir.get("error"),
            "initial_raw_text": raw_text,
            "initial_artifact": _artifact(
                run_id, run_dir, f"agent_react/initial_regions/p{int(pno):03d}.json",
                f"初始 OCR 原始 JSON · p{pno}",
            ),
        })

    # ---------- step timeline ----------
    raw_steps = doc.get("steps") if isinstance(doc.get("steps"), list) else []
    steps: list[dict[str, Any]] = []
    for idx, s in enumerate(raw_steps, 1):
        if not isinstance(s, dict):
            continue
        step_no = _safe_int(s.get("step"), idx)
        img_items: list[dict[str, Any]] = []
        for rel in (s.get("observation_images") or []):
            rels = str(rel or "").replace("\\", "/")
            if not rels:
                continue
            p = work / rels
            url = _media_url(p) if p.is_file() else None
            if not url:
                continue
            img_items.append({
                "path": rels,
                "name": p.name,
                "url": url,
                "artifact_url": _artifact_url(run_id, f"agent_react/{rels}"),
            })
        ai = s.get("action_input")
        page_hint = None
        if isinstance(ai, dict) and ai.get("page") is not None:
            page_hint = _safe_int(ai.get("page")) or None
        ds_usage = s.get("deepseek_usage") if isinstance(s.get("deepseek_usage"), dict) else {}
        steps.append({
            "step": step_no,
            "thought": str(s.get("thought") or ""),
            "action": str(s.get("action") or ""),
            "action_input": ai if isinstance(ai, (dict, list)) else ai,
            "observation": str(s.get("observation") or ""),
            "observation_images": img_items,
            "seconds": _safe_float(s.get("seconds")),
            "deepseek_usage": ds_usage,
            "finish_reason": s.get("finish_reason"),
            "parse_error": s.get("parse_error"),
            "tool_error": s.get("tool_error"),
            "error": s.get("error"),
            "assistant_raw": str(s.get("assistant_raw") or ""),
            "candidates_after": s.get("candidates_after") if isinstance(s.get("candidates_after"), list) else None,
            "page_hint": page_hint,
        })

    # ---------- final delivery ----------
    final_qs = doc.get("final_questions") if isinstance(doc.get("final_questions"), list) else []
    last_candidates = doc.get("candidates") if isinstance(doc.get("candidates"), list) else []
    final_questions: list[dict[str, Any]] = []
    crops: list[dict[str, Any]] = []
    for idx, q in enumerate(final_qs, 1):
        if not isinstance(q, dict):
            continue
        number = str(q.get("number") or idx)
        frags = []
        for f in (q.get("fragments") or []):
            if not isinstance(f, dict):
                continue
            bbox = _norm_bbox(f.get("bbox"))
            frags.append({"page": _safe_int(f.get("page"), 1), "bbox": bbox})
        final_questions.append({"qi": idx, "number": number, "fragments": frags})
        crop_path = run_dir / "crops" / f"q_{idx:03d}.png"
        crop_url = _media_url(crop_path) if crop_path.is_file() else None
        if crop_url:
            crops.append({"qi": idx, "number": number, "url": crop_url, "fragments": frags})

    # ---------- signals for bad-case triage ----------
    signals: list[dict[str, str]] = []
    stop_reason = str(doc.get("stop_reason") or "")
    row_status = str(row.get("status") or "")
    row_error = str(row.get("error") or "")
    if row_status == "failed":
        signals.append({"level": "error", "message": f"运行失败：{row_error or (stop_reason or '未知原因')}" })
    elif stop_reason and stop_reason not in ("finished", "running"):
        signals.append({"level": "error", "message": f"未正常 finish：{stop_reason}"})
    elif stop_reason == "running":
        signals.append({"level": "warn", "message": "Trace 处于运行中状态（尚未 finish）"})
    if not final_qs and stop_reason != "running":
        signals.append({"level": "warn", "message": f"未产生最终提交结果，最后候选 {len(last_candidates)} 题"})
    for s in steps:
        if s.get("parse_error") or s.get("error"):
            signals.append({"level": "warn", "message": f"第 {s['step']} 步解析/执行异常：{s.get('parse_error') or s.get('error')}"})
        if s.get("tool_error"):
            signals.append({"level": "warn", "message": f"第 {s['step']} 步工具异常：{s['tool_error']}"})
        if s.get("action") and s.get("finish_reason") and s.get("finish_reason") != "stop":
            signals.append({"level": "warn", "message": f"第 {s['step']} 步模型 finish_reason={s.get('finish_reason')}"})

    ds_usage = _sum_usage(doc.get("deepseek_usage_events"))
    qwen_events = doc.get("qwen_usage_events") if isinstance(doc.get("qwen_usage_events"), list) else []
    qwen_usage = _sum_usage(qwen_events)

    artifacts: list[dict[str, Any]] = []
    for rel, label in (
        ("agent_react/trace.json", "原始 trace.json"),
        ("agent_react/predictions.json", "predictions.json"),
    ):
        a = _artifact(run_id, run_dir, rel, label)
        if a:
            artifacts.append(a)

    agent = {
        "kind": STRATEGY_ID,
        "controller_model": str(doc.get("controller_model") or "deepseek-flash"),
        "ocr_model": str(doc.get("ocr_model") or "qwen3.5-ocr"),
        "max_steps": _safe_int(doc.get("max_steps")),
        "step_count": len(steps),
        "stop_reason": stop_reason,
        "finish_reason": str(doc.get("finish_reason") or ""),
        "seconds": _safe_float(doc.get("seconds")),
        "pages": pages,
        "steps": steps,
        "final_questions": final_questions,
        "last_candidates": last_candidates,
        "crops": crops,
        "usage": {
            "deepseek": ds_usage,
            "qwen": qwen_usage,
            "qwen_calls": len(qwen_events),
            "deepseek_calls": len(doc.get("deepseek_usage_events") or []),
        },
        "artifacts": artifacts,
        "task_id": row.get("task_id"),
        "task_name": row.get("task_name"),
        "run_status": row_status,
        "run_error": row_error,
    }

    return {
        **base,
        "available": True,
        "signals": signals[:30],
        "agent": agent,
        "generated_from": ["agent_react/trace.json"],
    }