"""Read-only execution Trace for the Tencent Cloud async question-split strategy.

Reads ``run_<id>/tencent_raw_response.json`` + ``tencent_input.pdf`` + the run /
usage rows in SQLite and reconstructs the whole pipeline:

    输入原页
      -> SubmitQuestionSplitJob（提交合成 PDF）
      -> DescribeQuestionSplitJob 轮询（RUN / DONE / FAIL）
      -> 腾讯云原始返回（QuestionInfo[].ResultList 原始条目框）
      -> 归一化（空容器展开 / 嵌套文本合并 / 重复与选项碎片归并 / 顺序编号 1..N）
      -> 最终交付片段 + 裁图

The normalization mapping is rebuilt with the exact same pure functions used by
``strategies.tencent`` (no external calls, nothing written back to the run dir).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from urllib.parse import quote

from .config import DATA_DIR, RUN_DIR, TENCENT_PRICE_PER_PAGE_CNY
from .db import db, loads
from .strategies import tencent as tencent_strategy

SCHEMA_VERSION = 1
STRATEGY_ID = "tencent_async"


def _load_json(path: Path, default: Any = None) -> Any:
    try:
        if path.is_file():
            return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        pass
    return default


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
    return {"label": label, "path": rel, "url": _artifact_url(run_id, rel)}


def _source_key(src: Any) -> str:
    """Canonical label key for a ResultList source: ``1-5`` / ``1-5>2`` (nested)."""
    if not isinstance(src, dict):
        return ""
    qi = src.get("qi_page")
    ri = src.get("result_index")
    if qi is None or ri is None:
        return ""
    key = f"{_safe_int(qi)}-{_safe_int(ri)}"
    for step in src.get("nested_path") or []:
        key += f">{_safe_int(step)}"
    return key


def _source_label(src: Any) -> str:
    key = _source_key(src)
    return f"R{key}" if key else ""


def _labels(sources: Any) -> list[str]:
    out: list[str] = []
    for s in sources or []:
        k = _source_key(s)
        if k:
            out.append(f"R{k}")
    return out


def _fragments_of(frags: Any) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for f in frags or []:
        if not isinstance(f, dict):
            continue
        out.append({
            "page": _safe_int(f.get("page"), 1),
            "bbox_norm": f.get("bbox_norm"),
            "bbox_api": f.get("bbox_api"),
            "coord_index": f.get("coord_index"),
        })
    return out


def _collect_nested_quads(
    item: dict[str, Any],
    parent_label: str,
    qi_page: int,
    page_meta: dict[int, dict[str, Any]],
    depth: int = 0,
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    if depth >= 6:
        return out
    for ni, sub in enumerate(tencent_strategy._nested_result_nodes(item), 1):
        if not isinstance(sub, dict):
            continue
        sub_label = f"{parent_label}>{ni}"
        frags = tencent_strategy._quads_to_fragments(
            sub.get("Coord"), sub.get("CoordPageIndex"), qi_page, page_meta
        )
        for f in _fragments_of(frags):
            out.append({
                "label": sub_label,
                "page": f["page"],
                "bbox_norm": f["bbox_norm"],
                "bbox_api": f["bbox_api"],
            })
        out.extend(_collect_nested_quads(sub, sub_label, qi_page, page_meta, depth + 1))
    return out


def _parsed_entry(raw_item: dict[str, Any]) -> dict[str, Any]:
    source = raw_item.get("source") if isinstance(raw_item.get("source"), dict) else {}
    key = _source_key(source)
    return {
        "key": key,
        "label": f"R{key}" if key else "R?",
        "source": source,
        "nested_path": source.get("nested_path") or [],
        "fragments": _fragments_of(raw_item.get("fragments")),
        "text": str(raw_item.get("text") or ""),
        "question_text": str(raw_item.get("question_text") or ""),
        "option_text": str(raw_item.get("option_text") or ""),
        "figure_text": str(raw_item.get("figure_text") or ""),
        "table_text": str(raw_item.get("table_text") or ""),
        "is_option_only": bool(tencent_strategy._is_option_only_item(raw_item)),
    }


def _snippet(text: str, limit: int = 160) -> str:
    flat = " ".join(str(text or "").split())
    return flat if len(flat) <= limit else flat[: limit - 1] + "…"


def analyze_tencent_raw(resp: dict[str, Any]) -> dict[str, Any]:
    """Parse the raw Tencent response the same way the strategy does, plus labels.

    Read-only: every parsed item is annotated with its mapping to the final
    sequential question number (``map_order`` / ``map_role`` / ``status``).
    """
    qinfos = [q for q in (resp.get("QuestionInfo") or []) if isinstance(q, dict)]
    page_meta: dict[int, dict[str, Any]] = {}
    for pi, qi in enumerate(qinfos, 1):
        page_meta[pi] = {
            "Width": float(qi.get("Width") or 1000),
            "Height": float(qi.get("Height") or 1),
            "PageIndex": qi.get("PageIndex"),
        }

    top_items: list[dict[str, Any]] = []
    parsed_items: list[dict[str, Any]] = []
    for qi_page, qi in enumerate(qinfos, 1):
        for rl_idx, item in enumerate(qi.get("ResultList") or [], 1):
            if not isinstance(item, dict):
                continue
            label = f"R{qi_page}-{rl_idx}"
            src = {"qi_page": qi_page, "result_index": rl_idx}
            nested_nodes = tencent_strategy._nested_result_nodes(item)
            q_text, opt_text, fig_text, table_text = tencent_strategy._item_direct_texts(item)
            has_direct = any((q_text, opt_text, fig_text, table_text)) or bool(item.get("Figure"))
            mode = "normal"
            if nested_nodes:
                mode = "nested_merge" if has_direct else "flatten"
            outs = tencent_strategy._parse_result_item(item, qi_page, page_meta, src)
            quads = _fragments_of(tencent_strategy._quads_to_fragments(
                item.get("Coord"), item.get("CoordPageIndex"), qi_page, page_meta
            ))
            nested_quads = _collect_nested_quads(item, label, qi_page, page_meta)
            out_keys = [_source_key(o.get("source")) for o in outs]
            entries = [_parsed_entry(o) for o in outs]
            parsed_items.extend(entries)
            text_parts = [e["text"] for e in entries if e.get("text")]
            top_items.append({
                "label": label,
                "qi_page": qi_page,
                "result_index": rl_idx,
                "coord_count": len(item.get("Coord") or []),
                "nested_count": len(nested_nodes),
                "mode": mode,
                "has_direct": bool(has_direct),
                "quads": quads,
                "nested_quads": nested_quads,
                "out_keys": out_keys,
                "out_count": len(entries),
                "text": _snippet("\n".join(text_parts) or q_text or opt_text or fig_text or table_text),
                "is_option_only": bool(len(entries) == 1 and entries[0].get("is_option_only")),
            })

    norm_questions = tencent_strategy.normalize_response(resp) if qinfos else []
    key_map: dict[str, dict[str, Any]] = {}
    for q in norm_questions:
        order = _safe_int(q.get("order"))
        pk = _source_key(q.get("source"))
        if pk:
            key_map[pk] = {"order": order, "role": "primary"}
        for s in q.get("merged_option_sources") or []:
            k = _source_key(s)
            if k:
                key_map[k] = {"order": order, "role": "option"}
        for s in q.get("merged_duplicate_sources") or []:
            k = _source_key(s)
            if k:
                key_map[k] = {"order": order, "role": "duplicate"}

    for pi in parsed_items:
        m = key_map.get(pi["key"])
        pi["map_order"] = m["order"] if m else None
        pi["map_role"] = m["role"] if m else None
        if not m:
            pi["status"] = "unmatched"
        elif m["role"] == "primary":
            pi["status"] = "kept"
        elif m["role"] == "option":
            pi["status"] = "merged_option"
        else:
            pi["status"] = "merged_duplicate"

    for t in top_items:
        outcomes = []
        for k in t["out_keys"]:
            m = key_map.get(k)
            outcomes.append({
                "key": k,
                "label": f"R{k}",
                "order": m["order"] if m else None,
                "role": m["role"] if m else None,
            })
        t["outcomes"] = outcomes
        if t["mode"] == "flatten":
            t["status"] = "flattened"
        elif len(outcomes) == 1:
            role = outcomes[0].get("role")
            t["status"] = {
                "primary": "kept", "option": "merged_option", "duplicate": "merged_duplicate",
            }.get(str(role), "unmatched")
        else:
            t["status"] = "kept" if any(o.get("order") for o in outcomes) else "unmatched"

    return {
        "page_meta": page_meta,
        "top_items": top_items,
        "parsed_items": parsed_items,
        "norm_questions": norm_questions,
        "key_map": key_map,
    }


def _load_db_questions(run_id: int) -> list[dict[str, Any]]:
    with db() as conn:
        rows = conn.execute(
            "SELECT * FROM run_questions WHERE run_id=? ORDER BY sort_order, id", (run_id,)
        ).fetchall()
    out: list[dict[str, Any]] = []
    for idx, qr in enumerate(rows, 1):
        raw = loads(qr["raw_json"], {}) or {}
        order = _safe_int(raw.get("order") or qr["sort_order"] or idx, idx)
        fragments = _fragments_of(loads(qr["fragments_json"], []) or [])
        out.append({
            "order": order,
            "number": str(qr["question_no"] or raw.get("question_no") or order),
            "fragments": fragments,
            "text": str(qr["text"] or raw.get("text") or ""),
            "source": raw.get("source") if isinstance(raw.get("source"), dict) else {},
            "merged_option_sources": raw.get("merged_option_sources") or [],
            "merged_duplicate_sources": raw.get("merged_duplicate_sources") or [],
            "crop_path": qr["crop_path"],
        })
    return out


def _load_task_pages(task_id: Any) -> list[dict[str, Any]]:
    if task_id is None:
        return []
    with db() as conn:
        rows = conn.execute(
            "SELECT page_order, preview_path, width, height FROM task_pages WHERE task_id=? ORDER BY page_order",
            (int(task_id),),
        ).fetchall()
    return [dict(r) for r in rows]


def build_tencent_run_trace(run_id: int, row: dict[str, Any]) -> dict[str, Any]:
    run_id = int(run_id)
    run_dir = RUN_DIR / f"run_{run_id}"
    base = {
        "available": False,
        "schema_version": SCHEMA_VERSION,
        "kind": STRATEGY_ID,
        "run_id": run_id,
        "task_id": row.get("task_id"),
        "task_name": row.get("task_name"),
        "strategy": str(row.get("strategy") or STRATEGY_ID),
        "strategy_label": "腾讯云异步试卷切题",
    }

    usage_list = loads(row.get("usage_json"), []) or []
    meta = loads(row.get("result_json"), {}) or {}
    if not isinstance(meta, dict):
        meta = {}
    usage_rec: dict[str, Any] = {}
    for u in usage_list:
        if isinstance(u, dict) and u.get("provider") == "tencent":
            usage_rec = u
            if u.get("operation") == "async_paper_split":
                break
    detail = usage_rec.get("detail") if isinstance(usage_rec.get("detail"), dict) else {}
    polls_raw = detail.get("polls") if isinstance(detail.get("polls"), list) else []
    polls: list[dict[str, Any]] = []
    for i, p in enumerate(polls_raw, 1):
        if not isinstance(p, dict):
            continue
        polls.append({
            "index": i,
            "status": str(p.get("status") or ""),
            "http_status": p.get("http_status"),
            "elapsed_ms": _safe_int(p.get("elapsed_ms")),
            "error": p.get("error"),
            "exception": p.get("exception"),
        })

    raw_path = run_dir / "tencent_raw_response.json"
    resp = _load_json(raw_path)
    has_raw = isinstance(resp, dict)
    if has_raw and "QuestionInfo" not in resp and isinstance(resp.get("Response"), dict):
        inner = resp["Response"]
        if "QuestionInfo" in inner:
            resp = inner
    if not has_raw and not usage_rec:
        reason = str(row.get("error") or "运行尚未产生腾讯云调用记录或原始返回")
        return {**base, "reason": f"未找到腾讯云 Trace 产物（{reason}）"}

    pdf_path = run_dir / "tencent_input.pdf"
    pdf_info = {
        "exists": pdf_path.is_file(),
        "size_bytes": pdf_path.stat().st_size if pdf_path.is_file() else None,
        "artifact": _artifact(run_id, run_dir, "tencent_input.pdf", "提交给腾讯云的合成 PDF"),
    }
    raw_artifact = _artifact(run_id, run_dir, "tencent_raw_response.json", "腾讯云原始返回 tencent_raw_response.json")

    analysis = analyze_tencent_raw(resp) if has_raw else None
    top_items = analysis["top_items"] if analysis else []
    parsed_items = analysis["parsed_items"] if analysis else []
    norm_questions = analysis["norm_questions"] if analysis else []
    has_qinfo = bool(analysis and analysis.get("page_meta"))

    db_questions = _load_db_questions(run_id)
    # Delivery questions come from the DB when present (what the run actually
    # delivered); otherwise fall back to the recomputed normalization.
    src_questions: list[dict[str, Any]] = []
    if db_questions:
        for q in db_questions:
            src_questions.append({
                "order": q["order"],
                "number": q["number"],
                "fragments": q["fragments"],
                "text": q["text"],
                "source": q["source"],
                "merged_option_sources": q["merged_option_sources"],
                "merged_duplicate_sources": q["merged_duplicate_sources"],
                "crop_path": q["crop_path"],
            })
    else:
        for q in norm_questions:
            src_questions.append({
                "order": _safe_int(q.get("order")),
                "number": str(q.get("question_no") or q.get("order") or ""),
                "fragments": _fragments_of(q.get("fragments")),
                "text": str(q.get("text") or ""),
                "source": q.get("source") if isinstance(q.get("source"), dict) else {},
                "merged_option_sources": q.get("merged_option_sources") or [],
                "merged_duplicate_sources": q.get("merged_duplicate_sources") or [],
                "crop_path": None,
            })

    questions: list[dict[str, Any]] = []
    crops: list[dict[str, Any]] = []
    for q in sorted(src_questions, key=lambda x: _safe_int(x.get("order"))):
        order = _safe_int(q.get("order"))
        frags = q.get("fragments") or []
        crop_path = q.get("crop_path")
        crop_url = None
        if crop_path:
            crop_url = _media_url(DATA_DIR / str(crop_path))
            if not crop_url and not (DATA_DIR / str(crop_path)).is_file():
                for suffix in (".png", ".jpg", ".jpeg"):
                    cp = run_dir / "crops" / f"q_{order:03d}{suffix}"
                    if cp.is_file():
                        crop_url = _media_url(cp)
                        break
        if crop_url:
            crops.append({"qi": order, "number": q.get("number") or str(order),
                          "url": crop_url, "fragments": frags})
        pages = sorted({_safe_int(f.get("page"), 1) for f in frags}) or [1]
        questions.append({
            "qi": order,
            "number": str(q.get("number") or order),
            "page": pages[0],
            "pages": pages,
            "fragments": frags,
            "fragment_count": len(frags),
            "text": str(q.get("text") or ""),
            "text_preview": _snippet(q.get("text") or "", 90),
            "empty_text": not str(q.get("text") or "").strip(),
            "source": q.get("source") or {},
            "source_label": _source_label(q.get("source")),
            "from_flatten": bool((q.get("source") or {}).get("nested_path")),
            "merged_option_labels": _labels(q.get("merged_option_sources")),
            "merged_duplicate_labels": _labels(q.get("merged_duplicate_sources")),
            "crop_url": crop_url,
        })

    # ---------- normalization summary ----------
    flattens = [t for t in top_items if t.get("mode") == "flatten"]
    nested_merges = [t for t in top_items if t.get("mode") == "nested_merge"]
    duplicate_merges: list[dict[str, Any]] = []
    option_merges: list[dict[str, Any]] = []
    for q in norm_questions:
        order = _safe_int(q.get("order"))
        for s in q.get("merged_duplicate_sources") or []:
            k = _source_key(s)
            if k:
                duplicate_merges.append({"label": f"R{k}", "order": order})
        for s in q.get("merged_option_sources") or []:
            k = _source_key(s)
            if k:
                option_merges.append({"label": f"R{k}", "order": order})

    changes: list[dict[str, Any]] = []
    for t in flattens:
        outs = "、".join(o["label"] for o in t.get("outcomes") or [])
        qs = "、".join(f"Q{o['order']}" for o in t.get("outcomes") or [] if o.get("order"))
        changes.append({
            "type": "flatten",
            "label": t["label"],
            "detail": f"空容器（无直接文本/图示，含 {t.get('nested_count', 0)} 个嵌套 Question.ResultList）展开为 {outs}"
                      + (f" → {qs}" if qs else ""),
        })
    for t in nested_merges:
        qs = "、".join(f"Q{o['order']}" for o in t.get("outcomes") or [] if o.get("order"))
        changes.append({
            "type": "nested_merge",
            "label": t["label"],
            "detail": f"父题合并 {t.get('nested_count', 0)} 个嵌套 Question.ResultList 文本" + (f" → {qs}" if qs else ""),
        })
    for d in duplicate_merges:
        changes.append({
            "type": "duplicate",
            "label": d["label"],
            "detail": f"重叠重复条目 → 并入 Q{d['order']}",
        })
    for o in option_merges:
        changes.append({
            "type": "option",
            "label": o["label"],
            "detail": f"仅选项碎片 → 并入 Q{o['order']}",
        })

    multi_fragment = [
        {"order": q["qi"], "fragments": q["fragment_count"], "pages": q["pages"]}
        for q in questions if q["fragment_count"] > 1
    ]
    empty_text_orders = [q["qi"] for q in questions if q["empty_text"]]
    unmatched_parsed = [p["label"] for p in parsed_items if p.get("status") == "unmatched"]

    normalization = {
        "raw_top_items": len(top_items),
        "parsed_items": len(parsed_items),
        "final_questions": len(questions),
        "fragments": sum(q["fragment_count"] for q in questions),
        "flattened_wrappers": len(flattens),
        "nested_parents_merged": len(nested_merges),
        "duplicate_merges": len(duplicate_merges),
        "option_merges": len(option_merges),
        "multi_fragment_questions": multi_fragment,
        "empty_text_questions": empty_text_orders,
        "unmatched_parsed_items": unmatched_parsed,
        "changes": changes,
        "rule_note": "纯规则后处理：空容器展开 → 嵌套文本合并/左缘对齐/图示重归属 → 重复合并 → 仅选项碎片合并 → 按切题顺序编号 1..N；不扩框、不涂白。",
    }

    # ---------- API summary ----------
    api = {
        "endpoint": tencent_strategy.HOST,
        "submit_action": "SubmitQuestionSplitJob",
        "poll_action": "DescribeQuestionSplitJob",
        "job_id": detail.get("job_id") or meta.get("job_id") or (resp.get("RequestId") if has_raw else None),
        "region": detail.get("region") or meta.get("region"),
        "api_calls": _safe_int(usage_rec.get("calls") or row.get("api_calls")),
        "submit_elapsed_ms": _safe_int(detail.get("submit_elapsed_ms") or meta.get("submit_elapsed_ms")),
        "poll_count": _safe_int(detail.get("poll_count") or meta.get("poll_count") or len(polls)),
        "poll_duration_ms": _safe_int(detail.get("poll_duration_ms")),
        "total_duration_ms": _safe_int(usage_rec.get("duration_ms") or row.get("duration_ms")),
        "pages": _safe_int(meta.get("api_pages") or row.get("total_pages")),
        "cost_cny": round(_safe_float(row.get("cost_cny")), 6) if row.get("cost_cny") is not None
        else round(_safe_float(usage_rec.get("cost_cny")), 6),
        "unit_price_cny": TENCENT_PRICE_PER_PAGE_CNY,
        "polls": polls,
        "free_quota_note": detail.get("free_quota_note"),
        "submit_error": detail.get("error") if isinstance(detail.get("error"), (str, dict)) else None,
        "job_status": str(resp.get("JobStatus") or "") if has_raw else "",
        "request_id": str(resp.get("RequestId") or "") if has_raw else "",
    }

    # ---------- pages + visual state graph ----------
    task_pages = _load_task_pages(row.get("task_id"))
    page_info: dict[int, dict[str, Any]] = {}
    for pr in task_pages:
        pno = _safe_int(pr.get("page_order"), len(page_info) + 1)
        preview_path = str(pr.get("preview_path") or "")
        p = (DATA_DIR / preview_path) if preview_path else None
        url = _media_url(p) if p is not None and p.is_file() else (f"/media/{preview_path}" if preview_path else None)
        page_info[pno] = {
            "page": pno,
            "width": _safe_int(pr.get("width")),
            "height": _safe_int(pr.get("height")),
            "url": url,
        }
    for pi, pm in (analysis["page_meta"] if analysis else {}).items():
        if pi not in page_info:
            page_info[pi] = {"page": pi, "width": _safe_int(pm.get("Width")), "height": _safe_int(pm.get("Height")), "url": None}
        page_info[pi].setdefault("api_width", _safe_int(pm.get("Width")))
        page_info[pi].setdefault("api_height", _safe_int(pm.get("Height")))
    if not page_info and api["pages"]:
        for pi in range(1, api["pages"] + 1):
            page_info[pi] = {"page": pi, "width": 0, "height": 0, "url": None}
    page_numbers = sorted(page_info.keys()) or [1]

    def _item_on_page(t: dict[str, Any], pno: int) -> bool:
        if any(_safe_int(q.get("page"), 1) == pno for q in t.get("quads") or []):
            return True
        if any(_safe_int(q.get("page"), 1) == pno for q in t.get("nested_quads") or []):
            return True
        return False

    state_pages: list[dict[str, Any]] = []
    pages_summary: list[dict[str, Any]] = []
    for pno in page_numbers:
        info = page_info.get(pno) or {"page": pno, "width": 0, "height": 0, "url": None}
        raw_on_page = [t for t in top_items if _item_on_page(t, pno)]
        raw_nested_on_page = sum(1 for t in raw_on_page if t.get("nested_count"))
        parsed_on_page = [
            p for p in parsed_items
            if any(_safe_int(f.get("page"), 1) == pno for f in p.get("fragments") or [])
        ]
        q_on_page = [q for q in questions if pno in (q.get("pages") or [])]
        frag_on_page = sum(
            1 for q in questions for f in q.get("fragments") or [] if _safe_int(f.get("page"), 1) == pno
        )
        merged_on_page = sum(1 for p in parsed_on_page if p.get("status") in ("merged_option", "merged_duplicate"))
        pages_summary.append({
            "page": pno,
            "width": info.get("width"),
            "height": info.get("height"),
            "api_width": info.get("api_width"),
            "api_height": info.get("api_height"),
            "url": info.get("url"),
            "raw_item_count": len(raw_on_page),
            "parsed_item_count": len(parsed_on_page),
            "question_count": len(q_on_page),
            "fragment_count": frag_on_page,
        })
        states = [
            {
                "id": "input",
                "index": 1,
                "label": "输入原页",
                "subtitle": "提交给腾讯云的页面（原图，未标注）",
                "summary": f"{info.get('width') or '?'}×{info.get('height') or '?'} 原图"
                           + (f" · API 页尺寸 {info.get('api_width')}×{info.get('api_height')}" if info.get("api_width") else ""),
                "badge": "原图",
                "tone": "ok",
                "image_url": info.get("url"),
            },
        ]
        if has_qinfo:
            states.extend([
                {
                    "id": "tencent_raw",
                    "index": 2,
                    "label": "腾讯云原始返回",
                    "subtitle": "QuestionInfo[p].ResultList 原始条目框（未做任何后处理）",
                    "summary": f"顶层 ResultList {len(raw_on_page)} 条"
                               + (f"（含嵌套 Question.ResultList {raw_nested_on_page} 条）" if raw_nested_on_page else ""),
                    "badge": f"{len(raw_on_page)} 条",
                    "tone": "ok" if raw_on_page else "warn",
                    "image_url": f"/api/runs/{run_id}/trace/state?page={pno}&stage=tencent_raw",
                },
                {
                    "id": "tencent_parsed",
                    "index": 3,
                    "label": "解析展开 / 合并",
                    "subtitle": "空容器展开 → 嵌套合并 → 重复/选项碎片归并 → 题号 1..N",
                    "summary": f"{len(parsed_on_page)} 条解析条目"
                               + (f"（其中 {merged_on_page} 条被并入宿主题）" if merged_on_page else "")
                               + " → 映射到最终题号",
                    "badge": f"{len(parsed_on_page)} 条 → {len(q_on_page)} 题",
                    "tone": "ok" if parsed_on_page else "warn",
                    "image_url": f"/api/runs/{run_id}/trace/state?page={pno}&stage=tencent_parsed",
                },
            ])
        states.append({
            "id": "tencent_delivery",
            "index": len(states) + 1,
            "label": "最终切题结果",
            "subtitle": "归一化交付片段（1..N 顺序编号，裁图见下方）",
            "summary": f"{len(q_on_page)} 题 · {frag_on_page} 个片段（第 {pno} 页）",
            "badge": f"{frag_on_page} 片段",
            "tone": "ok" if frag_on_page else "warn",
            "image_url": f"/api/runs/{run_id}/trace/state?page={pno}&stage=tencent_delivery",
        })
        state_pages.append({
            "page": pno,
            "width": info.get("width"),
            "height": info.get("height"),
            "states": states,
        })

    state_graph = {
        "stage_ids": ["input", "tencent_raw", "tencent_parsed", "tencent_delivery"],
        "stages": [
            {"id": "input", "label": "输入原页"},
            {"id": "tencent_raw", "label": "腾讯云原始返回"},
            {"id": "tencent_parsed", "label": "解析展开 / 合并"},
            {"id": "tencent_delivery", "label": "最终切题结果"},
        ],
        "pages": state_pages,
        "crops": crops,
    }

    stages = [
        {
            "id": "tencent_raw",
            "label": "1. 腾讯云 API 原始返回（QuestionInfo → ResultList）",
            "status": "ok" if has_qinfo else "warn",
            "summary": (
                f"{len(top_items)} 条顶层 ResultList · {len(norm_questions)} 题归一化输出"
                if has_qinfo else "原始返回不含 QuestionInfo（旧版保存格式），无法回放原始条目"
            ),
            "metrics": {"raw_top_items": len(top_items), "parsed_items": len(parsed_items)},
            "artifacts": [a for a in [raw_artifact, pdf_info.get("artifact")] if a],
        },
        {
            "id": "tencent_delivery",
            "label": "2. 归一化交付（run_questions / crops）",
            "status": "ok" if questions else "warn",
            "summary": f"{len(questions)} 题 · {sum(q['fragment_count'] for q in questions)} 片段",
            "metrics": {"questions": len(questions), "fragments": sum(q["fragment_count"] for q in questions)},
            "artifacts": [a for a in [raw_artifact] if a],
        },
    ]

    # ---------- signals ----------
    signals: list[dict[str, Any]] = []
    row_status = str(row.get("status") or "")
    row_error = str(row.get("error") or "")
    if row_status == "failed":
        signals.append({"level": "error", "message": f"运行失败：{row_error or api.get('submit_error') or '未知原因'}"})
    if detail.get("error"):
        signals.append({"level": "error", "message": f"提交/查询失败：{detail.get('error')}"})
    if has_raw and api["job_status"] and api["job_status"] != "DONE":
        signals.append({"level": "error", "message": f"腾讯云任务状态不是 DONE：{api['job_status']}"})
    if not has_raw:
        signals.append({"level": "warn", "message": "未找到 tencent_raw_response.json（无腾讯云原始返回）"})
    elif not has_qinfo:
        signals.append({
            "level": "warn",
            "message": "tencent_raw_response.json 不含 QuestionInfo（旧版保存格式/仅提交响应），无法回放原始条目与解析中间态，仅展示最终交付",
        })
    if polls and polls[-1]["status"] not in ("DONE",):
        signals.append({"level": "warn", "message": f"最后一次轮询状态：{polls[-1]['status'] or '未知'}"})
    if has_qinfo and db_questions and len(norm_questions) != len(db_questions):
        signals.append({
            "level": "warn",
            "message": f"用当前代码重算归一化得 {len(norm_questions)} 题，与库中交付 {len(db_questions)} 题不一致（可能代码版本变化）",
        })
    if unmatched_parsed:
        signals.append({
            "level": "warn",
            "message": f"{len(unmatched_parsed)} 条解析条目未映射到最终题号：{'、'.join(unmatched_parsed[:8])}",
        })
    if empty_text_orders:
        signals.append({
            "level": "warn",
            "message": f"{len(empty_text_orders)} 题为空文本（API 未返回文字，可能是纯图题）："
                       + "、".join(f"Q{i}" for i in empty_text_orders[:10]),
        })
    if multi_fragment:
        signals.append({
            "level": "warn",
            "message": f"{len(multi_fragment)} 题为多片段（跨栏/跨页/多区域）："
                       + "、".join(f"Q{x['order']}({x['fragments']}片)" for x in multi_fragment[:10]),
        })

    tencent = {
        "job_id": api.get("job_id"),
        "region": api.get("region"),
        "api": api,
        "pdf": pdf_info,
        "raw": {
            "available": has_raw,
            "qinfo_available": has_qinfo,
            "artifact": raw_artifact,
            "job_status": api.get("job_status"),
            "request_id": api.get("request_id"),
        },
        "normalization": normalization,
        "pages": pages_summary,
        "questions": questions,
        "top_items": top_items,
        "parsed_items": [
            {k: v for k, v in p.items() if k in (
                "key", "label", "status", "map_order", "map_role",
                "is_option_only", "nested_path", "text",
            )}
            for p in parsed_items
        ],
        "crops": crops,
    }

    return {
        **base,
        "available": True,
        "signals": signals[:30],
        "state_graph": state_graph,
        "stages": stages,
        "tencent": tencent,
        "run": {
            "id": run_id,
            "task_id": row.get("task_id"),
            "task_name": row.get("task_name"),
            "strategy": str(row.get("strategy") or STRATEGY_ID),
            "strategy_label": "腾讯云异步试卷切题",
            "status": row_status,
            "started_at": row.get("started_at"),
            "finished_at": row.get("finished_at"),
            "duration_ms": row.get("duration_ms"),
            "question_count": row.get("question_count"),
            "total_pages": row.get("total_pages"),
            "error": row_error or None,
        },
        "generated_from": [
            "tencent_raw_response.json",
            "tencent_input.pdf",
            "run_questions",
        ],
    }