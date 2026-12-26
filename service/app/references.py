"""Per-task standard annotations.

Annotations are stored per task in ``task_annotations`` (task-preview page
coordinates). They are created either by:
- manual box drawing in the annotation editor, or
- importing a per-task annotation JSON file (e.g. ``Task1.json``) whose file
  name matches the task's uploaded PDF file name (``Task1.pdf``).

The legacy aggregate library keyed by PDF SHA-256 is no longer used.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .db import db, dumps, loads, media_url, now_iso

_BATCH_MAX_BYTES = 100 * 1024 * 1024


def _scale_box(box: list[float], sx: float, sy: float, W: int, H: int) -> list[int]:
    x1, y1, x2, y2 = [float(v) for v in box]
    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1
    return [
        max(0, min(W, int(round(x1 * sx)))),
        max(0, min(H, int(round(y1 * sy)))),
        max(0, min(W, int(round(x2 * sx)))),
        max(0, min(H, int(round(y2 * sy)))),
    ]


def _task_pages(task_id: int, conn=None) -> list[dict[str, Any]]:
    if conn is not None:
        rows = conn.execute(
            "SELECT * FROM task_pages WHERE task_id=? ORDER BY page_order, id", (task_id,)
        ).fetchall()
    else:
        with db() as c:
            rows = c.execute(
                "SELECT * FROM task_pages WHERE task_id=? ORDER BY page_order, id", (task_id,)
            ).fetchall()
    return [dict(r) for r in rows]


def _pages_out(pages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for idx, p in enumerate(pages, 1):
        out.append({
            "page": idx,
            "width": int(p.get("width") or 0),
            "height": int(p.get("height") or 0),
            "preview_url": media_url(p.get("preview_path")),
        })
    return out


# ---------------- per-task stored annotations ----------------

def _normalize_questions(questions: Any, pages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Validate boxes and normalize them into task preview-page coordinates."""
    if not isinstance(questions, list):
        raise ValueError("标注数据缺少 questions 列表")
    dims = {i + 1: (int(p.get("width") or 0), int(p.get("height") or 0)) for i, p in enumerate(pages)}
    out: list[dict[str, Any]] = []
    for qi, q in enumerate(questions, 1):
        if not isinstance(q, dict):
            continue
        number = str(q.get("number") if q.get("number") is not None else qi).strip() or str(qi)
        frags_in = q.get("fragments")
        if frags_in is None and q.get("bbox"):
            frags_in = [{"page": q.get("page") or 1, "bbox": q.get("bbox")}]
        frags: list[dict[str, Any]] = []
        for fr in frags_in or []:
            if not isinstance(fr, dict):
                continue
            try:
                page = int(fr.get("page") or 1)
                raw = fr.get("bbox") or fr.get("bbox_px")
                if not raw or len(raw) != 4:
                    continue
                W, H = dims.get(page, (0, 0))
                if not W or not H:
                    continue
                box = _scale_box(raw, 1.0, 1.0, W, H)
                if box[2] - box[0] < 1 or box[3] - box[1] < 1:
                    continue
                frags.append({"page": page, "bbox": box})
            except (TypeError, ValueError):
                continue
        if frags:
            out.append({"id": len(out) + 1, "number": number, "fragments": frags})
    return out


def _build_stored_reference(task_id: int, pages: list[dict[str, Any]], questions: list[dict[str, Any]],
                            source: str, source_name: str, updated_at: str | None) -> dict[str, Any]:
    pages_out = _pages_out(pages)
    qout = []
    for q in questions:
        frags = []
        for fr in q.get("fragments") or []:
            pi = int(fr.get("page") or 0) - 1
            if pi < 0 or pi >= len(pages_out):
                continue
            W = pages_out[pi]["width"]
            H = pages_out[pi]["height"]
            box = _scale_box(fr["bbox"], 1.0, 1.0, W, H)
            if box[2] > box[0] and box[3] > box[1]:
                frags.append({"page": pi + 1, "bbox": box})
        if frags:
            qout.append({"id": len(qout) + 1, "number": str(q.get("number")), "fragments": frags})
    return {
        "available": True,
        "task_id": task_id,
        "raw_task": None,
        "source_id": None,
        "source_set": None,
        "pdf_sha256": None,
        "source": source or "manual",
        "source_name": source_name or ("手动框选" if (source or "manual") == "manual" else "标注文件导入"),
        "updated_at": updated_at,
        "pages": pages_out,
        "questions": qout,
        "question_count": len(qout),
        "fragment_count": sum(len(q["fragments"]) for q in qout),
    }


def get_stored_task_annotation(task_id: int) -> dict[str, Any] | None:
    with db() as conn:
        row = conn.execute("SELECT * FROM task_annotations WHERE task_id=?", (task_id,)).fetchone()
    if not row:
        return None
    questions = loads(row["questions_json"], []) or []
    if not isinstance(questions, list):
        return None
    return {
        "task_id": task_id,
        "questions": questions,
        "source": row["source"] or "manual",
        "source_name": row["source_name"] or "",
        "updated_at": row["updated_at"],
    }


def save_task_annotation(task_id: int, questions: Any, source: str = "manual",
                         source_name: str = "") -> dict[str, Any]:
    pages = _task_pages(task_id)
    if not pages:
        raise ValueError("任务没有可标注的页面")
    normalized = _normalize_questions(questions, pages)
    if not normalized:
        raise ValueError("请至少框选一个有效的题目片段")
    ts = now_iso()
    payload = dumps(normalized)
    with db() as conn:
        exists = conn.execute("SELECT id FROM tasks WHERE id=?", (task_id,)).fetchone()
        if not exists:
            raise ValueError("任务不存在")
        prev = conn.execute("SELECT questions_json FROM task_annotations WHERE task_id=?", (task_id,)).fetchone()
        content_changed = (prev is None) or (prev["questions_json"] != payload)
        conn.execute(
            """INSERT INTO task_annotations (task_id, questions_json, source, source_name, updated_at)
               VALUES (?, ?, ?, ?, ?)
               ON CONFLICT(task_id) DO UPDATE SET
                 questions_json=excluded.questions_json,
                 source=excluded.source,
                 source_name=excluded.source_name,
                 updated_at=excluded.updated_at""",
            (task_id, payload, source or "manual", source_name or "", ts),
        )
    _CACHE.pop(task_id, None)
    if content_changed:
        from .evaluation import invalidate_task_evaluations
        invalidate_task_evaluations(task_id)
    return get_task_reference(task_id) or {}


def delete_task_annotation(task_id: int) -> dict[str, Any]:
    with db() as conn:
        prev = conn.execute("SELECT id FROM task_annotations WHERE task_id=?", (task_id,)).fetchone()
        conn.execute("DELETE FROM task_annotations WHERE task_id=?", (task_id,))
    _CACHE.pop(task_id, None)
    if prev is not None:
        from .evaluation import invalidate_task_evaluations
        invalidate_task_evaluations(task_id)
    return {"available": False, "task_id": task_id, "message": "该任务尚未标注"}


# ---------------- importing per-task annotation JSON ----------------

def _basename(filename: str) -> str:
    return str(filename or "").replace("\\", "/").rsplit("/", 1)[-1]


def _parse_annotation_json(raw: bytes) -> dict[str, Any]:
    if len(raw) == 0:
        raise ValueError("标注文件为空")
    if len(raw) > 50 * 1024 * 1024:
        raise ValueError("标注文件过大（>50MB）")
    try:
        data = json.loads(raw.decode("utf-8-sig"))
    except UnicodeDecodeError:
        raise ValueError("标注文件必须是 UTF-8 编码的 JSON")
    except json.JSONDecodeError as exc:
        raise ValueError(f"标注文件不是合法 JSON: {exc.msg} (第 {exc.lineno} 行)")
    if not isinstance(data, dict):
        raise ValueError("标注文件必须是 JSON 对象")
    if "pdfs" in data or "tasks" in data:
        raise ValueError("旧版汇总标注文件已弃用，请使用每个任务单独的标注 JSON（如 Task1.json）")
    return data


def _questions_from_page_boxes(entry: dict[str, Any]) -> list[dict[str, Any]]:
    pages = entry.get("pages") or []
    questions: list[dict[str, Any]] = []
    by_label: dict[str, list[dict[str, Any]]] = {}
    for pi, page in enumerate(pages, 1):
        if not isinstance(page, dict):
            continue
        bboxes = page.get("bboxes") or []
        qids = page.get("question_ids") or []
        kinds = page.get("kinds") or []
        n = min(len(bboxes), len(qids))
        for i in range(n):
            label = str(qids[i]).strip() or str(len(questions) + 1)
            kind = str(kinds[i]) if i < len(kinds) else "whole"
            box = bboxes[i]
            if not isinstance(box, (list, tuple)) or len(box) != 4:
                continue
            if kind == "whole" or label not in by_label or not by_label[label]:
                q = {"id": len(questions) + 1, "number": label, "fragments": []}
                questions.append(q)
                by_label.setdefault(label, []).append(q)
                q = by_label[label][-1]
            else:
                q = by_label[label][-1]
            q["fragments"].append({"page": pi, "bbox": [float(x) for x in box]})
    return questions


def _entry_questions(entry: dict[str, Any]) -> list[dict[str, Any]]:
    qs = entry.get("questions")
    if isinstance(qs, list) and qs:
        out = []
        for i, q in enumerate(qs, 1):
            if not isinstance(q, dict):
                continue
            frags = q.get("fragments")
            if frags is None and q.get("bbox"):
                frags = [{"page": q.get("page") or 1, "bbox": q.get("bbox")}]
            out.append({
                "id": q.get("id", i),
                "number": str(q.get("number") if q.get("number") is not None else i),
                "fragments": frags or [],
            })
        return out
    return _questions_from_page_boxes(entry)


def _scale_imported_questions(entry: dict[str, Any], questions: list[dict[str, Any]],
                              task_pages: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], str]:
    src_pages = entry.get("pages") if isinstance(entry.get("pages"), list) else []
    notes: list[str] = []
    if src_pages and len(src_pages) != len(task_pages):
        raise ValueError(
            f"标注文件页数（{len(src_pages)}）与当前任务页数（{len(task_pages)}）不一致，已拒绝导入"
        )
    out: list[dict[str, Any]] = []
    used_1to1 = False
    for qi, q in enumerate(questions, 1):
        frags_out: list[dict[str, Any]] = []
        for fr in q.get("fragments") or []:
            if not isinstance(fr, dict):
                continue
            try:
                page = int(fr.get("page") or 1)
            except (TypeError, ValueError):
                continue
            if page < 1 or page > len(task_pages):
                raise ValueError(f"标注片段引用了不存在的第 {page} 页（任务共 {len(task_pages)} 页）")
            box = fr.get("bbox")
            if not isinstance(box, (list, tuple)) or len(box) != 4:
                continue
            tp = task_pages[page - 1]
            W, H = int(tp.get("width") or 0), int(tp.get("height") or 0)
            if not W or not H:
                continue
            sw = sh = None
            if src_pages:
                sp = src_pages[page - 1] if isinstance(src_pages[page - 1], dict) else {}
                sw = float(sp.get("width") or 0) or None
                sh = float(sp.get("height") or 0) or None
            if sw and sh:
                sx, sy = W / sw, H / sh
            else:
                sx = sy = 1.0
                used_1to1 = True
                nums = [float(v) for v in box]
                if nums[2] > W + 8 or nums[3] > H + 8:
                    raise ValueError(
                        f"标注文件缺少页面尺寸，且第 {page} 页坐标超出当前任务页面尺寸（{W}×{H}）；无法安全换算"
                    )
            scaled = _scale_box([float(v) for v in box], sx, sy, W, H)
            if scaled[2] - scaled[0] < 1 or scaled[3] - scaled[1] < 1:
                continue
            frags_out.append({"page": page, "bbox": scaled})
        if frags_out:
            out.append({
                "id": len(out) + 1,
                "number": str(q.get("number") if q.get("number") is not None else qi),
                "fragments": frags_out,
            })
    if used_1to1:
        notes.append("标注文件未提供源页面尺寸，已按当前页面坐标 1:1 导入")
    if not out:
        raise ValueError("标注文件解析后没有任何有效题目片段")
    return out, "；".join(notes)


def import_annotation_data(task_id: int, data: dict[str, Any], filename: str) -> dict[str, Any]:
    task_pages = _task_pages(task_id)
    if not task_pages:
        raise ValueError("任务没有可标注的页面")
    questions = _entry_questions(data)
    scaled, scale_note = _scale_imported_questions(data, questions, task_pages)
    ref = save_task_annotation(task_id, scaled, source="import", source_name=_basename(filename))
    if scale_note:
        ref["import_note"] = scale_note
    return ref


def import_task_annotation(task_id: int, raw: bytes, filename: str = "") -> dict[str, Any]:
    with db() as conn:
        task = conn.execute("SELECT id FROM tasks WHERE id=?", (task_id,)).fetchone()
        if not task:
            raise ValueError("任务不存在")
    data = _parse_annotation_json(raw)
    return import_annotation_data(task_id, data, filename or "annotation.json")


# ---------------- batch annotation import (match by PDF file name) ----------------

def _norm_stem(name: str) -> str:
    return Path(str(name or "").strip()).stem.strip().casefold()


def _collection_task_match_index(collection_id: int) -> tuple[dict[str, list[dict[str, Any]]], int]:
    """Map normalized PDF filename stem -> tasks in the collection."""
    with db() as conn:
        collection = conn.execute("SELECT id FROM task_collections WHERE id=?", (collection_id,)).fetchone()
        if not collection:
            raise ValueError("评测集不存在")
        tasks = [dict(r) for r in conn.execute(
            "SELECT id, name FROM tasks WHERE collection_id=? ORDER BY id", (collection_id,)
        ).fetchall()]
        if not tasks:
            return {}, 0
        rows = conn.execute(
            """SELECT tf.task_id, tf.filename, tf.kind
               FROM task_files tf JOIN tasks t ON t.id=tf.task_id
               WHERE t.collection_id=? ORDER BY tf.task_id, tf.sort_order, tf.id""",
            (collection_id,),
        ).fetchall()
    by_task: dict[int, list[dict[str, Any]]] = {}
    for r in rows:
        by_task.setdefault(int(r["task_id"]), []).append({"filename": r["filename"], "kind": r["kind"]})
    index: dict[str, list[dict[str, Any]]] = {}
    for t in tasks:
        stems: set[str] = set()
        for f in by_task.get(int(t["id"]), []):
            fn = str(f.get("filename") or "")
            if fn.lower().endswith(".pdf"):
                stems.add(_norm_stem(fn))
        if not stems:
            stems.add(_norm_stem(t["name"]))
        else:
            # Allow task name matching as fallback too.
            stems.add(_norm_stem(t["name"]))
        for stem in stems:
            if stem:
                index.setdefault(stem, []).append(t)
    return index, len(tasks)


def batch_import_annotations(collection_id: int, files: list[tuple[str, bytes]]) -> dict[str, Any]:
    """Import per-task annotation JSON files into a collection.

    Matching rule: annotation file stem == uploaded PDF file stem (case-insensitive).
    A folder selection is handled on the frontend by sending all JSON files inside it.
    """
    if not files:
        raise ValueError("请选择标注文件夹或标注 JSON 文件")
    total_bytes = sum(len(b) for _, b in files)
    if total_bytes > _BATCH_MAX_BYTES:
        raise ValueError("所选标注文件总大小过大（>100MB）")

    index, total_tasks = _collection_task_match_index(collection_id)
    imported: list[dict[str, Any]] = []
    unmatched: list[str] = []
    errors: list[dict[str, str]] = []
    seen_names: set[str] = set()
    for raw_name, raw in files:
        filename = _basename(raw_name)
        if not filename.lower().endswith(".json"):
            continue
        if filename in seen_names:
            continue
        seen_names.add(filename)
        stem = _norm_stem(filename)
        candidates = index.get(stem) or []
        if not candidates:
            unmatched.append(filename)
            continue
        try:
            data = _parse_annotation_json(raw)
        except ValueError as exc:
            errors.append({"file": filename, "error": str(exc)})
            continue
        for task in candidates:
            tid = int(task["id"])
            try:
                ref = import_annotation_data(tid, data, filename)
                imported.append({
                    "file": filename,
                    "task_id": tid,
                    "task_name": task["name"],
                    "question_count": int(ref.get("question_count") or 0),
                    "fragment_count": int(ref.get("fragment_count") or 0),
                    "note": ref.get("import_note") or "",
                })
            except ValueError as exc:
                errors.append({"file": filename, "task": str(task["name"]), "error": str(exc)})
    _CACHE.clear()
    with db() as conn:
        annotated_count = conn.execute(
            """SELECT COUNT(*) AS n FROM task_annotations a
               JOIN tasks t ON t.id=a.task_id WHERE t.collection_id=?""",
            (collection_id,),
        ).fetchone()["n"]
    return {
        "collection_id": collection_id,
        "selected_files": len(seen_names),
        "total_tasks": total_tasks,
        "annotated_tasks": int(annotated_count),
        "imported_tasks": len(imported),
        "matched_files": len({x["file"] for x in imported}),
        "unmatched_files": unmatched,
        "errors": errors,
        "details": imported,
    }


# ---------------- public lookup ----------------

def _reference_for_task_id(task_id: int) -> dict[str, Any] | None:
    pages = _task_pages(task_id)
    if not pages:
        return None
    stored = get_stored_task_annotation(task_id)
    if stored:
        ref = _build_stored_reference(
            task_id, pages, stored["questions"], stored["source"], stored["source_name"], stored["updated_at"]
        )
        if ref.get("questions"):
            return ref
    return None


_CACHE: dict[int, dict[str, Any] | None] = {}


def get_task_reference(task_id: int) -> dict[str, Any] | None:
    if task_id not in _CACHE:
        _CACHE[task_id] = _reference_for_task_id(task_id)
    return _CACHE[task_id]


def get_task_annotation_status(task_id: int) -> dict[str, Any]:
    try:
        ref = get_task_reference(task_id)
    except Exception:
        ref = None
    if ref and ref.get("available") and ref.get("questions"):
        return {
            "annotated": True,
            "annotation_source": ref.get("source"),
            "annotation_source_name": ref.get("source_name"),
            "annotation_question_count": int(ref.get("question_count") or 0),
            "annotation_fragment_count": int(ref.get("fragment_count") or 0),
            "annotation_updated_at": ref.get("updated_at"),
        }
    return {
        "annotated": False,
        "annotation_source": None,
        "annotation_source_name": None,
        "annotation_question_count": 0,
        "annotation_fragment_count": 0,
        "annotation_updated_at": None,
    }


def clear_reference_cache() -> None:
    _CACHE.clear()