"""Render per-page state images for the Tencent Cloud async strategy Trace.

Three read-only states per page, built from the run's own artifacts:

* ``tencent_raw``      — what the API actually returned: every top-level
  ``QuestionInfo[].ResultList`` item's ``Coord`` quad (blue) plus nested
  ``Question[].ResultList`` child quads (orange dashed), nothing processed.
* ``tencent_parsed``   — parsed items after empty-wrapper flattening, nested
  text merging and duplicate / option-shard merge, colored by outcome and
  labeled with the final question number they map to (``R1-3→Q2``).
* ``tencent_delivery`` — final normalized questions 1..N (fragments colored
  per question, ``Q15·1 / Q15·2`` when a question has several fragments).

Nothing is written back to the run directory and no external service is called.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

from .config import DATA_DIR, RUN_DIR
from .db import db, loads
from .tencent_trace import analyze_tencent_raw
from .workflow_trace_states import (
    _BLUE,
    _ORANGE,
    _PURPLE,
    _RED,
    _TEAL,
    _clamp_box,
    _dashed_rect,
    _draw_tag,
    _qi_color,
    _save_png,
)

TENCENT_STATE_IDS = ("tencent_raw", "tencent_parsed", "tencent_delivery")


def _run_pack(run_id: int) -> tuple[int, Path]:
    run_dir = (RUN_DIR / f"run_{int(run_id)}").resolve()
    with db() as conn:
        row = conn.execute("SELECT task_id FROM parsing_runs WHERE id=?", (int(run_id),)).fetchone()
    if not row:
        raise ValueError("运行记录不存在")
    task_id = int(row["task_id"])
    return task_id, run_dir


def _page_preview(task_id: int, page: int) -> Path:
    with db() as conn:
        pg = conn.execute(
            "SELECT preview_path FROM task_pages WHERE task_id=? AND page_order=?",
            (int(task_id), int(page)),
        ).fetchone()
    if not pg or not pg["preview_path"]:
        raise ValueError(f"未找到第 {int(page)} 页原图")
    p = (DATA_DIR / str(pg["preview_path"])).resolve()
    if not p.is_file():
        raise ValueError(f"第 {int(page)} 页原图文件不存在")
    return p


def _load_raw(run_dir: Path) -> dict[str, Any]:
    p = run_dir / "tencent_raw_response.json"
    if not p.is_file():
        raise ValueError("未找到腾讯云原始返回 tencent_raw_response.json")
    try:
        doc = json.loads(p.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ValueError(f"腾讯云原始返回无法解析：{exc}") from exc
    if not isinstance(doc, dict):
        raise ValueError("腾讯云原始返回格式异常")
    return doc


def _load_delivery_questions(run_id: int) -> list[dict[str, Any]]:
    with db() as conn:
        rows = conn.execute(
            "SELECT sort_order, question_no, fragments_json FROM run_questions WHERE run_id=? ORDER BY sort_order, id",
            (int(run_id),),
        ).fetchall()
    out: list[dict[str, Any]] = []
    for idx, r in enumerate(rows, 1):
        frags = loads(r["fragments_json"], []) or []
        out.append({
            "order": int(r["sort_order"] or idx),
            "number": str(r["question_no"] or idx),
            "fragments": [f for f in frags if isinstance(f, dict)],
        })
    return out


def _norm_box(bbox_norm: Any, width: int, height: int) -> tuple[int, int, int, int] | None:
    if not isinstance(bbox_norm, (list, tuple)) or len(bbox_norm) != 4:
        return None
    try:
        x0, y0, x1, y1 = [float(v) for v in bbox_norm]
    except Exception:
        return None
    return _clamp_box([x0 * width, y0 * height, x1 * width, y1 * height], width, height)


def render_tencent_state_image(run_id: int, page: int, stage: str) -> bytes:
    """Render one page state image. Raises ValueError for invalid run/page/stage."""
    if stage not in TENCENT_STATE_IDS:
        raise ValueError(f"不支持的状态图阶段：{stage}")
    page = int(page)
    task_id, run_dir = _run_pack(run_id)
    page_path = _page_preview(task_id, page)
    with Image.open(page_path) as im:
        base = im.convert("RGB")
    width, height = base.size
    overlay = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    od = ImageDraw.Draw(overlay)
    tags: list[tuple[tuple[int, int, int, int], str, tuple[int, int, int], int, str]] = []

    if stage == "tencent_raw":
        analysis = analyze_tencent_raw(_load_raw(run_dir))
        # Nested Question[].ResultList child quads first (dashed orange).
        for t in analysis["top_items"]:
            for nq in t.get("nested_quads") or []:
                if int(nq.get("page") or 1) != page:
                    continue
                box = _norm_box(nq.get("bbox_norm"), width, height)
                if not box:
                    continue
                od.rectangle(box, fill=(*_ORANGE, 12))
                _dashed_rect(od, box, (*_ORANGE, 235), width=2)
                tags.append((box, str(nq.get("label") or ""), _ORANGE, 11, "auto"))
        # Top-level ResultList item quads (solid blue).
        for t in analysis["top_items"]:
            quads = [q for q in t.get("quads") or [] if int(q.get("page") or 1) == page]
            multi = len(quads) > 1 or _safe_gt(t.get("coord_count"), 1)
            for qi, q in enumerate(quads):
                box = _norm_box(q.get("bbox_norm"), width, height)
                if not box:
                    continue
                od.rectangle(box, fill=(*_BLUE, 16), outline=(*_BLUE, 235), width=2)
                label = str(t.get("label") or "")
                if multi:
                    idx = int(q.get("coord_index") if q.get("coord_index") is not None else qi)
                    label = f"{label}·{idx + 1}"
                tags.append((box, label, _BLUE, 12, "inside"))

    elif stage == "tencent_parsed":
        analysis = analyze_tencent_raw(_load_raw(run_dir))
        primaries: list[dict[str, Any]] = []
        merged: list[dict[str, Any]] = []
        for p in analysis["parsed_items"]:
            (merged if p.get("status") in ("merged_option", "merged_duplicate") else primaries).append(p)
        ordered = merged + primaries  # merged drawn first, primary on top
        for p in ordered:
            frags = p.get("fragments") or []
            n_frag = len(frags)
            status = str(p.get("status") or "")
            order = p.get("map_order")
            if status == "kept":
                if p.get("nested_path"):
                    color, label_txt = _TEAL, f"{p['label']}→Q{order}"
                else:
                    color, label_txt = _BLUE, f"{p['label']}→Q{order}"
                dashed = False
            elif status == "merged_option":
                color, label_txt = _PURPLE, f"{p['label']} 选项→Q{order}"
                dashed = True
            elif status == "merged_duplicate":
                color, label_txt = _ORANGE, f"{p['label']} 重复→Q{order}"
                dashed = True
            else:
                color, label_txt = _RED, f"{p['label']} 未归属"
                dashed = True
            for fi, f in enumerate(frags):
                if int(f.get("page") or 1) != page:
                    continue
                box = _norm_box(f.get("bbox_norm"), width, height)
                if not box:
                    continue
                if dashed:
                    od.rectangle(box, fill=(*color, 26))
                    _dashed_rect(od, box, (*color, 245), width=3)
                else:
                    od.rectangle(box, fill=(*color, 18), outline=(*color, 235), width=2)
                label = label_txt + (f"·{fi + 1}" if n_frag > 1 else "")
                tags.append((box, label, color, 11 if dashed else 12, "inside"))

    elif stage == "tencent_delivery":
        questions = _load_delivery_questions(run_id)
        items: list[tuple[int, str, tuple[int, int, int, int]]] = []
        for q in questions:
            order = int(q["order"])
            frags = q.get("fragments") or []
            for fi, f in enumerate(frags):
                if int(f.get("page") or 1) != page:
                    continue
                box = _norm_box(f.get("bbox_norm"), width, height)
                if not box:
                    continue
                label = f"Q{q['number']}"
                if len(frags) > 1:
                    label += f"·{fi + 1}"
                items.append((order, label, box))
        items.sort(key=lambda x: (x[0], x[2][1], x[2][0]))
        for order, label, box in items:
            color = _qi_color(order)
            od.rectangle(box, fill=(*color, 30), outline=(*color, 250), width=4)
            tags.append((box, label, color, 14, "inside"))

    out = Image.alpha_composite(base.convert("RGBA"), overlay).convert("RGB")
    draw = ImageDraw.Draw(out)
    seen: set[tuple[int, int, str]] = set()
    for box, text, color, font_size, placement in tags:
        key = (box[0], box[1], text)
        if key in seen:
            continue
        seen.add(key)
        _draw_tag(draw, box, text, color, font_size=font_size, placement=placement)
    return _save_png(out)


def _safe_gt(value: Any, threshold: int) -> bool:
    try:
        return int(value) > threshold
    except Exception:
        return False