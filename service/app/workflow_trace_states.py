"""Render per-stage page state images for the workflow Trace state graph.

Each state image is a read-only visualization built from the run's existing
workflow artifacts (original page, raw OCR lines, candidate blocks, grouping
result, ownership ledger and final delivered fragments).  Nothing is written
back to the run directory and no external service is called.
"""
from __future__ import annotations

import io
import json
import os
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

from .config import RUN_DIR

STATE_IDS = ("ocr", "candidates", "grouping", "ownership", "delivery")

# A palette that avoids pure red (reserved for ignored / unassigned warnings).
_PALETTE = [
    "#2563eb", "#0d9488", "#16a34a", "#65a30d", "#ca8a04", "#d97706",
    "#ea580c", "#c026d3", "#9333ea", "#4f46e5", "#0284c7", "#0f766e",
    "#15803d", "#4d7c0f", "#a16207", "#b45309", "#be185d", "#7e22ce",
    "#3730a3", "#0369a1", "#047857", "#3f6212", "#a21caf", "#1e40af",
]
_RED = (220, 38, 38)
_ORANGE = (217, 119, 6)
_GRAY = (100, 116, 139)
_TEAL = (13, 148, 136)
_BLUE = (37, 99, 235)
_PURPLE = (124, 58, 237)
_WHITE = (255, 255, 255)
_BLACK = (15, 23, 42)

_FONT_CANDIDATES = [
    r"C:\Windows\Fonts\msyhbd.ttc",
    r"C:\Windows\Fonts\msyh.ttc",
    r"C:\Windows\Fonts\simhei.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
]


def _hex_rgb(value: str) -> tuple[int, int, int]:
    value = value.lstrip("#")
    return tuple(int(value[i:i + 2], 16) for i in (0, 2, 4))  # type: ignore[return-value]


def _qi_color(qi: Any) -> tuple[int, int, int]:
    try:
        idx = max(0, int(qi) - 1)
    except Exception:
        idx = 0
    return _hex_rgb(_PALETTE[idx % len(_PALETTE)])


@lru_cache(maxsize=32)
def _font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in _FONT_CANDIDATES:
        if os.path.isfile(path):
            try:
                return ImageFont.truetype(path, size)
            except Exception:
                continue
    return ImageFont.load_default()


def _load_json(path: Path, default: Any = None) -> Any:
    try:
        if path.is_file():
            return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        pass
    return default


def _bid_key(bid: str) -> int:
    m = re.match(r"^[A-Za-z]+(\d+)$", str(bid))
    return int(m.group(1)) if m else 10**9


def _workflow_dir(run_id: int) -> Path:
    work = (RUN_DIR / f"run_{int(run_id)}" / "workflow").resolve()
    if not work.is_dir():
        raise ValueError("未找到 workflow 产物目录")
    return work


def candidate_input_image(run_id: int, page: int) -> Path | None:
    """Return the exact annotated page image sent to the grouping VLM, if present."""
    work = _workflow_dir(run_id)
    path = work / "candidates" / "t1" / f"page{int(page)}_annot.jpg"
    return path if path.is_file() else None


def _find_page_file(work: Path, page: int) -> Path:
    input_dir = work / "input"
    candidates: list[tuple[int, Path]] = []
    if input_dir.is_dir():
        for p in sorted(input_dir.glob("page*.*")):
            m = re.search(r"(\d+)", p.stem)
            if m:
                candidates.append((int(m.group(1)), p))
    for no, p in candidates:
        if no == int(page):
            return p
    raise ValueError(f"未找到第 {page} 页原图")


def _clamp_box(bbox: Any, width: int, height: int) -> tuple[int, int, int, int] | None:
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        return None
    try:
        x0, y0, x1, y1 = [float(v) for v in bbox]
    except Exception:
        return None
    x0 = max(0.0, min(float(width - 1), x0))
    y0 = max(0.0, min(float(height - 1), y0))
    x1 = max(0.0, min(float(width), x1))
    y1 = max(0.0, min(float(height), y1))
    if x1 - x0 < 1 or y1 - y0 < 1:
        return None
    return int(round(x0)), int(round(y0)), int(round(x1)), int(round(y1))


def _dashed_rect(draw: ImageDraw.ImageDraw, box: tuple[int, int, int, int], color: tuple[int, int, int, int],
                 width: int = 4, dash: int = 10, gap: int = 6) -> None:
    x0, y0, x1, y1 = box
    step = dash + gap
    x = x0
    while x < x1:
        draw.line([(x, y0), (min(x + dash, x1), y0)], fill=color, width=width)
        draw.line([(x, y1), (min(x + dash, x1), y1)], fill=color, width=width)
        x += step
    y = y0
    while y < y1:
        draw.line([(x0, y), (x0, min(y + dash, y1))], fill=color, width=width)
        draw.line([(x1, y), (x1, min(y + dash, y1))], fill=color, width=width)
        y += step


def _draw_tag(draw: ImageDraw.ImageDraw, box: tuple[int, int, int, int], text: str,
              bg: tuple[int, int, int], font_size: int = 13, placement: str = "inside",
              fg: tuple[int, int, int] = _WHITE) -> None:
    if not text:
        return
    width, height = draw.im.size
    font = _font(font_size)
    try:
        tb = draw.textbbox((0, 0), text, font=font)
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
    except Exception:
        tw, th = len(text) * font_size * 0.6, font_size
    tw = int(tw) + 7
    th = int(th) + 4
    x0, y0, x1, y1 = box
    if placement == "left" and x0 >= tw + 2:
        x, y = x0 - tw - 2, y0
    elif placement == "auto":
        candidates: list[tuple[int, int]] = []
        if x1 + 2 + tw <= width:
            candidates.append((x1 + 2, y0))
        if y0 - th - 1 >= 0:
            candidates.append((x0, y0 - th - 1))
        if x0 - tw - 2 >= 0:
            candidates.append((x0 - tw - 2, y0))
        if y1 + 1 + th <= height:
            candidates.append((x0, y1 + 1))
        if candidates:
            x, y = candidates[0]
        else:
            x, y = x0, y0
    else:
        x, y = x0, y0
    x = max(0, min(width - tw, x))
    y = max(0, min(height - th, y))
    draw.rectangle([x, y, x + tw, y + th], fill=bg)
    draw.text((x + 3, y + 1), text, font=font, fill=fg)


def _base_image(page_path: Path) -> Image.Image:
    with Image.open(page_path) as im:
        return im.convert("RGB")


def _save_png(image: Image.Image) -> bytes:
    buf = io.BytesIO()
    image.save(buf, format="PNG", compress_level=6)
    return buf.getvalue()


def _load_blocks(work: Path) -> list[dict[str, Any]]:
    doc = _load_json(work / "candidates/t1/blocks.json", {}) or {}
    return [b for b in (doc.get("blocks") or []) if isinstance(b, dict)]


def _load_ocr_lines(work: Path, page: int) -> list[dict[str, Any]]:
    doc = _load_json(work / f"ocr_qwen35/t1_p{int(page)}_loc.json", {}) or {}
    return [ln for ln in (doc.get("lines") or []) if isinstance(ln, dict)]


def _load_grouping(work: Path) -> tuple[list[dict[str, Any]], list[str], list[str]]:
    doc = _load_json(work / "group_think/predictions.json", {}) or {}
    task = (doc.get("tasks") or [{}])[0] or {}
    grouping = task.get("grouping") or {}
    questions = [q for q in (grouping.get("questions") or []) if isinstance(q, dict)]
    ignored = [str(x) for x in (grouping.get("ignored_blocks") or [])]
    missing = [str(x) for x in (grouping.get("missing_blocks") or [])]
    return questions, ignored, missing


def _load_ownership(work: Path) -> dict[str, Any]:
    doc = _load_json(work / "clean/ownership_trace.json", {}) or {}
    blocks = doc.get("blocks") or {}
    return blocks if isinstance(blocks, dict) else {}


def _load_clean_questions(work: Path) -> list[dict[str, Any]]:
    doc = _load_json(work / "clean/predictions.json", {}) or {}
    task = (doc.get("tasks") or [{}])[0] or {}
    return [q for q in (task.get("questions") or []) if isinstance(q, dict)]


def render_state_image(run_id: int, page: int, stage: str) -> bytes:
    """Render one page state image. Raises ValueError for invalid run/page/stage."""
    if stage not in STATE_IDS:
        raise ValueError(f"不支持的状态图阶段：{stage}")
    page = int(page)
    work = _workflow_dir(run_id)
    page_path = _find_page_file(work, page)
    base = _base_image(page_path)
    width, height = base.size
    overlay = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    od = ImageDraw.Draw(overlay)
    tags: list[tuple[tuple[int, int, int, int], str, tuple[int, int, int], int, str]] = []

    if stage == "ocr":
        lines = _load_ocr_lines(work, page)
        for idx, line in enumerate(lines, 1):
            box = _clamp_box(line.get("bbox_px"), width, height)
            if not box:
                continue
            od.rectangle(box, fill=(*_TEAL, 16), outline=(*_TEAL, 235), width=2)
            tags.append((box, f"L{idx}", _TEAL, 11, "left"))

    elif stage == "candidates":
        blocks = [b for b in _load_blocks(work) if int(b.get("page") or 1) == page]
        # Draw text blocks first, figure blocks on top.
        for b in sorted(blocks, key=lambda x: (0 if str(x.get("kind")) == "text" else 1, _bid_key(str(x.get("id"))))):
            box = _clamp_box([b.get("x0"), b.get("y0"), b.get("x1"), b.get("y1")], width, height)
            if not box:
                continue
            kind = str(b.get("kind") or "")
            color = _PURPLE if kind == "figure" else _BLUE
            fill_alpha = 32 if kind == "figure" else 18
            line_w = 3 if kind == "figure" else 2
            od.rectangle(box, fill=(*color, fill_alpha), outline=(*color, 245), width=line_w)
            tags.append((box, str(b.get("id") or ""), color, 12, "inside"))

    elif stage == "grouping":
        blocks = [b for b in _load_blocks(work) if int(b.get("page") or 1) == page]
        g_questions, ignored, missing = _load_grouping(work)
        owner: dict[str, dict[str, Any]] = {}
        for idx, gq in enumerate(g_questions, 1):
            qi = gq.get("idx") or idx
            for bid in gq.get("block_ids") or []:
                owner.setdefault(str(bid), {"qi": qi, "number": str(gq.get("number") or qi)})
        ignored_set, missing_set = set(ignored), set(missing)
        assigned = [b for b in blocks if str(b.get("id")) in owner and not ({str(b.get("id"))} & ignored_set)]
        special = [b for b in blocks if str(b.get("id")) not in owner]
        assigned.sort(key=lambda b: _bid_key(str(b.get("id"))))
        special.sort(key=lambda b: _bid_key(str(b.get("id"))))
        for b in assigned:
            bid = str(b.get("id"))
            box = _clamp_box([b.get("x0"), b.get("y0"), b.get("x1"), b.get("y1")], width, height)
            if not box:
                continue
            info = owner[bid]
            color = _qi_color(info["qi"])
            od.rectangle(box, fill=(*color, 24), outline=(*color, 210), width=2)
            tags.append((box, f"Q{info['number']}", color, 12, "inside"))
        for b in special:
            bid = str(b.get("id"))
            box = _clamp_box([b.get("x0"), b.get("y0"), b.get("x1"), b.get("y1")], width, height)
            if not box:
                continue
            if bid in ignored_set:
                od.rectangle(box, fill=(*_RED, 40))
                _dashed_rect(od, box, (*_RED, 255), width=4)
                tags.append((box, f"IGN {bid}", _RED, 13, "auto"))
            elif bid in missing_set:
                od.rectangle(box, fill=(*_ORANGE, 36))
                _dashed_rect(od, box, (*_ORANGE, 255), width=3)
                tags.append((box, f"MISS {bid}", _ORANGE, 13, "auto"))
            else:
                od.rectangle(box, fill=(*_GRAY, 20))
                _dashed_rect(od, box, (*_GRAY, 210), width=2)
                tags.append((box, f"? {bid}", _GRAY, 11, "auto"))

    elif stage == "ownership":
        blocks = [b for b in _load_blocks(work) if int(b.get("page") or 1) == page]
        own_blocks = _load_ownership(work)
        clean_qs = _load_clean_questions(work)
        final_owner: dict[str, str] = {}
        for q in clean_qs:
            number = str(q.get("number") or q.get("id"))
            for bid in q.get("final_block_ids") or []:
                final_owner[str(bid)] = number
        assigned: list[tuple[dict[str, Any], str]] = []
        unassigned: list[dict[str, Any]] = []
        for b in blocks:
            bid = str(b.get("id"))
            ob = own_blocks.get(bid) or {}
            number = ob.get("final_owner_number")
            if number is None:
                number = final_owner.get(bid)
            if number is not None and str(number) != "":
                assigned.append((b, str(number)))
            else:
                unassigned.append(b)
        assigned.sort(key=lambda x: _bid_key(str(x[0].get("id"))))
        unassigned.sort(key=lambda b: _bid_key(str(b.get("id"))))
        for b, number in assigned:
            box = _clamp_box([b.get("x0"), b.get("y0"), b.get("x1"), b.get("y1")], width, height)
            if not box:
                continue
            try:
                color = _qi_color(int(re.sub(r"\D", "", str(number)) or 0))
            except Exception:
                color = _BLUE
            od.rectangle(box, fill=(*color, 24), outline=(*color, 210), width=2)
            tags.append((box, f"Q{number}", color, 12, "inside"))
        for b in unassigned:
            bid = str(b.get("id"))
            box = _clamp_box([b.get("x0"), b.get("y0"), b.get("x1"), b.get("y1")], width, height)
            if not box:
                continue
            od.rectangle(box, fill=(*_RED, 42))
            _dashed_rect(od, box, (*_RED, 255), width=4)
            tags.append((box, f"UNASSIGNED {bid}", _RED, 13, "auto"))

    elif stage == "delivery":
        clean_qs = _load_clean_questions(work)
        items: list[tuple[int, str, tuple[int, int, int, int]]] = []
        for q in clean_qs:
            try:
                qi = int(q.get("id"))
            except Exception:
                qi = 0
            number = str(q.get("number") or qi)
            for frag in q.get("fragments") or []:
                if not isinstance(frag, dict) or int(frag.get("page") or 1) != page:
                    continue
                box = _clamp_box(frag.get("bbox"), width, height)
                if box:
                    items.append((qi, number, box))
        items.sort(key=lambda x: (x[0], x[2][1], x[2][0]))
        for qi, number, box in items:
            color = _qi_color(qi)
            od.rectangle(box, fill=(*color, 30), outline=(*color, 250), width=4)
            tags.append((box, f"Q{number}", color, 14, "inside"))

    out = Image.alpha_composite(base.convert("RGBA"), overlay).convert("RGB")
    draw = ImageDraw.Draw(out)
    # Draw tags after compositing so text is crisp; skip duplicate exact tags.
    seen: set[tuple[int, int, str]] = set()
    for box, text, color, font_size, placement in tags:
        key = (box[0], box[1], text)
        if key in seen:
            continue
        seen.add(key)
        _draw_tag(draw, box, text, color, font_size=font_size, placement=placement)
    return _save_png(out)