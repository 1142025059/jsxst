"""Strict evaluation (+ optional deepseek-flash judge) for service parsing runs."""
from __future__ import annotations

import base64
import hashlib
import http.client
import io
import json
import re
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from .config import DATA_DIR, SERVICE_DIR, get_env
from .db import dumps, loads, now_iso
from .references import get_task_reference

INK = 170
JUDGE_HOST = "api.deepseek.com"
JUDGE_PATH = "/chat/completions"
JUDGE_MODEL = "deepseek-flash"
JUDGE_PROMPT = SERVICE_DIR.parent / "scripts" / "A1-64" / "prompt_judge_v2.txt"
JUDGE_VERSION = 5  # 5: 复核只发送1_ref/2_pred两张与人完全一致的裁图；图2边缘不可辨认笔画碎片按噪点 pass，禁止猜成邻题题号
STRICT_ENGINE_VERSION = 2  # 2: _a64_placements 精确镜像 compose_fragments（修复多 panel 映射错位）
_STRICT_REFRESH_LOCK = threading.Lock()
EVAL_DIR = DATA_DIR / "evaluations"
_RUNNING_LOCK = threading.Lock()
_RUNNING_IDS: set[int] = set()


def _norm_no(v: Any) -> str:
    return str(v if v is not None else "").strip().rstrip(".．")


def _group(qs: list[dict[str, Any]], number_key: str = "number") -> dict[tuple[str, int], dict[str, Any]]:
    out: dict[tuple[str, int], dict[str, Any]] = {}
    cnt: dict[str, int] = {}
    for q in qs:
        n = _norm_no(q.get(number_key))
        c = cnt.get(n, 0)
        cnt[n] = c + 1
        out[(n, c)] = q
    return out


def _ordered_items(qs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Normalize question order and keep per-number occurrence for display keys."""
    out: list[dict[str, Any]] = []
    cnt: dict[str, int] = {}
    for idx, q in enumerate(qs):
        n = _norm_no(q.get("number"))
        c = cnt.get(n, 0)
        cnt[n] = c + 1
        out.append({"index": idx, "number": n, "occurrence": c, "question": q})
    return out


def _find_order_index(qs: list[dict[str, Any]], key: tuple[str, int]) -> int | None:
    for item in _ordered_items(qs):
        if (item["number"], item["occurrence"]) == key:
            return int(item["index"])
    return None


def _clip_box(b: list[float], W: int, H: int) -> list[int]:
    x1, y1, x2, y2 = [int(round(float(v))) for v in b]
    return [max(0, min(W, x1)), max(0, min(H, y1)), max(0, min(W, x2)), max(0, min(H, y2))]


EVAL_VERSION = 3


def _pred_questions(run_id: int, page_sizes: dict[int, tuple[int, int]] | None = None) -> list[dict[str, Any]]:
    from .db import db
    with db() as conn:
        run = conn.execute("SELECT task_id FROM parsing_runs WHERE id=?", (run_id,)).fetchone()
        rows = conn.execute(
            "SELECT * FROM run_questions WHERE run_id=? ORDER BY sort_order, id", (run_id,)
        ).fetchall()
        if page_sizes is None:
            page_sizes = {}
            if run:
                for pr in conn.execute("SELECT page_order, width, height FROM task_pages WHERE task_id=?",
                                       (int(run["task_id"]),)).fetchall():
                    page_sizes[int(pr["page_order"])] = (int(pr["width"]), int(pr["height"]))
    out = []
    for r in rows:
        d = dict(r)
        frags = loads(d.get("fragments_json"), []) or []
        norm = []
        for f in frags:
            if not isinstance(f, dict):
                continue
            pg = int(f.get("page") or d.get("page") or 1)
            W, H = page_sizes.get(pg, (0, 0))
            b = f.get("bbox_px")
            if (not b or len(b) != 4) and f.get("bbox_norm") and W and H:
                nb = [float(x) for x in f["bbox_norm"]]
                b = [nb[0] * W, nb[1] * H, nb[2] * W, nb[3] * H]
            if not b or len(b) != 4:
                b = f.get("bbox")
            if not b or len(b) != 4:
                continue
            norm.append({
                "page": pg,
                "bbox": [float(x) for x in b],
                "bbox_norm": f.get("bbox_norm"),
                "raw": f,
            })
        out.append({
            "number": d.get("question_no"),
            "page": d.get("page"),
            "fragments": norm,
            "crop_path": d.get("crop_path"),
            "sort_order": d.get("sort_order"),
        })
    return out


def _bbox_union(boxes: list[list[float]]) -> list[int] | None:
    if not boxes:
        return None
    return [int(round(min(b[0] for b in boxes))), int(round(min(b[1] for b in boxes))),
            int(round(max(b[2] for b in boxes))), int(round(max(b[3] for b in boxes)))]


def _boxes_mask(frags: list[dict[str, Any]], H: int, W: int) -> np.ndarray:
    mask = np.zeros((H, W), dtype=bool)
    for f in frags:
        b = _clip_box(f["bbox"], W, H)
        mask[b[1]:b[3], b[0]:b[2]] = True
    return mask


def _overlap(a: list[int], b: list[int]) -> bool:
    return not (a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1])


def _a64_placements(frags: list[dict[str, Any]], pad: int = 12, gap: int = 12):
    """Mirror scripts/A1-64/crop_compose.py::compose_fragments layout EXACTLY.

    Returns tuples (page, x0, y0, x1, y1, px, py) where (px, py) is the fragment's
    paste position inside the canvas EXCLUDING the outer `pad` margin (callers add pad).
    Must match compose_fragments on: (1) 1D-projection overlap union-find grouping,
    (2) panel sort by (page, x0, y0), (3) cursor_y accumulation including `gap` between panels.
    """
    fr_items = [{"page": int(f["page"]), "bbox": [int(round(float(v))) for v in f["bbox"]]} for f in frags]
    by_page: dict[int, list[dict[str, Any]]] = {}
    for f in fr_items:
        by_page.setdefault(f["page"], []).append(f)

    def _ov1(a0: float, a1: float, b0: float, b1: float) -> bool:
        return min(a1, b1) - max(a0, b0) > 0

    panels: list[dict[str, Any]] = []
    for page in sorted(by_page):
        group_frags = by_page[page]
        n = len(group_frags)
        parent = list(range(n))

        def _find(i: int) -> int:
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        for i in range(n):
            xi0, yi0, xi1, yi1 = group_frags[i]["bbox"]
            for j in range(i + 1, n):
                xj0, yj0, xj1, yj1 = group_frags[j]["bbox"]
                if _ov1(xi0, xi1, xj0, xj1) or _ov1(yi0, yi1, yj0, yj1):
                    ri, rj = _find(i), _find(j)
                    if ri != rj:
                        parent[rj] = ri
        groups: dict[int, list[dict[str, Any]]] = {}
        for i in range(n):
            groups.setdefault(_find(i), []).append(group_frags[i])
        for grp in groups.values():
            panels.append({
                "page": page,
                "frags": grp,
                "x0": min(f["bbox"][0] for f in grp),
                "y0": min(f["bbox"][1] for f in grp),
                "x1": max(f["bbox"][2] for f in grp),
                "y1": max(f["bbox"][3] for f in grp),
            })
    panels.sort(key=lambda p: (p["page"], p["x0"], p["y0"]))

    placements = []
    cursor_y = 0
    for i, p in enumerate(panels):
        if i > 0:
            cursor_y += gap
        h = p["y1"] - p["y0"]
        for f in p["frags"]:
            x0, y0, x1, y1 = f["bbox"]
            placements.append((p["page"], x0, y0, x1, y1,
                               x0 - p["x0"], cursor_y + (y0 - p["y0"])))
        cursor_y += h
    return placements


def _delivered_ink_masks(run_row: dict[str, Any], q_pred: dict[str, Any],
                         page_sizes: dict[int, tuple[int, int]]) -> dict[int, np.ndarray] | None:
    """Map the pixels of the final delivered crop back to preview-page coordinates.

    The final crop is the source of truth (VLM white-out + duplicate cleanup applied);
    we only read its pixels and reconstruct where they live on each page.
    """
    crop_rel = q_pred.get("crop_path")
    if not crop_rel:
        return None
    fp = DATA_DIR / str(crop_rel)
    if not fp.is_file():
        return None
    strategy = str(run_row.get("strategy") or "")
    # Non-workflow crops are JPEG re-encodes of a plain preview-page rectangle; thresholding
    # them directly adds compression noise around anti-aliased pixels. Evaluate the lossless
    # preview-page equivalent instead (same geometry, same ink).
    if not strategy.startswith("workflow") and fp.suffix.lower() in (".jpg", ".jpeg"):
        return None
    try:
        arr = np.array(Image.open(fp).convert("L")) < INK
    except Exception:
        return None
    h, w = arr.shape
    masks: dict[int, np.ndarray] = {}
    frags = q_pred.get("fragments") or []
    if not frags:
        return {}

    def page_mask(page: int) -> np.ndarray | None:
        W, H = page_sizes.get(page, (0, 0))
        if not W or not H:
            return None
        if page not in masks:
            masks[page] = np.zeros((H, W), dtype=bool)
        return masks[page]

    strategy = str(run_row.get("strategy") or "")
    # workflow_7bad copies A1-64 composed crops (pad=12, gap=12, sorted panels);
    # other strategies (workflow2 / tencent_async) use runner.crop_image_from_pages
    # layout (pad=6, stacked at x=10, gap=12).
    if strategy == "workflow_7bad":
        placements = _a64_placements(frags, pad=12, gap=12)
        for page, x0, y0, x1, y1, px, py in placements:
            m = page_mask(page)
            if m is None:
                continue
            W, H = page_sizes[page]
            rx0, ry0 = 12 + px, 12 + py
            rw, rh = x1 - x0, y1 - y0
            cx0, cy0 = max(0, rx0), max(0, ry0)
            cx1, cy1 = min(w, rx0 + rw), min(h, ry0 + rh)
            if cx1 <= cx0 or cy1 <= cy0:
                continue
            gx0, gy0 = x0 + (cx0 - rx0), y0 + (cy0 - ry0)
            gx1, gy1 = gx0 + (cx1 - cx0), gy0 + (cy1 - cy0)
            sx0, sy0 = max(0, gx0), max(0, gy0)
            sx1, sy1 = min(W, gx1), min(H, gy1)
            if sx1 <= sx0 or sy1 <= sy0:
                continue
            sub = arr[cy0:cy1, cx0:cx1]
            sub = sub[sy0 - gy0:sy1 - gy0, sx0 - gx0:sx1 - gx0]
            m[sy0:sy1, sx0:sx1] |= sub
    else:
        # runner.py / files.crop_image_from_pages layout: pad=6, stacked top-down at x=10, gap=12
        y = 10
        for frag in frags:
            page = int(frag["page"])
            W, H = page_sizes.get(page, (0, 0))
            if not W or not H or y >= h:
                continue
            nb = frag.get("bbox_norm")
            if nb and len(nb) == 4:
                x0n, y0n, x1n, y1n = [float(v) for v in nb]
                px0 = max(0, int(round(x0n * W)) - 6)
                py0 = max(0, int(round(y0n * H)) - 6)
                px1 = min(W, int(round(x1n * W)) + 6)
                py1 = min(H, int(round(y1n * H)) + 6)
            else:
                b = frag["bbox"]
                px0 = max(0, int(round(b[0])) - 6)
                py0 = max(0, int(round(b[1])) - 6)
                px1 = min(W, int(round(b[2])) + 6)
                py1 = min(H, int(round(b[3])) + 6)
            pw, ph = px1 - px0, py1 - py0
            if pw <= 0 or ph <= 0:
                continue
            sub = arr[y:min(h, y + ph), 10:min(w, 10 + pw)]
            m = page_mask(page)
            if m is not None and sub.size:
                m[py0:py0 + sub.shape[0], px0:px0 + sub.shape[1]] |= sub
            y += ph + 12
    return masks


def evaluate_run_strict(run_id: int) -> dict[str, Any]:
    """Strict0 evaluation over the final delivered crops (preview-page coordinates).

    Delivered pixels are mapped back from run_questions.crop_path (after VLM white-out /
    duplicate cleanup), so raw un-cleaned bbox intermediates are never evaluated.
    """
    from .db import db
    with db() as conn:
        run = conn.execute("SELECT * FROM parsing_runs WHERE id=?", (run_id,)).fetchone()
        if not run:
            raise ValueError("run 不存在")
        run = dict(run)
        task_id = int(run["task_id"])
    ref_hash = current_reference_hash(task_id)
    ref = get_task_reference(task_id)
    if not ref or not ref.get("questions"):
        return {
            "available": False,
            "eval_version": EVAL_VERSION,
            "strict_engine_version": STRICT_ENGINE_VERSION,
            "reference_hash": ref_hash,
            "message": "该任务没有匹配的标准标注（仅 Task1–Task99 已录入）",
            "run_id": run_id,
            "task_id": task_id,
            "strategy": run.get("strategy"),
            "summary": {},
            "flags": [],
            "question_results": [],
        }
    pages = ref.get("pages") or []
    page_sizes: dict[int, tuple[int, int]] = {}
    page_paths: dict[int, Path] = {}
    for idx, p in enumerate(pages):
        pg = int(p.get("page") or idx + 1)
        page_sizes[pg] = (int(p.get("width") or 0), int(p.get("height") or 0))
        page_paths[pg] = DATA_DIR / str(p.get("preview_url") or "").replace("/media/", "", 1)

    ink_cache: dict[int, np.ndarray] = {}

    def ink_page(page: int) -> np.ndarray:
        if page not in ink_cache:
            fp = page_paths.get(page)
            if not fp or not fp.is_file():
                raise ValueError(f"预览页图不存在: {fp}")
            ink_cache[page] = np.array(Image.open(fp).convert("L")) < INK
        return ink_cache[page]

    ref_qs = ref.get("questions") or []
    pred_qs = _pred_questions(run_id, page_sizes)
    R_items = _ordered_items(ref_qs)
    P_items = _ordered_items(pred_qs)

    flags: list[dict[str, Any]] = []
    q_results: list[dict[str, Any]] = []
    missing_ref = 0
    extra_pred = 0
    passed_ref = 0

    # Match strictly by question order (sequence), not by printed/extracted number:
    # reference and prediction are both ordered top-to-bottom in reading order.
    for idx in range(max(len(R_items), len(P_items))):
        ritem = R_items[idx] if idx < len(R_items) else None
        pitem = P_items[idx] if idx < len(P_items) else None
        if ritem is not None and pitem is None:
            number, occ = ritem["number"], ritem["occurrence"]
            missing_ref += 1
            fl = {
                "order_idx": idx,
                "question_no": number, "occurrence": occ, "type": "missing_pred",
                "reasons": ["missing_pred_question"], "miss_px": 0, "extra_px": 0,
                "fragments": [],
            }
            flags.append(fl)
            q_results.append({"passed": False, **fl})
            continue
        if ritem is None and pitem is not None:
            number, occ = pitem["number"], pitem["occurrence"]
            extra_pred += 1
            fl = {
                "order_idx": idx,
                "question_no": number, "occurrence": occ,
                "pred_question_no": number, "pred_occurrence": occ,
                "type": "extra_pred",
                "reasons": ["extra_pred_question"], "miss_px": 0, "extra_px": 0,
                "fragments": [],
            }
            flags.append(fl)
            q_results.append({"passed": False, **fl})
            continue

        rq = ritem["question"]
        pq = pitem["question"]
        number, occ = ritem["number"], ritem["occurrence"]
        pred_number, pred_occ = pitem["number"], pitem["occurrence"]
        base = {
            "order_idx": idx,
            "question_no": number, "occurrence": occ,
            "pred_question_no": pred_number, "pred_occurrence": pred_occ,
        }

        rf = rq.get("fragments") or []
        pf = pq.get("fragments") or []
        reasons: list[str] = []
        if len(rf) != len(pf):
            reasons.append("fragment_count_mismatch")
        if sorted(int(f["page"]) for f in rf) != sorted(int(f["page"]) for f in pf):
            reasons.append("page_sequence_mismatch")
        delivered = _delivered_ink_masks(run, pq, page_sizes) if pq.get("crop_path") else None
        pages_all = sorted(set(int(f["page"]) for f in rf) | set(int(f["page"]) for f in pf))
        frag_details = []
        for fi, page in enumerate(pages_all):
            W, H = page_sizes.get(page, (0, 0))
            if not W or not H:
                continue
            ink = ink_page(page)
            Page_ref = [f for f in rf if int(f["page"]) == page]
            Page_pred = [f for f in pf if int(f["page"]) == page]
            Rbox = _boxes_mask(Page_ref, H, W)
            Pbox = _boxes_mask(Page_pred, H, W)
            Rm = ink & Rbox
            if delivered is not None:
                Pm = delivered.get(page)
                if Pm is None:
                    Pm = np.zeros((H, W), dtype=bool)
            else:
                Pm = ink & Pbox
            miss = int((Rm & ~Pm).sum())
            extra = int((Pm & ~Rbox).sum())
            if miss or extra:
                reasons.append("ink_diff")
            frag_details.append({
                "fi": fi, "page": page,
                "ref_bbox": _bbox_union([f["bbox"] for f in Page_ref]),
                "pred_bbox": _bbox_union([f["bbox"] for f in Page_pred]),
                "miss_px": miss, "extra_px": extra,
            })
        if reasons:
            fl = {
                **base, "type": "mismatch",
                "reasons": list(dict.fromkeys(reasons)),
                "miss_px": sum(x.get("miss_px", 0) for x in frag_details),
                "extra_px": sum(x.get("extra_px", 0) for x in frag_details),
                "fragments": frag_details,
            }
            flags.append(fl)
            q_results.append({"passed": False, **fl})
        else:
            passed_ref += 1
            q_results.append({**base, "passed": True})

    total_ref = len(R_items)
    summary = {
        "total_ref_questions": total_ref,
        "pred_questions": len(pred_qs),
        "passed": passed_ref,
        "flagged": total_ref - passed_ref,
        "missing_pred_questions": missing_ref,
        "extra_pred_questions": extra_pred,
        "pass_rate": round(passed_ref / total_ref * 100, 2) if total_ref else 0.0,
        "fully_passed": (total_ref - passed_ref) == 0 and extra_pred == 0,
        "flag_count": len(flags),
    }
    return {
        "available": True,
        "eval_version": EVAL_VERSION,
        "strict_engine_version": STRICT_ENGINE_VERSION,
        "reference_hash": ref_hash,
        "run_id": run_id,
        "task_id": task_id,
        "strategy": run.get("strategy"),
        "raw_task": ref.get("raw_task"),
        "source_set": ref.get("source_set"),
        "summary": summary,
        "flags": flags,
        "question_results": q_results,
    }


# ---------------- optional LLM judge (deepseek-flash) ----------------

def _crop_question(imgs: list[Image.Image], frags: list[dict[str, Any]], pad: int = 0) -> Image.Image:
    chunks = []
    # Keep fragment order within each page (cross-column continuation, e.g. a
    # question's options at the top of the next column, must stay after its stem).
    for f in sorted(frags, key=lambda x: int(x["page"])):
        idx = int(f["page"]) - 1
        if idx < 0 or idx >= len(imgs):
            continue
        im = imgs[idx]
        W, H = im.size
        x1, y1, x2, y2 = _clip_box(f["bbox"], W, H)
        x1, y1 = max(0, x1 - pad), max(0, y1 - pad)
        x2, y2 = min(W, x2 + pad), min(H, y2 + pad)
        if x2 > x1 and y2 > y1:
            chunks.append(im.crop((x1, y1, x2, y2)).convert("RGB"))
    if not chunks:
        return Image.new("RGB", (120, 40), "white")
    w = max(c.width for c in chunks)
    h = sum(c.height for c in chunks) + 6 * (len(chunks) - 1)
    out = Image.new("RGB", (w, h), "white")
    y = 0
    for c in chunks:
        out.paste(c, (0, y))
        y += c.height + 6
    return out


def _make_overview(page_img: Image.Image, ref_frags: list[dict], pred_frags: list[dict],
                   delivered_mask: np.ndarray | None = None):
    W, H = page_img.size
    boxes = [f["bbox"] for f in ref_frags + pred_frags]
    all_x = [b[0] for b in boxes] + [b[2] for b in boxes]
    all_y = [b[1] for b in boxes] + [b[3] for b in boxes]
    rx1, ry1, rx2, ry2 = max(0, int(min(all_x) - 60)), max(0, int(min(all_y) - 60)), \
        min(W, int(max(all_x) + 60)), min(H, int(max(all_y) + 60))
    if rx2 <= rx1 or ry2 <= ry1:
        rx1, ry1, rx2, ry2 = 0, 0, W, H
    gray = np.array(page_img.convert("L"))
    arr = np.repeat(gray[ry1:ry2, rx1:rx2, None], 3, axis=2).astype(np.uint8)
    ink = gray[ry1:ry2, rx1:rx2] < INK
    rmask = np.zeros_like(ink); pmask = np.zeros_like(ink)
    for f in ref_frags:
        x1, y1, x2, y2 = _clip_box(f["bbox"], W, H)
        rmask[max(0, y1-ry1):max(0, y2-ry1), max(0, x1-rx1):max(0, x2-rx1)] = True
    for f in pred_frags:
        x1, y1, x2, y2 = _clip_box(f["bbox"], W, H)
        pmask[max(0, y1-ry1):max(0, y2-ry1), max(0, x1-rx1):max(0, x2-rx1)] = True
    if delivered_mask is not None:
        dm = delivered_mask[ry1:ry2, rx1:rx2]
        miss = ink & rmask & ~dm
        extra = dm & ~rmask
    else:
        miss = ink & rmask & ~pmask
        extra = ink & pmask & ~rmask
    # Judge must see only the content visible in the reference/prediction crops
    # (human view). Mask neighboring page text outside both boxes, and for
    # workflow delivered crops also mask pixels that were whited out on delivery.
    visible = rmask | pmask
    if delivered_mask is not None:
        visible = rmask | (pmask & (delivered_mask[ry1:ry2, rx1:rx2] | ~ink))
    arr[~visible] = (255, 255, 255)
    arr[miss] = (0, 220, 255)
    arr[extra] = (255, 0, 220)
    ov = Image.fromarray(arr, "RGB")
    draw = ImageDraw.Draw(ov)
    for f in ref_frags:
        x1, y1, x2, y2 = _clip_box(f["bbox"], W, H)
        draw.rectangle([x1 - rx1, y1 - ry1, x2 - rx1, y2 - ry1], outline=(0, 200, 0), width=3)
    for f in pred_frags:
        x1, y1, x2, y2 = _clip_box(f["bbox"], W, H)
        draw.rectangle([x1 - rx1, y1 - ry1, x2 - rx1, y2 - ry1], outline=(255, 0, 0), width=3)
    ys, xs = np.where(miss | extra)
    if len(xs):
        dx1, dy1, dx2, dy2 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
    else:
        dx1, dy1, dx2, dy2 = 0, 0, ov.width, ov.height
    return ov, (dx1, dy1, dx2, dy2)


def _save_jpg(img: Image.Image, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img.convert("RGB").save(path, format="JPEG", quality=90)


def _build_evidence(task_id: int, run_id: int, order_idx: int, out_dir: Path,
                    ref_qs: list[dict[str, Any]], pred_qs: list[dict[str, Any]]) -> list[Path] | None:
    from .db import db
    with db() as conn:
        run = conn.execute("SELECT * FROM parsing_runs WHERE id=?", (run_id,)).fetchone()
        run = dict(run) if run else {}
    ref = get_task_reference(task_id) or {}
    pages = ref.get("pages") or []
    page_sizes: dict[int, tuple[int, int]] = {}
    imgs = []
    try:
        for idx, p in enumerate(pages):
            pg = int(p.get("page") or idx + 1)
            page_sizes[pg] = (int(p.get("width") or 0), int(p.get("height") or 0))
            fp = DATA_DIR / str(p.get("preview_url") or "").replace("/media/", "", 1)
            imgs.append(Image.open(fp).convert("RGB"))
    except Exception:
        return None
    if not imgs:
        return None
    rq = ref_qs[order_idx] if 0 <= int(order_idx) < len(ref_qs) else None
    pq = pred_qs[order_idx] if 0 <= int(order_idx) < len(pred_qs) else None
    if not rq or not pq:
        return None
    rf = rq.get("fragments") or []
    pf = pq.get("fragments") or []
    # Use exactly the same crop rendering bytes that the human compare view uses.
    ref_crop = _crop_with_boxes(imgs, rf, None, upscale_to=1500) or _crop_question(imgs, rf)
    # 预测侧直接使用最终交付裁图（已做 VLM 清洗/去重），不能再用原页 bbox 重画
    crop_rel = pq.get("crop_path")
    pred_crop = None
    pred_src = None
    if crop_rel:
        fp = DATA_DIR / str(crop_rel)
        if fp.is_file():
            pred_src = fp
            try:
                pred_crop = Image.open(fp).convert("RGB")
            except Exception:
                pred_crop = None
    if pred_crop is None:
        pred_crop = _crop_question(imgs, pf)
    delivered = _delivered_ink_masks(run, pq, page_sizes) if crop_rel else None
    # primary page = page with largest total mismatch area / first fragment
    primary = 1
    best = -1
    for i in range(len(pages)):
        pg = i + 1
        r_boxes = [f for f in rf if int(f["page"]) == pg]
        p_boxes = [f for f in pf if int(f["page"]) == pg]
        area = sum(max(0, f["bbox"][2]-f["bbox"][0]) * max(0, f["bbox"][3]-f["bbox"][1]) for f in r_boxes + p_boxes)
        if area > best:
            best, primary = area, pg
    dm = delivered.get(primary) if delivered else None
    ov, diff_box = _make_overview(imgs[primary - 1], [f for f in rf if int(f["page"]) == primary],
                                  [f for f in pf if int(f["page"]) == primary],
                                  delivered_mask=dm)
    dx1, dy1, dx2, dy2 = diff_box
    zx1, zy1 = max(0, dx1 - 30), max(0, dy1 - 30)
    zx2, zy2 = min(ov.width, dx2 + 30), min(ov.height, dy2 + 30)
    zoom = ov.crop((zx1, zy1, zx2, zy2))
    if zoom.width < 10 or zoom.height < 10:
        zoom = ov
    scale = max(1, min(4, int(800 / max(1, max(zoom.width, zoom.height)))))
    if scale > 1:
        zoom = zoom.resize((zoom.width * scale, zoom.height * scale), Image.Resampling.NEAREST)
    paths = [out_dir / "1_ref.jpg", out_dir / "2_pred.jpg", out_dir / "3_overview.jpg", out_dir / "4_zoom.jpg"]
    # 1_ref/2_pred bypass _save_jpg, so create the evidence dir here first.
    out_dir.mkdir(parents=True, exist_ok=True)
    for img, p in zip([ref_crop, pred_crop, ov, zoom], paths):
        if p.name == "1_ref.jpg":
            img.convert("RGB").save(p, format="JPEG", quality=93)
            continue
        if p.name == "2_pred.jpg" and pred_src is not None and pred_src.suffix.lower() in (".jpg", ".jpeg"):
            # Byte-identical copy: judge sees exactly the delivered crop file served to humans.
            p.write_bytes(pred_src.read_bytes())
            continue
        _save_jpg(img, p)
    # 3_overview/4_zoom are kept for local debugging only; the judge receives ONLY
    # the exact two images a human sees (reference crop + delivered prediction crop).
    return paths[:2]


def _call_judge(prompt: str, images: list[Path], key: str) -> tuple[dict | None, str | None, dict]:
    content = [dict(type="text", text=prompt)]
    for p in images:
        url = "data:image/jpeg;base64," + base64.b64encode(p.read_bytes()).decode("ascii")
        content.append(dict(type="image_url", image_url=dict(url=url)))
    body = dict(model=JUDGE_MODEL, messages=[dict(role="user", content=content)],
                temperature=0, max_tokens=700, stream=False,
                response_format={"type": "json_object"}, thinking={"type": "disabled"})
    conn = http.client.HTTPSConnection(JUDGE_HOST, timeout=180)
    t0 = time.perf_counter()
    res_meta: dict[str, Any] = {}
    try:
        conn.request("POST", JUDGE_PATH, json.dumps(body, ensure_ascii=False).encode("utf8"),
                     {"Content-Type": "application/json", "Authorization": "Bearer " + key})
        r = conn.getresponse()
        raw = r.read().decode("utf8", "replace")
        res_meta["status"] = r.status
        res_meta["seconds"] = round(time.perf_counter() - t0, 2)
        if r.status != 200:
            return None, f"http_{r.status}", res_meta
        data = json.loads(raw)
        res_meta["usage"] = data.get("usage") or {}
        text = data["choices"][0]["message"]["content"]
        obj, err = _parse_verdict(text)
        return obj, err, res_meta
    except Exception as e:
        res_meta["seconds"] = round(time.perf_counter() - t0, 2)
        return None, type(e).__name__, res_meta
    finally:
        conn.close()


def _parse_verdict(content: str | None):
    t = (content or "").strip()
    t = re.sub(r"^```(?:json)?\s*", "", t)
    t = re.sub(r"\s*```$", "", t)
    try:
        obj = json.loads(t)
    except Exception:
        i, j = t.find("{"), t.rfind("}")
        if i < 0 or j <= i:
            return None, "not_json"
        try:
            obj = json.loads(t[i:j + 1])
        except Exception as e:
            return None, f"json_err:{str(e)[:60]}"
    if not isinstance(obj, dict):
        return None, "not_object"
    need = {"verdict", "category", "confidence", "reason"}
    if set(obj.keys()) != need:
        if set(obj.keys()) == need - {"confidence"}:
            obj["confidence"] = "medium"
        else:
            return None, f"keys_mismatch:{sorted(obj.keys())}"
    if obj["verdict"] not in ("pass", "fail"):
        return None, "bad_verdict"
    if obj["category"] not in ("truncation", "foreign_content", "missing_element", "antialias", "extra_margin_or_noise", "other"):
        return None, "bad_category"
    if obj["confidence"] not in ("high", "medium", "low"):
        return None, "bad_confidence"
    if not isinstance(obj["reason"], str) or len(obj["reason"]) > 120:
        return None, "bad_reason"
    return obj, None


def apply_llm_judge(result: dict[str, Any], eval_id: int) -> dict[str, Any]:
    """Judge only strict-flagged questions; missing prediction is fail without API."""
    key = (get_env("DEEPSEEK_API_KEY") or "").strip()
    flags = [f for f in result.get("flags") or []]
    if not flags:
        result["llm"] = {"enabled": True, "judge_version": JUDGE_VERSION, "used": 0, "pass": 0, "fail": 0, "errors": 0, "judged": []}
        return result
    if not key:
        result["llm"] = {"enabled": True, "judge_version": JUDGE_VERSION, "error": "缺少 DEEPSEEK_API_KEY，无法调用 deepseek-flash"}
        return result
    prompt = JUDGE_PROMPT.read_text(encoding="utf-8") if JUDGE_PROMPT.exists() else ""
    if not prompt:
        result["llm"] = {"enabled": True, "judge_version": JUDGE_VERSION, "error": "缺少 judge prompt"}
        return result
    task_id = int(result["task_id"])
    ref_qs_all = (get_task_reference(task_id) or {}).get("questions") or []
    pred_qs_all = _pred_questions(result["run_id"])
    out = []
    used = 0
    counters = {"pass": 0, "fail": 0, "errors": 0}

    def judge_one(fl: dict[str, Any], idx: int) -> dict[str, Any]:
        no, occ = _norm_no(fl.get("question_no")), int(fl.get("occurrence") or 0)
        k = (no, occ)
        base = {"question_no": no, "occurrence": occ, "raw_type": fl.get("type"),
                "reasons": fl.get("reasons"), "miss_px": fl.get("miss_px"), "extra_px": fl.get("extra_px")}
        if fl.get("type") == "missing_pred":
            return {**base, "verdict": "fail", "category": "missing_element", "confidence": "high",
                    "reason": "预测结果中缺少该题号", "source": "rule"}
        if fl.get("type") == "extra_pred":
            return {**base, "verdict": "fail", "category": "foreign_content", "confidence": "high",
                    "reason": "预测结果多出标准标注中不存在的题目", "source": "rule"}
        oidx = fl.get("order_idx")
        if oidx is None:
            oidx = _find_order_index(ref_qs_all, k)
        if oidx is None:
            oidx = _find_order_index(pred_qs_all, k)
        if oidx is None:
            return {**base, "verdict": "fail", "category": "missing_element", "confidence": "high",
                    "reason": "无法定位题目顺序", "source": "rule", "parse_error": "no_order_idx"}
        ed = EVAL_DIR / f"eval_{eval_id}" / f"q_{idx}_{no}_{occ}"
        imgs = _build_evidence(task_id, int(result["run_id"]), int(oidx), ed, ref_qs_all, pred_qs_all)
        if not imgs:
            return {**base, "verdict": "fail", "category": "missing_element", "confidence": "high",
                    "reason": "无法生成复核证据图", "source": "rule", "parse_error": "no_evidence"}
        obj, err, meta = _call_judge(prompt, imgs, key)
        return {**base, "verdict": (obj or {}).get("verdict"), "category": (obj or {}).get("category"),
                "confidence": (obj or {}).get("confidence"), "reason": (obj or {}).get("reason"),
                "source": "llm", "parse_error": err, "seconds": meta.get("seconds"),
                "usage": meta.get("usage") or {}}

    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = {ex.submit(judge_one, fl, i): i for i, fl in enumerate(flags)}
        rows = [None] * len(flags)
        for fu in as_completed(futs):
            i = futs[fu]
            try:
                row = fu.result()
            except Exception as e:
                row = {"question_no": flags[i].get("question_no"), "verdict": None,
                       "parse_error": type(e).__name__, "reason": "judge 异常", "source": "llm"}
            rows[i] = row
    for row in rows:
        v = row.get("verdict")
        if v == "pass":
            counters["pass"] += 1
        elif v == "fail":
            counters["fail"] += 1
        else:
            counters["errors"] += 1
        if row.get("source") == "llm":
            used += 1
        out.append(row)
    result["llm"] = {"enabled": True, "judge_version": JUDGE_VERSION, "used": used, **counters, "judged": out, "model": JUDGE_MODEL}
    return result


# ---------------- per-question comparison crops ----------------

def _open_preview_pages(task_id: int) -> tuple[dict[str, Any] | None, list[Image.Image]]:
    ref = get_task_reference(task_id)
    if not ref:
        return None, []
    imgs: list[Image.Image] = []
    for p in ref.get("pages") or []:
        rel = str(p.get("preview_url") or "").replace("/media/", "", 1)
        fp = DATA_DIR / rel
        if not fp.is_file():
            return ref, []
        imgs.append(Image.open(fp).convert("RGB"))
    return ref, imgs


def _crop_with_boxes(imgs: list[Image.Image], frags: list[dict[str, Any]], color: tuple[int, int, int] | None = None,
                    upscale_to: int | None = None, pad: int = 0) -> Image.Image | None:
    chunks = []
    # Keep fragment order within each page (cross-column continuation, e.g. a
    # question's options at the top of the next column, must stay after its stem).
    for f in sorted(frags, key=lambda x: int(x["page"])):
        idx = int(f["page"]) - 1
        if idx < 0 or idx >= len(imgs):
            continue
        im = imgs[idx]
        W, H = im.size
        x1, y1, x2, y2 = _clip_box(f["bbox"], W, H)
        # 展示裁图默认严格等于框选区域（pad=0），不额外扩入相邻题墨迹。
        cx1, cy1 = x1 - pad, y1 - pad
        cx2, cy2 = x2 + pad, y2 + pad
        crop = Image.new("RGB", (cx2 - cx1, cy2 - cy1), "white")
        sx1, sy1 = max(0, cx1), max(0, cy1)
        sx2, sy2 = min(W, cx2), min(H, cy2)
        if sx2 > sx1 and sy2 > sy1:
            crop.paste(im.crop((sx1, sy1, sx2, sy2)), (sx1 - cx1, sy1 - cy1))
        if color is not None:
            dr = ImageDraw.Draw(crop)
            dr.rectangle([x1 - cx1, y1 - cy1, x2 - cx1 - 1, y2 - cy1 - 1], outline=color, width=3)
        chunks.append(crop)
    if not chunks:
        return None
    w = max(c.width for c in chunks)
    h = sum(c.height for c in chunks) + 8 * (len(chunks) - 1)
    out = Image.new("RGB", (w, h), "white")
    y = 0
    for c in chunks:
        out.paste(c, (0, y))
        y += c.height + 8
    max_w = max(upscale_to or 0, 1300)
    if out.width > max_w:
        k = max_w / out.width
        out = out.resize((int(out.width * k), int(out.height * k)), Image.Resampling.LANCZOS)
    elif upscale_to and out.width < upscale_to:
        k = min(3.0, upscale_to / max(1, out.width))
        out = out.resize((int(out.width * k), int(out.height * k)), Image.Resampling.LANCZOS)
    elif out.width < 360:
        k = min(2.0, 360 / max(1, out.width))
        out = out.resize((int(out.width * k), int(out.height * k)), Image.Resampling.LANCZOS)
    return out


def render_reference_crop_jpeg(task_id: int, question_no: str, occurrence: int = 0) -> bytes | None:
    """Enlarged crop of one standard-annotation question (plain crop, no border)."""
    ref, imgs = _open_preview_pages(task_id)
    if not ref or not imgs:
        return None
    groups = _group(ref.get("questions") or [])
    q = groups.get((_norm_no(question_no), int(occurrence or 0)))
    if not q or not q.get("fragments"):
        return None
    img = _crop_with_boxes(imgs, q["fragments"], None, upscale_to=1500)
    if img is None:
        return None
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=93)
    return buf.getvalue()


def render_compare_jpeg(run_id: int, question_no: str, occurrence: int = 0, side: str = "ref",
                        order_idx: int | None = None) -> bytes | None:
    from .db import db
    with db() as conn:
        run = conn.execute("SELECT task_id FROM parsing_runs WHERE id=?", (run_id,)).fetchone()
    if not run:
        return None
    task_id = int(run["task_id"])
    ref, imgs = _open_preview_pages(task_id)
    if not ref or not imgs:
        return None
    key = (_norm_no(question_no), int(occurrence or 0))
    if order_idx is not None:
        if side == "ref":
            items = ref.get("questions") or []
        else:
            items = _pred_questions(run_id)
        q = items[order_idx] if 0 <= int(order_idx) < len(items) else None
    elif side == "ref":
        groups = _group(ref.get("questions") or [])
        q = groups.get(key)
    else:
        groups = _group(_pred_questions(run_id))
        q = groups.get(key)
    if not q or not q.get("fragments"):
        return None
    if side == "pred" and q.get("crop_path"):
        fp = DATA_DIR / str(q["crop_path"])
        if fp.is_file():
            try:
                if fp.suffix.lower() in (".jpg", ".jpeg"):
                    return fp.read_bytes()
                im = Image.open(fp).convert("RGB")
                buf = io.BytesIO()
                im.save(buf, format="JPEG", quality=92)
                return buf.getvalue()
            except Exception:
                pass
    img = _crop_with_boxes(imgs, q["fragments"], None)
    if img is None:
        return None
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=92)
    return buf.getvalue()


# ---------------- persistence + background jobs ----------------

def _create_eval_row(task_id: int, run_id: int, llm_enabled: bool) -> int:
    from .db import db
    with db() as conn:
        cur = conn.execute(
            "INSERT INTO run_evaluations (batch_id, task_id, run_id, llm_enabled, status, created_at) VALUES (?,?,?,?,?,?)",
            (None, task_id, run_id, 1 if llm_enabled else 0, "pending", now_iso()),
        )
        return int(cur.lastrowid)


# ---------------- reference-change cache invalidation ----------------

def current_reference_hash(task_id: int) -> str:
    """Content hash of the task's stored reference annotation (bypasses in-memory cache)."""
    from .db import db
    with db() as conn:
        row = conn.execute("SELECT questions_json FROM task_annotations WHERE task_id=?", (int(task_id),)).fetchone()
    raw = row["questions_json"] if row and row["questions_json"] else ""
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def invalidate_task_evaluations(task_id: int) -> int:
    """Invalidate all cached/running evaluations of a task whose reference changed."""
    from .db import db
    with db() as conn:
        cur = conn.execute(
            "UPDATE run_evaluations SET status='invalidated' "
            "WHERE task_id=? AND status IN ('pending','running','completed','unavailable')",
            (int(task_id),),
        )
        # 人工复测按 order_idx 绑定标准题序；标注改动后旧结论不能再复用。
        conn.execute("DELETE FROM evaluation_human_reviews WHERE task_id=?", (int(task_id),))
        return int(cur.rowcount or 0)


def _refresh_strict_row_if_stale(d: dict[str, Any]) -> None:
    """Locally refresh strict0 cache rows built with an older strict engine.

    - Pure local pixel recomputation; NEVER calls LLM / judge API.
    - Reuses previously paid LLM verdicts only for questions that STILL fail strict
      (matched by order_idx via old flags -> old judged index correspondence), so
      summary.passed + llm.pass never double-counts a question that now passes strict.
    - Newly flagged items with no prior judge verdict get verdict=None/pending_llm
      and are not counted as pass; user-triggered LLM review remains opt-in.
    Updates both the DB row and the passed-in row dict (result_json and columns).
    """
    from .db import db
    if d.get("status") != "completed" or not d.get("result_json"):
        return
    old_res = loads(d["result_json"], None)
    if not isinstance(old_res, dict) or not old_res.get("available"):
        return
    if int(old_res.get("strict_engine_version") or 1) >= STRICT_ENGINE_VERSION:
        return
    with _STRICT_REFRESH_LOCK:
        # Re-check under lock in case another thread just refreshed it.
        with db() as conn:
            row = conn.execute("SELECT result_json, status FROM run_evaluations WHERE id=?", (int(d["id"]),)).fetchone()
        if row and row["result_json"] and row["status"] != "completed":
            return
        if row and row["result_json"]:
            cur_res = loads(row["result_json"], None)
            if isinstance(cur_res, dict) and int(cur_res.get("strict_engine_version") or 1) >= STRICT_ENGINE_VERSION:
                d["result_json"] = row["result_json"]
                return
        new_res = evaluate_run_strict(int(d["run_id"]))
        if not new_res.get("available"):
            return
        old_llm = old_res.get("llm") or {}
        has_old_llm = bool(old_llm.get("enabled"))
        llm_pass = llm_fail = llm_pending = llm_err = llm_reused = 0
        if has_old_llm:
            old_flags = old_res.get("flags") or []
            old_judged = old_llm.get("judged") or []
            jmap: dict[int, dict] = {}
            for i, fl in enumerate(old_flags):
                if i < len(old_judged) and isinstance(old_judged[i], dict) and fl.get("order_idx") is not None:
                    jmap[int(fl["order_idx"])] = old_judged[i]
            new_judged: list[dict[str, Any]] = []
            for fl in new_res.get("flags") or []:
                oidx = fl.get("order_idx")
                base = {
                    "question_no": _norm_no(fl.get("question_no")),
                    "occurrence": int(fl.get("occurrence") or 0),
                    "raw_type": fl.get("type"),
                    "reasons": fl.get("reasons"),
                    "miss_px": fl.get("miss_px"),
                    "extra_px": fl.get("extra_px"),
                }
                prev = jmap.get(int(oidx)) if oidx is not None else None
                if prev is not None and prev.get("verdict") in ("pass", "fail"):
                    nr = {**base,
                          "verdict": prev.get("verdict"), "category": prev.get("category"),
                          "confidence": prev.get("confidence"), "reason": prev.get("reason"),
                          "source": prev.get("source"), "reused_judge": True}
                    llm_reused += 1
                    if nr["verdict"] == "pass":
                        llm_pass += 1
                    else:
                        llm_fail += 1
                else:
                    nr = {**base, "verdict": None, "category": None, "confidence": None,
                          "reason": "strict 映射引擎修正后需复核此项，尚未重新调用 LLM（未自动扣费）；可点击 LLM 复核补判",
                          "source": "pending_llm", "pending_reason": "strict_engine_refresh"}
                    llm_pending += 1
                new_judged.append(nr)
            new_res["llm"] = {
                "enabled": True, "judge_version": int(old_llm.get("judge_version") or JUDGE_VERSION),
                "used": 0, "pass": llm_pass, "fail": llm_fail, "errors": llm_err,
                "pending": llm_pending, "reused": llm_reused,
                "judged": new_judged, "model": old_llm.get("model") or JUDGE_MODEL,
                "note": "strict 引擎本地重算；已保留原 LLM 复核结论（对仍 flag 项复用，不重调 API）",
            }
        summ = new_res.get("summary") or {}
        llm_doc = new_res.get("llm") or {}
        with db() as conn:
            conn.execute(
                "UPDATE run_evaluations SET total_ref=?, passed=?, flagged=?, llm_enabled=?, "
                "llm_used=?, llm_pass=?, llm_fail=?, result_json=? WHERE id=? AND status='completed'",
                (int(summ.get("total_ref_questions") or 0), int(summ.get("passed") or 0),
                 int(summ.get("flagged") or 0) + int(summ.get("extra_pred_questions") or 0),
                 1 if (has_old_llm or d.get("llm_enabled")) else 0,
                 0, llm_pass, llm_fail, dumps(new_res), int(d["id"])),
            )
        d["result_json"] = dumps(new_res)
        d["total_ref"] = int(summ.get("total_ref_questions") or 0)
        d["passed"] = int(summ.get("passed") or 0)
        d["flagged"] = int(summ.get("flagged") or 0) + int(summ.get("extra_pred_questions") or 0)
        d["llm_used"] = 0
        d["llm_pass"] = llm_pass
        d["llm_fail"] = llm_fail


def _row_ref_hash_and_check(d: dict[str, Any]) -> bool:
    """Return True if an evaluation row was computed against the current reference.

    Legacy completed rows without a recorded hash are lazily stamped with the
    current hash (valid as long as no reference write happened since).  Rows
    that fail the check are marked 'invalidated' in storage so they are never
    reused as strict/LLM caches.
    """
    from .db import db
    task_id = int(d["task_id"])
    cur_hash = current_reference_hash(task_id)
    res = d.get("_parsed_result")
    if res is None and d.get("result_json"):
        res = loads(d["result_json"], None)
    if d.get("status") in ("pending", "running"):
        # In-flight jobs store the hash in result_json only on completion; a manual
        # reference write already flips their status to 'invalidated' via
        # invalidate_task_evaluations, so still-active pending/running rows are current.
        return True
    stored_hash = (res or {}).get("reference_hash") if isinstance(res, dict) else None
    if stored_hash is None:
        if d.get("status") not in ("completed", "unavailable") or not isinstance(res, dict):
            return False
        # Lazy one-time stamp for pre-existing cache rows created before this feature.
        res = dict(res)
        res["reference_hash"] = cur_hash
        with db() as conn:
            conn.execute("UPDATE run_evaluations SET result_json=? WHERE id=? AND status IN ('completed','unavailable')",
                         (dumps(res), int(d["id"])))
        d["result_json"] = dumps(res)
        if d.get("status") == "completed":
            _refresh_strict_row_if_stale(d)
        return True
    if stored_hash == cur_hash:
        if d.get("status") == "completed":
            _refresh_strict_row_if_stale(d)
        return True
    with db() as conn:
        conn.execute("UPDATE run_evaluations SET status='invalidated' WHERE id=? AND status IN ('pending','running','completed','unavailable')",
                     (int(d["id"]),))
    return False


def _latest_cached_row(run_id: int) -> dict[str, Any] | None:
    from .db import db
    with db() as conn:
        rows = conn.execute(
            "SELECT * FROM run_evaluations WHERE run_id=? ORDER BY id DESC LIMIT 20", (run_id,)
        ).fetchall()
    for r in rows:
        d = dict(r)
        if d.get("status") in ("pending", "running"):
            if _row_ref_hash_and_check(d):
                return d
            continue
        if d.get("status") in ("completed", "unavailable") and d.get("result_json"):
            res = loads(d["result_json"], None) or {}
            if res.get("eval_version") == EVAL_VERSION:
                if _row_ref_hash_and_check(d):
                    return d
    return None


def _llm_done(res: dict[str, Any] | None) -> bool:
    llm = (res or {}).get("llm") or {}
    return (bool(llm.get("enabled")) and not llm.get("error")
            and int(llm.get("judge_version") or 0) == JUDGE_VERSION
            and not int(llm.get("pending") or 0)
            and not int(llm.get("errors") or 0))


def _update_llm_fields(conn, eval_id: int, res: dict[str, Any], duration_ms: int | None = None) -> None:
    summ = res.get("summary") or {}
    llm = res.get("llm") or {}
    sets = ("UPDATE run_evaluations SET status=?, finished_at=?, llm_enabled=?, total_ref=?, passed=?, flagged=?, "
            "llm_used=?, llm_pass=?, llm_fail=?, result_json=?, error=?")
    params: list[Any] = [
        "completed", now_iso(), 1 if llm.get("enabled") else 0,
        int(summ.get("total_ref_questions") or 0), int(summ.get("passed") or 0),
        int(summ.get("flagged") or 0) + int(summ.get("extra_pred_questions") or 0),
        int(llm.get("used") or 0), int(llm.get("pass") or 0), int(llm.get("fail") or 0),
        dumps(res), None,
    ]
    if duration_ms is not None:
        sets += ", duration_ms=?"
        params.append(duration_ms)
    sets += " WHERE id=?"
    params.append(eval_id)
    conn.execute(sets, tuple(params))


def _run_eval_job(eval_id: int) -> None:
    from .db import db
    with _RUNNING_LOCK:
        if eval_id in _RUNNING_IDS:
            return
        _RUNNING_IDS.add(eval_id)
    t0 = time.perf_counter()
    try:
        with db() as conn:
            row = dict(conn.execute("SELECT * FROM run_evaluations WHERE id=?", (eval_id,)).fetchone())
            conn.execute("UPDATE run_evaluations SET status='running' WHERE id=?", (eval_id,))
        res = evaluate_run_strict(int(row["run_id"]))
        if bool(row.get("llm_enabled")) and res.get("available"):
            res = apply_llm_judge(res, eval_id)
        summ = res.get("summary") or {}
        llm = res.get("llm") or {}
        status = "completed" if res.get("available") else "unavailable"
        with db() as conn:
            conn.execute(
                "UPDATE run_evaluations SET status=?, finished_at=?, duration_ms=?, total_ref=?, passed=?, flagged=?, "
                "llm_used=?, llm_pass=?, llm_fail=?, result_json=?, error=? WHERE id=?",
                (status, now_iso(), int((time.perf_counter() - t0) * 1000),
                 int(summ.get("total_ref_questions") or 0), int(summ.get("passed") or 0),
                 int(summ.get("flagged") or 0) + int(summ.get("extra_pred_questions") or 0),
                 int(llm.get("used") or 0), int(llm.get("pass") or 0), int(llm.get("fail") or 0),
                 dumps(res), res.get("message") if not res.get("available") else None, eval_id),
            )
    except Exception as e:
        with db() as conn:
            conn.execute("UPDATE run_evaluations SET status='failed', finished_at=?, error=? WHERE id=?",
                         (now_iso(), f"{type(e).__name__}: {e}", eval_id))
    finally:
        with _RUNNING_LOCK:
            _RUNNING_IDS.discard(eval_id)


def _run_llm_stage_job(eval_id: int) -> None:
    """Run only the LLM judge stage on an existing cached strict result."""
    from .db import db
    with _RUNNING_LOCK:
        if eval_id in _RUNNING_IDS:
            return
        _RUNNING_IDS.add(eval_id)
    t0 = time.perf_counter()
    try:
        with db() as conn:
            row = dict(conn.execute("SELECT * FROM run_evaluations WHERE id=?", (eval_id,)).fetchone())
            base_res = loads(row.get("result_json"), None)
            prev_ms = int(row.get("duration_ms") or 0)
            conn.execute("UPDATE run_evaluations SET status='running', llm_enabled=1 WHERE id=?", (eval_id,))
        if not base_res or base_res.get("available") is False:
            with db() as conn:
                conn.execute("UPDATE run_evaluations SET status=? WHERE id=?",
                             ("unavailable" if base_res else "failed", eval_id))
            return
        res = apply_llm_judge(dict(base_res), eval_id)
        with db() as conn:
            _update_llm_fields(conn, eval_id, res, prev_ms + int((time.perf_counter() - t0) * 1000))
    except Exception as e:
        with db() as conn:
            row = dict(conn.execute("SELECT * FROM run_evaluations WHERE id=?", (eval_id,)).fetchone())
            if loads(row.get("result_json"), None):
                conn.execute("UPDATE run_evaluations SET status='completed', error=? WHERE id=?",
                             (f"LLM stage {type(e).__name__}: {e}", eval_id))
            else:
                conn.execute("UPDATE run_evaluations SET status='failed', finished_at=?, error=? WHERE id=?",
                             (now_iso(), f"LLM stage {type(e).__name__}: {e}", eval_id))
    finally:
        with _RUNNING_LOCK:
            _RUNNING_IDS.discard(eval_id)


def _launch_thread(target, *args) -> None:
    threading.Thread(target=target, args=args, daemon=True).start()


def start_single_evaluation(run_id: int, llm_enabled: bool = False) -> dict[str, Any]:
    from .db import db
    with db() as conn:
        run = conn.execute("SELECT * FROM parsing_runs WHERE id=?", (run_id,)).fetchone()
        if not run:
            raise ValueError("run 不存在")
        task_id = int(run["task_id"])
    cached = _latest_cached_row(run_id)
    if cached:
        eid = int(cached["id"])
        if cached.get("status") in ("pending", "running") or not llm_enabled:
            return get_evaluation(eid)
        res = loads(cached.get("result_json"), None) or {}
        if res.get("available") is False or _llm_done(res):
            return get_evaluation(eid)
        with db() as conn:
            conn.execute("UPDATE run_evaluations SET status='running', llm_enabled=1 WHERE id=?", (eid,))
        _launch_thread(_run_llm_stage_job, eid)
        return get_evaluation(eid)
    eval_id = _create_eval_row(task_id, run_id, llm_enabled)
    _launch_thread(_run_eval_job, eval_id)
    return get_evaluation(eval_id)


def collection_evaluation_options(collection_id: int, task_ids: list[int] | None = None) -> dict[str, Any]:
    """List parsing strategies that have successful runs for the selected tasks."""
    from .db import db
    selected = None if task_ids is None else {int(x) for x in task_ids}
    with db() as conn:
        tasks = conn.execute(
            "SELECT id FROM tasks WHERE collection_id=? ORDER BY id", (collection_id,)
        ).fetchall()
        allowed = [int(t["id"]) for t in tasks if selected is None or int(t["id"]) in selected]
        if not allowed:
            return {"task_count": 0, "strategies": []}
        placeholders = ",".join("?" * len(allowed))
        rows = conn.execute(
            f"""SELECT r.strategy AS strategy,
                       COALESCE(MAX(r.strategy_label), r.strategy) AS label,
                       COUNT(DISTINCT r.task_id) AS task_count
                FROM parsing_runs r
                WHERE r.status='success' AND r.task_id IN ({placeholders})
                GROUP BY r.strategy
                ORDER BY task_count DESC, r.strategy""",
            allowed,
        ).fetchall()
    total = len(allowed)
    return {
        "task_count": total,
        "strategies": [
            {
                "strategy": r["strategy"],
                "label": r["label"] or r["strategy"],
                "task_count": int(r["task_count"]),
                "missing_count": max(0, total - int(r["task_count"])),
            }
            for r in rows
        ],
    }


def start_collection_evaluation(collection_id: int, llm_enabled: bool = False,
                                task_ids: list[int] | None = None,
                                strategy: str | None = None) -> dict[str, Any]:
    from .db import db
    batch_id = uuid.uuid4().hex[:12]
    selected = None if task_ids is None else {int(x) for x in task_ids}
    chosen_strategy = (strategy or "").strip() or None
    if selected is not None and not selected:
        raise ValueError("请先勾选任务")
    with db() as conn:
        tasks = conn.execute("SELECT id FROM tasks WHERE collection_id=? ORDER BY id", (collection_id,)).fetchall()
        pairs = []
        for t in tasks:
            tid = int(t["id"])
            if selected is not None and tid not in selected:
                continue
            if chosen_strategy:
                r = conn.execute(
                    "SELECT id FROM parsing_runs WHERE task_id=? AND status='success' AND strategy=? "
                    "ORDER BY id DESC LIMIT 1",
                    (tid, chosen_strategy),
                ).fetchone()
            else:
                r = conn.execute(
                    "SELECT id FROM parsing_runs WHERE task_id=? AND status='success' ORDER BY id DESC LIMIT 1",
                    (tid,),
                ).fetchone()
            if r:
                pairs.append((tid, int(r["id"])))
    if not pairs:
        if chosen_strategy:
            raise ValueError("所选任务中没有该版本（策略）的已完成解析结果")
        raise ValueError("所选任务中没有已完成解析的任务" if selected is not None else "集合内没有已完成解析的任务")

    plan: list[tuple[str, int]] = []
    eval_ids: list[int] = []
    for tid, rid in pairs:
        cached = _latest_cached_row(rid)
        if cached:
            eid = int(cached["id"])
            eval_ids.append(eid)
            if cached.get("status") in ("pending", "running"):
                plan.append(("none", eid))
            elif llm_enabled:
                res = loads(cached.get("result_json"), None) or {}
                if res.get("available") is not False and not _llm_done(res):
                    with db() as conn:
                        conn.execute("UPDATE run_evaluations SET status='running', llm_enabled=1 WHERE id=?", (eid,))
                    plan.append(("llm", eid))
                else:
                    plan.append(("none", eid))
            else:
                plan.append(("none", eid))
        else:
            eid = _create_eval_row(tid, rid, llm_enabled)
            eval_ids.append(eid)
            plan.append(("full", eid))
    with db() as conn:
        conn.executemany("INSERT OR IGNORE INTO evaluation_batch_items (batch_id, eval_id) VALUES (?, ?)",
                         [(batch_id, eid) for eid in eval_ids])

    def job():
        for action, eid in plan:
            if action == "full":
                _run_eval_job(eid)
            elif action == "llm":
                _run_llm_stage_job(eid)

    _launch_thread(job)
    return {"batch_id": batch_id, "count": len(eval_ids), "eval_ids": eval_ids, "reused": sum(1 for a, _ in plan if a == "none")}


def _attach_human_reviews(res: dict[str, Any]) -> dict[str, Any]:
    """Merge human pass/fail overrides and compute the final summary.

    Human review defaults to the LLM verdict when no explicit human override
    exists; explicit human pass/fail then overrides LLM. Final = human effective
    result (which itself falls back to LLM, then strict).
    """
    if not isinstance(res, dict) or not res.get("available"):
        return res
    from .db import db
    run_id = int(res.get("run_id") or 0)
    ref_hash = str(res.get("reference_hash") or "")
    rows = []
    if run_id and ref_hash:
        with db() as conn:
            rows = conn.execute(
                "SELECT order_idx, verdict, note, updated_at FROM evaluation_human_reviews "
                "WHERE run_id=? AND reference_hash=?",
                (run_id, ref_hash),
            ).fetchall()
    reviews = {int(r["order_idx"]): dict(r) for r in rows}

    qs = res.get("question_results") or []
    summary = res.get("summary") or {}
    total_ref = int(summary.get("total_ref_questions") or 0)
    extra = int(summary.get("extra_pred_questions") or 0)
    llm_rows = (res.get("llm") or {}).get("judged") or []
    llm_map: dict[tuple[str, int], Any] = {}
    for row in llm_rows:
        if isinstance(row, dict):
            llm_map[(_norm_no(row.get("question_no")), int(row.get("occurrence") or 0))] = row.get("verdict")

    human_passed = 0
    explicit_reviewed = explicit_pass = explicit_fail = 0
    effective_passed = 0
    for q in qs:
        if not isinstance(q, dict):
            continue
        is_extra = q.get("type") == "extra_pred"
        oidx = q.get("order_idx")
        lv = llm_map.get((_norm_no(q.get("question_no")), int(q.get("occurrence") or 0)))
        q["llm_verdict"] = lv
        if is_extra:
            q["human_verdict"] = None
            q["human_explicit"] = False
            q["human_note"] = ""
            q["human_updated_at"] = None
            q["effective_passed"] = False
            continue
        if q.get("passed"):
            # 严格已通过，无需人工/LLM 改判，直接计入人工复测通过与最终通过。
            q["human_verdict"] = None
            q["human_explicit"] = False
            q["human_note"] = ""
            q["human_updated_at"] = None
            q["effective_passed"] = True
            human_passed += 1
            effective_passed += 1
            continue
        review = reviews.get(int(oidx)) if oidx is not None else None
        if review:
            hv = review["verdict"]
            human_explicit = True
            explicit_reviewed += 1
            if hv == "pass":
                explicit_pass += 1
            else:
                explicit_fail += 1
            q["human_note"] = review.get("note", "")
            q["human_updated_at"] = review.get("updated_at")
        else:
            hv = lv if lv in ("pass", "fail") else None
            human_explicit = False
            q["human_note"] = ""
            q["human_updated_at"] = None
        q["human_verdict"] = hv
        q["human_explicit"] = human_explicit
        if hv == "pass":
            human_passed += 1
            q["effective_passed"] = True
            effective_passed += 1
        else:
            q["effective_passed"] = False

    res["human"] = {
        "passed": human_passed,
        "total_ref": total_ref,
        "pass_rate": round(human_passed / total_ref * 100, 2) if total_ref else 0.0,
        "explicit_reviewed": explicit_reviewed,
        "explicit_pass": explicit_pass,
        "explicit_fail": explicit_fail,
    }
    res["final"] = {
        "passed": effective_passed,
        "total_ref": total_ref,
        "pass_rate": round(effective_passed / total_ref * 100, 2) if total_ref else 0.0,
        "fully_passed": bool(total_ref > 0 and effective_passed >= total_ref and extra == 0),
    }
    return res


def set_human_review(eval_id: int, order_idx: int, verdict: str | None = None,
                     note: str = "") -> dict[str, Any]:
    """Create/update/clear one human pass/fail verdict and return the refreshed evaluation."""
    from .db import db
    verdict = (verdict or "").strip().lower() or None
    if verdict not in (None, "pass", "fail"):
        raise ValueError("verdict 只能是 pass / fail 或空（清除）")
    order_idx = int(order_idx)
    with db() as conn:
        row = conn.execute("SELECT * FROM run_evaluations WHERE id=?", (int(eval_id),)).fetchone()
        if not row:
            raise ValueError("评测记录不存在")
        d = dict(row)
        if d.get("status") != "completed":
            raise ValueError("仅已完成的评测支持人工复测")
        res = loads(d.get("result_json"), None)
        if not isinstance(res, dict) or res.get("available") is False:
            raise ValueError("评测结果不可用")
        task_id = int(d["task_id"])
        run_id = int(d["run_id"])
        cur_hash = current_reference_hash(task_id)
        stored_hash = str(res.get("reference_hash") or "")
        if stored_hash and stored_hash != cur_hash:
            raise ValueError("标准标注已修改，原评测缓存已失效，请重新评测")
        ref_hash = stored_hash or cur_hash
        target = None
        for item in res.get("question_results") or []:
            if isinstance(item, dict) and item.get("order_idx") is not None and int(item["order_idx"]) == order_idx:
                target = item
                break
        if target is None:
            raise ValueError("评测结果中没有该题顺序位置")
        if target.get("type") == "extra_pred":
            raise ValueError("多出的预测题不支持人工复测")
        if target.get("passed"):
            raise ValueError("严格通过的题目无需人工复测")
        if verdict:
            note = str(note or "").strip()
            now = now_iso()
            conn.execute(
                "INSERT INTO evaluation_human_reviews "
                "(task_id, run_id, order_idx, question_no, occurrence, verdict, note, reference_hash, created_at, updated_at) "
                "VALUES (?,?,?,?,?,?,?,?,?,?) "
                "ON CONFLICT(run_id, order_idx) DO UPDATE SET "
                "task_id=excluded.task_id, question_no=excluded.question_no, occurrence=excluded.occurrence, "
                "verdict=excluded.verdict, note=excluded.note, reference_hash=excluded.reference_hash, "
                "updated_at=excluded.updated_at",
                (task_id, run_id, order_idx, _norm_no(target.get("question_no")),
                 int(target.get("occurrence") or 0), verdict, note, ref_hash, now, now),
            )
        else:
            conn.execute(
                "DELETE FROM evaluation_human_reviews WHERE run_id=? AND order_idx=?",
                (run_id, order_idx),
            )
    return get_evaluation(eval_id)


def get_evaluation(eval_id: int) -> dict[str, Any]:
    from .db import db
    with db() as conn:
        row = conn.execute("SELECT * FROM run_evaluations WHERE id=?", (eval_id,)).fetchone()
        if not row:
            raise ValueError("评测记录不存在")
        d = dict(row)
    d["llm_enabled"] = bool(d.get("llm_enabled"))
    if d.get("status") not in ("invalidated",) and not _row_ref_hash_and_check(d):
        d["status"] = "invalidated"
    if d.get("status") == "invalidated":
        d["result"] = None
        d.pop("result_json", None)
        d["error"] = d.get("error") or "标准标注已修改，原评测缓存已失效，请重新评测"
        return d
    d["result"] = _attach_human_reviews(loads(d.pop("result_json", None), None))
    return d


def get_batch(batch_id: str) -> dict[str, Any]:
    from .db import db
    with db() as conn:
        rows = conn.execute(
            "SELECT e.*, t.name AS task_name, r.strategy AS strategy, r.strategy_label AS strategy_label "
            "FROM evaluation_batch_items bi JOIN run_evaluations e ON e.id=bi.eval_id "
            "LEFT JOIN tasks t ON t.id=e.task_id "
            "LEFT JOIN parsing_runs r ON r.id=e.run_id WHERE bi.batch_id=? ORDER BY bi.rowid", (batch_id,)
        ).fetchall()
        if not rows:
            # backward compatibility for batches created before evaluation_batch_items
            rows = conn.execute(
                "SELECT e.*, t.name AS task_name, r.strategy AS strategy, r.strategy_label AS strategy_label "
                "FROM run_evaluations e LEFT JOIN tasks t ON t.id=e.task_id "
                "LEFT JOIN parsing_runs r ON r.id=e.run_id WHERE e.batch_id=? ORDER BY e.id", (batch_id,)
            ).fetchall()
    if not rows:
        raise ValueError("评测批次不存在")
    out = []
    for r in rows:
        d = dict(r)
        d["llm_enabled"] = bool(d.get("llm_enabled"))
        if d.get("status") != "invalidated" and not _row_ref_hash_and_check(d):
            d["status"] = "invalidated"
        if d.get("status") == "invalidated":
            d["result"] = None
            d["error"] = "标准标注已修改，缓存失效"
            d.pop("result_json", None)
        else:
            d["result"] = _attach_human_reviews(loads(d.pop("result_json", None), None))
        out.append(d)
    done = sum(1 for x in out if x["status"] in ("completed", "unavailable", "failed", "invalidated"))
    return {
        "batch_id": batch_id,
        "total": len(out),
        "done": done,
        "finished": done == len(out),
        "items": out,
    }


def list_run_evaluations(run_id: int, limit: int = 20) -> list[dict[str, Any]]:
    from .db import db
    with db() as conn:
        rows = conn.execute(
            "SELECT * FROM run_evaluations WHERE run_id=? ORDER BY id DESC LIMIT ?", (run_id, limit)
        ).fetchall()
    out = []
    for r in rows:
        d = dict(r)
        d["llm_enabled"] = bool(d.get("llm_enabled"))
        # 旧版（按原始 bbox 中间态口径）或标准标注已修改的结果不再展示/复用
        if d.get("status") in ("completed", "unavailable") and (loads(d.get("result_json"), None) or {}).get("eval_version") != EVAL_VERSION:
            continue
        if d.get("status") == "invalidated":
            continue
        if not _row_ref_hash_and_check(d):
            continue
        d["result"] = _attach_human_reviews(loads(d.pop("result_json", None), None))
        out.append(d)
    return out[:limit]


def latest_evaluation_for_run(run_id: int) -> dict[str, Any] | None:
    rows = list_run_evaluations(run_id, 1)
    return rows[0] if rows else None