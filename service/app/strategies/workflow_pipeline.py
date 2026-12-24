# -*- coding: utf-8 -*-
"""Service-side workflow sync: A1-67 no-column pipeline + A1-68 duplicate-ink cleanup.

This module adapts the research scripts into a single isolated run workspace:
  1. whole-page candidate blocks WITHOUT column splitting (A1-67);
  2. grouping prompt without column numbers (A1-67 direct blocks);
  3. spatial fragment clustering + VLM clean without column keys (A1-67);
  4. conservative global duplicate-ink cleanup (A1-68, no reference labels).

No OCR/VLM/judge evaluation is done here; callers pass credentials and workers.
"""
from __future__ import annotations

import importlib.util
import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from ..config import PROJECT_ROOT

SCRIPTS = PROJECT_ROOT / "scripts"
A64 = SCRIPTS / "A1-64"


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"无法加载模块: {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_IDENTITY_LINES = None


def _identity_lines(boxes):
    boxes = sorted(boxes, key=lambda b: (b["y0"], b["x0"]))
    return [dict(x0=b["x0"], y0=b["y0"], x1=b["x1"], y1=b["y1"], text=b["text"],
                 column=b["column"], page=b["page"], kind="text", score=b["score"])
            for b in boxes]


# ---------------------------------------------------------------------------
# Stage 2: A1-67 candidates without column splitting
# ---------------------------------------------------------------------------

def _build_page_blocks_no_columns(bc, bcs, v6, im, qlines, font, page, colno=1):
    """Adapted from scripts/A1-67/build_candidates_no_columns.py::build_page_blocks."""
    rows = []
    for q in qlines:
        x0, y0, x1, y1 = q["x0"], q["y0"], q["x1"], q["y1"]
        box = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
        rows.append((box, q["text"], 1.0))
    boxes = bc.to_page_boxes(rows, 0, colno, page)
    lines = bc.line_merge(boxes)
    mask0 = np.array(im.convert("L")) < 170
    mask, _cleared = v6.clean_margin(mask0)
    Hc, Wc = mask.shape
    cm = mask.copy()
    for q in qlines:
        x0 = max(0, int(q["x0"]) - 2)
        y0 = max(0, int(q["y0"]) - 2)
        x1 = min(Wc, int(q["x1"]) + 3)
        y1 = min(Hc, int(q["y1"]) + 3)
        cm[y0:y1, x0:x1] = False
    k = max(5, int(round(font * 0.32)) * 2 + 1)
    dil = cv2.dilate(cm.astype("uint8"), cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
    n, lab, st, _ = cv2.connectedComponentsWithStats(dil)
    figs = []
    for i in range(1, n):
        xx, yy, ww, hh, _area = [int(v) for v in st[i]]
        sub = cm[yy:yy + hh, xx:xx + ww]
        ys, xs = np.nonzero(sub)
        if len(xs) < 12:
            continue
        figs.append(dict(
            x0=int(xx + xs.min()), y0=int(yy + ys.min()),
            x1=int(xx + xs.max()) + 1, y1=int(yy + ys.max()) + 1,
            ink=int(len(xs)), column=colno, page=page,
            kind="figure", text="[图示/非文字区域]", score=0.0,
        ))
    # merge nearby figure regions on the full page (no column boundary)
    gap = int(font * 0.8)
    merged = True
    while merged:
        merged = False
        for i in range(len(figs)):
            for j in range(i + 1, len(figs)):
                a, b = figs[i], figs[j]
                if (a["x0"] - gap <= b["x1"] and b["x0"] - gap <= a["x1"] and
                        a["y0"] - gap <= b["y1"] and b["y0"] - gap <= a["y1"]):
                    a["x0"] = min(a["x0"], b["x0"])
                    a["y0"] = min(a["y0"], b["y0"])
                    a["x1"] = max(a["x1"], b["x1"])
                    a["y1"] = max(a["y1"], b["y1"])
                    a["ink"] += b["ink"]
                    figs.pop(j)
                    merged = True
                    break
            if merged:
                break
    blocks = lines + figs
    for b in blocks:
        b["_font"] = font
    return blocks


def build_candidates_no_columns(work: Path, input_dir: Path, images: list[str], task_id: int = 1):
    """Build whole-page candidates (no column split), then apply pseudo-figure filter."""
    bc = _load(SCRIPTS / "A1-11/build_candidates.py", f"wf_bc_{work.name}")
    bc.line_merge = _identity_lines
    bcs = _load(SCRIPTS / "A1-23/build_candidates_snap.py", f"wf_bcs_{work.name}")
    v6 = _load(SCRIPTS / "A1-06/split_images_v6.py", f"wf_v6_{work.name}")
    cf = _load(A64 / "candidate_filter.py", f"wf_cf_{work.name}")

    tdir = work / "candidates" / f"t{task_id}"
    tdir.mkdir(parents=True, exist_ok=True)
    ocr_dir = work / "ocr_qwen35"

    blocks = []
    furniture = []
    for pi, name in enumerate(images, 1):
        im = Image.open(input_dir / name).convert("RGB")
        ocr_doc = json.loads((ocr_dir / f"t{task_id}_p{pi}_loc.json").read_text(encoding="utf8"))
        qlines = []
        for ln in ocr_doc.get("lines", []):
            x0, y0, x1, y1 = ln["bbox_px"]
            if x1 - x0 < 2 or y1 - y0 < 2:
                continue
            qlines.append(dict(x0=x0, y0=y0, x1=x1, y1=y1, text=ln["text"]))
        hs = sorted(y1 - y0 for q in qlines if len(q.get("text", "").strip()) > 2)
        font = int(np.median(hs)) if hs else 28
        page_blocks = _build_page_blocks_no_columns(bc, bcs, v6, im, qlines, font, pi)
        page_blocks, _sf_stats, dropped = bcs.split_absorb_furniture(im, page_blocks)
        for r in dropped:
            furniture.append(dict(page=pi, bbox=[int(r[0]), int(r[1]), int(r[2]), int(r[3])]))
        page_blocks.sort(key=lambda b: (b["y0"], b["x0"]))
        for b in page_blocks:
            b["id"] = f"B{len(blocks) + 1}"
            blocks.append(b)
        bcs.snap_blocks_to_ink(im, page_blocks)
        for b in page_blocks:
            b.pop("_font", None)

    for pi, name in enumerate(images, 1):
        im = Image.open(input_dir / name).convert("RGB")
        bc.annotate(im, [b for b in blocks if b["page"] == pi], tdir / f"page{pi}_annot.jpg")

    raw_doc = dict(task=task_id, images=list(images), blocks=blocks, furniture=furniture,
                   source_engine="qwen3.5-ocr", mode="direct_blocks_no_columns",
                   line_merge=False, residual_attach=False, column_split=False)
    (tdir / "blocks_raw.json").write_text(json.dumps(raw_doc, ensure_ascii=False, indent=2), encoding="utf8")
    raw_count = len(blocks)

    filtered_doc, dropped_pseudo = cf.filter_blocks_doc(raw_doc, input_dir, images)
    (tdir / "blocks.json").write_text(json.dumps(filtered_doc, ensure_ascii=False, indent=2), encoding="utf8")
    return filtered_doc, dropped_pseudo, raw_count


def build_prompt_no_columns(prompt_file: Path, schema_file: Path, blocks: list[dict], images: list[str]) -> str:
    """A1-67 whole-page grouping prompt: no column number in the candidate table."""
    schema_text = json.dumps(json.loads(Path(schema_file).read_text(encoding="utf8")),
                             ensure_ascii=False, separators=(",", ":"))
    text = Path(prompt_file).read_text(encoding="utf8")
    text = text.replace("ID、页码与栏序号、像素坐标、类型、OCR 文本",
                        "ID、页码、像素坐标、类型、OCR 文本")
    lines = []
    for b in blocks:
        txt = re.sub(r"\s+", " ", b.get("text", "")).strip()
        if len(txt) > 90:
            txt = txt[:88] + "…"
        kind = "图(请查看图中内容)" if b["kind"] == "figure" else "文"
        lines.append(f"{b['id']} | p{b['page']} | {kind} | [{b['x0']},{b['y0']},{b['x1']},{b['y1']}] | {txt}")
    return (text.replace("{{N}}", str(len(images)))
                .replace("{{SCHEMA}}", schema_text)
                .replace("{{TABLE}}", "\n".join(lines)))


# ---------------------------------------------------------------------------
# Stage 4: A1-67 spatial fragments + VLM clean (no column key)
# ---------------------------------------------------------------------------

def _cluster_blocks(bs, font, W):
    n = len(bs)
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for i in range(n):
        a = bs[i]
        for j in range(i + 1, n):
            b = bs[j]
            xgap = max(0, max(a["x0"] - b["x1"], b["x0"] - a["x1"]))
            ygap = max(0, max(a["y0"] - b["y1"], b["y0"] - a["y1"]))
            xov = min(a["x1"], b["x1"]) - max(a["x0"], b["x0"])
            yov = min(a["y1"], b["y1"]) - max(a["y0"], b["y0"])
            ha, hb = a["y1"] - a["y0"], b["y1"] - b["y0"]
            same_row = yov >= 0.35 * min(ha, hb) and xgap <= 0.45 * W
            near_lines = xov > 0 and ygap <= max(60, 2.2 * font)
            near_vert = ygap <= max(60, 2.2 * font) and xgap <= 0.25 * W
            near_side = ygap <= max(40, 1.5 * font) and xgap <= max(120, 4.0 * font)
            if same_row or near_lines or near_vert or near_side:
                union(i, j)
    groups = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(bs[i])
    return list(groups.values())


def _make_fragments(selected_blocks, pages, pe, page_number_ids):
    frags = []
    for pi in sorted({b["page"] for b in selected_blocks}):
        bs = [b for b in selected_blocks if b["page"] == pi]
        ctx = pages[pi]
        comps = _cluster_blocks(bs, ctx.font, ctx.W)
        comps.sort(key=lambda c: (min(b["x0"] for b in c), min(b["y0"] for b in c)))
        for comp in comps:
            U = [min(b["x0"] for b in comp), min(b["y0"] for b in comp),
                 max(b["x1"] for b in comp), max(b["y1"] for b in comp)]
            orig = [max(0, U[0] - pe.PAD[0]), max(0, U[1] - pe.PAD[1]),
                    min(ctx.W, U[2] + pe.PAD[2]), min(ctx.H, U[3] + pe.PAD[3])]
            ex = max(pe.EXP_X_MIN, int(round(pe.EXP_X_RATIO * ctx.font)))
            ey = max(pe.EXP_Y_MIN, int(round(pe.EXP_Y_RATIO * ctx.font)))
            frag = [int(v) for v in pe.expand_bbox(orig, ex, ey, ctx.W, ctx.H)]
            frags.append(dict(page=pi, column=1, bbox=frag,
                              members=[b["id"] for b in comp]))
    return frags


def run_clean_no_columns(work: Path, input_dir: Path, images: list[str], task_id: int = 1,
                         workers: int = 4, key: str | None = None, group_mod=None):
    """A1-67 stage_clean, writing work/clean/predictions.json and work/clean/vlm/*.json."""
    pe = _load(A64 / "postprocess_expand.py", f"wf_pe_{work.name}")
    cc = _load(A64 / "crop_compose.py", f"wf_cc_{work.name}")
    rc = _load(A64 / "run_clean.py", f"wf_rc_{work.name}")

    group_dir = work / "group_think"
    clean_dir = work / "clean"
    rule_dir = work / "rule_post"
    pred_doc = json.loads((group_dir / "predictions.json").read_text(encoding="utf8"))
    task = next((t for t in pred_doc.get("tasks", []) if t.get("task") == task_id), None)
    if task is None:
        raise RuntimeError("分组结果中未找到任务")
    grouping = task["grouping"]

    blocks_doc = json.loads((work / "candidates" / f"t{task_id}" / "blocks.json").read_text(encoding="utf8"))
    blocks = blocks_doc.get("blocks") or []
    by_id = {b["id"]: b for b in blocks}
    furniture = blocks_doc.get("furniture", [])
    pages, page_number_ids, base_imgs = pe.prepare_task_pages(images, blocks, furniture, input_dir)

    clean_dir.mkdir(parents=True, exist_ok=True)
    (clean_dir / "crops/predicted").mkdir(parents=True, exist_ok=True)
    (clean_dir / "vlm").mkdir(parents=True, exist_ok=True)
    rule_dir.mkdir(parents=True, exist_ok=True)
    (rule_dir / "crops/predicted").mkdir(parents=True, exist_ok=True)

    if group_mod is None:
        group_mod = _load(A64 / "run_grouping_v32.py", f"wf_rg_{work.name}")
    if key is None:
        key = os.environ.get("DEEPSEEK_API_KEY", "").strip()

    jobs = []
    states = []
    qs_out = []
    for qi, g in enumerate(grouping.get("questions", []), 1):
        num = g["number"]
        ids = [bid for bid in g.get("block_ids", []) if bid in by_id and bid not in page_number_ids]
        kept = set(ids)
        selected = [by_id[bid] for bid in ids if bid in by_id]
        frags_meta = _make_fragments(selected, pages, pe, page_number_ids)
        frags = [dict(page=f["page"], column=f["column"], bbox=f["bbox"]) for f in frags_meta]
        used_pages = sorted({f["page"] for f in frags})
        q_pages = {pi: pages[pi].img.copy() for pi in used_pages}
        pages_im = [Image.fromarray(q_pages.get(pi, base_imgs[pi])).convert("RGB")
                    for pi in range(1, len(images) + 1)]
        rule_canvas = cc.compose_fragments(pages_im, frags)
        rule_rel = f"crops/predicted/t{task_id}-multi-{qi:02d}.png"
        rule_canvas.save(rule_dir / rule_rel)

        cands = []
        for b in blocks:
            if b["id"] in page_number_ids:
                continue
            for f in frags:
                fb = f["bbox"]
                if b["page"] == f["page"] and not (b["x1"] <= fb[0] or b["x0"] >= fb[2] or
                                                    b["y1"] <= fb[1] or b["y0"] >= fb[3]):
                    cands.append(b)
                    break
        cands.sort(key=lambda z: (z["page"], z["y0"], z["x0"]))
        extras = [b for b in cands if b["id"] not in kept]
        survivors = [b["id"] for b in extras if rc.has_ink_in_block(q_pages[b["page"]], b, frags, b["page"])]
        owned_visible = [b["id"] for b in cands if b["id"] in kept and
                         rc.has_ink_in_block(q_pages[b["page"]], b, frags, b["page"])]
        vis_ids = list(dict.fromkeys(owned_visible + survivors))
        oi = 0
        for prev in grouping.get("questions", [])[:qi - 1]:
            if prev.get("number") == num:
                oi += 1
        cid = f"T{task_id}-Q{num}-{oi}"
        rec = dict(case_id=cid, task=task_id, number=num, occurrence=oi, id=qi,
                   fragments=frags, frag_members=[f["members"] for f in frags_meta],
                   owned=sorted(kept), owned_visible=owned_visible,
                   extras=[b["id"] for b in extras], extras_surviving=survivors,
                   called=False, removed=[], checks=None, rule_image=rule_rel)
        lines = []
        for bid in vis_ids:
            b = by_id[bid]
            txt = re.sub(r"\s+", " ", b.get("text", "")).strip()
            kind = "图/公式残片(figure)" if b["kind"] == "figure" else "文字"
            lines.append(f"- {b['id']} | p{b['page']} | {kind} | bbox(原页)=[{b['x0']},{b['y0']},{b['x1']},{b['y1']}] | 内容: {txt or '（无OCR文字，需从图中读取实际像素内容）'}")
        prompt = rc.PROMPT.format(num=num, lines="\n".join(lines)) if lines else ""
        if vis_ids:
            rec["called"] = True
            jobs.append(dict(rec=rec, prompt=prompt, image=rule_dir / rule_rel))
        states.append(dict(q=dict(id=qi, number=num, fragments=frags), rec=rec,
                           frags=frags, kept=kept, used_pages=used_pages,
                           rule_pages={pi: q_pages[pi] for pi in used_pages},
                           frag_members=[f["members"] for f in frags_meta]))

    def run_job(job):
        rec = job["rec"]
        obj, cont, res, err, attempts = rc.clean_call_with_retries(group_mod, job["prompt"], job["image"], key)
        if obj is None:
            removed = set()
        else:
            removed = {x for x in obj.get("remove_block_ids", []) if isinstance(x, str) and x in by_id}
        rec.update(removed=sorted(removed), checks=(obj or {}).get("checks"),
                   summary=(obj or {}).get("summary"), prompt=job["prompt"],
                   response=res, content=cont, error=err, retry_log=attempts)
        return rec

    if jobs:
        with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
            futs = [ex.submit(run_job, j) for j in jobs]
            for f in as_completed(futs):
                f.result()

    for st in states:
        q = st["q"]
        rec = st["rec"]
        frags = st["frags"]
        removed = set(rec.get("removed", []))
        cleaned_pages = {pi: arr.copy() for pi, arr in st["rule_pages"].items()}
        if removed:
            kept_eff = st["kept"] - removed
            for f in frags:
                pi = f["page"]
                ctx = pages[pi]
                lab, stats, owners = ctx.owners()
                kept_boxes = [[by_id[k]["x0"], by_id[k]["y0"], by_id[k]["x1"], by_id[k]["y1"]]
                              for k in kept_eff if k in by_id and by_id[k]["page"] == pi]
                removed_boxes = [by_id[k] for k in removed
                                 if k in by_id and by_id[k]["page"] == pi]
                rem_comps = []
                for comp_id, ow in owners.items():
                    if ow in removed:
                        x, y, w, h, _a = [int(v) for v in stats[comp_id]]
                        cb = [x, y, x + w, y + h]
                        if not pe._intersects_frag(cb, [f["bbox"]]):
                            continue
                        if pe._tiny_component_near_kept(ctx, cb, kept_boxes):
                            continue
                        rem_comps.append(comp_id)
                # OCR can miss one glyph of a removed neighbour line (e.g. one answer
                # bracket while its partner is a removed figure block).  Erase tiny
                # unowned components sitting on a removed neighbour's y-band, but
                # keep anything protected near/inside kept blocks.
                for comp_id, ow in owners.items():
                    if ow is not None:
                        continue
                    x, y, w, h, _a = [int(v) for v in stats[comp_id]]
                    cb = [x, y, x + w, y + h]
                    if not pe._intersects_frag(cb, [f["bbox"]]):
                        continue
                    if w > 0.8 * ctx.font or h > 1.2 * ctx.font:
                        continue
                    if any(cb[0] < kb[2] and cb[2] > kb[0] and cb[1] < kb[3] and cb[3] > kb[1]
                           for kb in kept_boxes):
                        continue
                    if pe._tiny_component_near_kept(ctx, cb, kept_boxes):
                        continue
                    if not any(cb[1] < rb["y1"] + 1 and cb[3] > rb["y0"] - 1
                               for rb in removed_boxes):
                        continue
                    rem_comps.append(comp_id)
                if rem_comps:
                    raw_bad = np.isin(lab, rem_comps)
                    bad_mask = cv2.dilate(raw_bad.astype(np.uint8),
                                          cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))).astype(bool)
                    bad_mask &= ~((ctx.ink > 0) & ~raw_bad)
                    bad_mask &= pe.frag_range_mask([f["bbox"]], ctx.H, ctx.W)
                    cleaned_pages[pi][bad_mask] = 255
                # Removed neighbour text on a disjoint y-band: clear the whole band
                # inside this fragment as well, including light anti-aliased ink
                # not covered by dark connected components.
                for rb in removed_boxes:
                    if rb.get("kind") != "text":
                        continue
                    by0, by1 = rb["y0"] - 2, rb["y1"] + 2
                    if any(kb[1] < by1 and kb[3] > by0 for kb in kept_boxes):
                        continue
                    yr0, yr1 = max(f["bbox"][1], by0), min(f["bbox"][3], by1)
                    if yr1 <= yr0:
                        continue
                    band_mask = pe.frag_range_mask(
                        [[f["bbox"][0], yr0, f["bbox"][2], yr1]], ctx.H, ctx.W)
                    for kb in kept_boxes:
                        band_mask[max(0, kb[1] - 2):kb[3] + 2,
                                  max(0, kb[0] - 2):kb[2] + 2] = False
                    cleaned_pages[pi][band_mask] = 255
        pages_im = [Image.fromarray(cleaned_pages[pi]).convert("RGB") if pi in cleaned_pages
                    else Image.fromarray(base_imgs[pi]).convert("RGB")
                    for pi in range(1, len(images) + 1)]
        final = cc.compose_fragments(pages_im, frags)
        out_rel = f"crops/predicted/t{task_id}-multi-{q['id']:02d}.png"
        final.save(clean_dir / out_rel)
        q2 = dict(id=q["id"], number=q["number"], fragments=frags, full_image=out_rel,
                  vlm_clean_called=rec["called"], removed=rec["removed"],
                  rule_image=rec["rule_image"])
        qs_out.append(q2)
        rec["fragments_meta"] = [dict(f, members=m) for f, m in zip(frags, st["frag_members"])]
        (clean_dir / "vlm" / f"{rec['case_id']}.json").write_text(
            json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf8")

    out = dict(experiment="service_sync",
               variant="a1_67_no_columns_plus_a1_68_dup_clean",
               source_group=str(group_dir / "predictions.json"),
               tasks=[dict(task=task_id, images=list(images), questions=qs_out, grouping=grouping)])
    (clean_dir / "predictions.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf8")
    return out


# ---------------------------------------------------------------------------
# Stage 5: A1-68 conservative global duplicate-ink cleanup (no reference labels)
# ---------------------------------------------------------------------------

def _placements_for_frags(frags, pad=12, gap=12):
    frags = [dict(page=int(f["page"]), bbox=[int(round(v)) for v in f["bbox"]]) for f in frags]
    by = {}
    for f in frags:
        by.setdefault(f["page"], []).append(f)

    def ov(a0, a1, b0, b1):
        return min(a1, b1) - max(a0, b0) > 0

    panels = []
    for page in sorted(by):
        fs = by[page]
        n = len(fs)
        par = list(range(n))

        def find(i):
            while par[i] != i:
                par[i] = par[par[i]]
                i = par[i]
            return i

        for i in range(n):
            for j in range(i + 1, n):
                a = fs[i]["bbox"]
                b = fs[j]["bbox"]
                if ov(a[0], a[2], b[0], b[2]) or ov(a[1], a[3], b[1], b[3]):
                    ri, rj = find(i), find(j)
                    if ri != rj:
                        par[rj] = ri
        gs = {}
        for i in range(n):
            gs.setdefault(find(i), []).append(fs[i])
        for g in gs.values():
            panels.append(dict(page=page, frags=g, x0=min(f["bbox"][0] for f in g),
                               y0=min(f["bbox"][1] for f in g), x1=max(f["bbox"][2] for f in g),
                               y1=max(f["bbox"][3] for f in g)))
    panels.sort(key=lambda p: (p["page"], p["x0"], p["y0"]))
    pls = []
    cy = 0
    mx = 0
    for i, p in enumerate(panels):
        if i > 0:
            cy += gap
        mx = max(mx, p["x1"] - p["x0"])
        for f in p["frags"]:
            x0, y0, x1, y1 = f["bbox"]
            pls.append((p["page"], x0, y0, x1, y1, pad + x0 - p["x0"], pad + cy + y0 - p["y0"]))
        cy += p["y1"] - p["y0"]
    return pls, (mx + 2 * pad, cy + 2 * pad)


def _bbox_mask(blocks, shape, page):
    H, W = shape
    m = np.zeros((H, W), bool)
    for b in blocks:
        if b["page"] != page:
            continue
        x0, y0, x1, y1 = int(b["x0"]), int(b["y0"]), int(b["x1"]), int(b["y1"])
        m[max(0, y0):min(H, y1), max(0, x0):min(W, x1)] = True
    return m


def apply_global_duplicate_cleanup(work: Path, input_dir: Path, images: list[str], task_id: int = 1):
    """A1-68 global duplicate-ink cleanup over a finished clean run.

    Reads only workspace artifacts (candidates / grouping / clean crops / clean VLM records) and
    original input pages. Writes modified crops to clean/crops/predicted_dup and updates
    clean/predictions.json only for questions whose delivered crop changed.
    """
    clean_dir = work / "clean"
    pred_path = clean_dir / "predictions.json"
    pred = json.loads(pred_path.read_text(encoding="utf8"))
    t = next((x for x in pred.get("tasks", []) if x.get("task") == task_id), None)
    if t is None:
        raise RuntimeError("clean 结果中未找到任务")
    imgs = list(images)

    blocks_doc = json.loads((work / "candidates" / f"t{task_id}" / "blocks.json").read_text(encoding="utf8"))
    blocks = blocks_doc.get("blocks") or []
    by = {b["id"]: b for b in blocks}
    grp = json.loads((work / "group_think/predictions.json").read_text(encoding="utf8"))
    gtasks = [x for x in grp.get("tasks", []) if x.get("task") == task_id]
    gt = gtasks[0]["grouping"]["questions"] if gtasks else []

    recs = {}
    for p in (clean_dir / "vlm").glob(f"T{task_id}-Q*-*.json"):
        r = json.loads(p.read_text(encoding="utf8"))
        recs[(str(r["number"]), r.get("occurrence", 0))] = r

    cnt = {}
    items = []
    for qi, q in enumerate(t.get("questions", []), 1):
        n = str(q["number"])
        occ = cnt.get(n, 0)
        cnt[n] = occ + 1
        g = gt[qi - 1] if qi - 1 < len(gt) and str(gt[qi - 1].get("number")) == n else None
        items.append(dict(q=q, qi=qi, num=n, occ=occ, rec=recs.get((n, occ)), g=g))

    pages = {pi: np.array(Image.open(input_dir / fn).convert("L")) for pi, fn in enumerate(imgs, 1)}
    M = {}
    placements = {}
    for it in items:
        q = it["q"]
        pls, size = _placements_for_frags(q["fragments"])
        placements[q["id"]] = (pls, size)
        im = np.array(Image.open(clean_dir / q["full_image"]).convert("L"))
        if im.shape != (size[1], size[0]):
            raise RuntimeError(f"clean crop 尺寸不匹配 Q{q['num']}: {im.shape} != {size}")
        dark = im < 170
        for pi in pages:
            # Pages in one task may have different pixel sizes; keep one mask per page shape.
            M[(q["id"], pi)] = np.zeros(pages[pi].shape, bool)
        for page, x0, y0, x1, y1, cx, cy in pls:
            sub = dark[cy:cy + (y1 - y0), cx:cx + (x1 - x0)]
            M[(q["id"], page)][y0:y1, x0:x1] |= sub

    qids = [it["q"]["id"] for it in items]
    it_by_id = {it["q"]["id"]: it for it in items}
    decisions = []
    erase_candidates = []
    for pi, gray in pages.items():
        ink = gray < 170
        H, W = ink.shape
        _nlab, lab, stats, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), 8)
        comp_vis = {}
        for qid in qids:
            m = M.get((qid, pi))
            if m is None or not m.any():
                continue
            ids, cnts = np.unique(lab[m], return_counts=True)
            for cid, c in zip(ids, cnts):
                if cid == 0:
                    continue
                comp_vis.setdefault(int(cid), {})[qid] = int(c)
        for cid, vis in comp_vis.items():
            if len(vis) < 2:
                continue
            area = int(stats[cid, 4])
            x, y, w, h = [int(v) for v in stats[cid, :4]]
            C = (lab == cid)
            cover = {}
            for it in items:
                qid = it["q"]["id"]
                g = it["g"]
                gids = set(g.get("block_ids", [])) if g else set()
                gb = [by[x] for x in gids if x in by and by[x]["page"] == pi]
                cover[qid] = float((_bbox_mask(gb, (H, W), pi) & C).sum()) / max(1, area)
            winners = [qid for qid, c in cover.items() if c >= 0.90]
            rec = dict(task=task_id, page=pi, cid=cid, area=area, bbox=[x, y, x + w, y + h],
                       visible={str(qid): c for qid, c in vis.items()},
                       cover={str(qid): round(c, 3) for qid, c in cover.items()})
            reason = None
            action = "keep"
            owner = None
            dup = None
            if len(vis) != 2:
                reason = "not_pair"
            elif len(winners) != 1:
                reason = "no_unique_owner"
            elif any(c > 0.10 for qid, c in cover.items() if qid != winners[0]):
                reason = "cover_conflict"
            else:
                A = winners[0]
                B = next(qid for qid in vis if qid != A)
                owner, dup = A, B
                a_full = vis.get(A, 0) >= 0.98 * area
                b_subset = int((C & M[(B, pi)] & ~M[(A, pi)]).sum()) == 0
                recA = it_by_id[A]["rec"] or {}
                recB = it_by_id[B]["rec"] or {}
                ownA = set(recA.get("owned", []) or []) | set(recA.get("owned_visible", []) or [])
                remA = set(recA.get("removed", []) or [])
                ownB = set(recB.get("owned", []) or []) | set(recB.get("owned_visible", []) or [])
                remB = set(recB.get("removed", []) or [])
                extB = set(recB.get("extras_surviving", []) or [])
                ownA_blocks = [by[bid] for bid in (ownA - remA) if bid in by and by[bid]["page"] == pi]
                a_block_hit = int((_bbox_mask(ownA_blocks, (H, W), pi) & C).sum())
                ownB_blocks = [by[bid] for bid in ownB if bid in by and by[bid]["page"] == pi]
                b_own_hit = int((_bbox_mask(ownB_blocks, (H, W), pi) & C).sum())
                ev_blocks = [by[bid] for bid in (extB | remB) if bid in by and by[bid]["page"] == pi]
                ev_hit = int((_bbox_mask(ev_blocks, (H, W), pi) & C).sum())
                rec.update(owner=int(A), duplicate_in=int(B), a_full=a_full, b_subset=b_subset,
                           a_block_hit=a_block_hit, b_own_hit=b_own_hit, ev_hit=ev_hit)
                if not a_full:
                    reason = "owner_not_full"
                elif not b_subset:
                    reason = "dup_not_subset"
                elif a_block_hit <= 0:
                    reason = "owner_block_not_visible"
                elif b_own_hit > 0:
                    reason = "dup_in_owned"
                elif len(it_by_id[B]["q"]["fragments"]) > 1:
                    reason = "dup_multi_fragment_review"
                elif ev_hit <= 0:
                    reason = "no_clean_evidence"
                else:
                    action = "erase_duplicate"
                    linked = []
                    for bid in (extB | remB):
                        b = by.get(bid)
                        if b is not None and b["page"] == pi and (_bbox_mask([b], (H, W), pi) & C).any():
                            linked.append(b)
                    if linked:
                        ev_region = np.zeros((H, W), bool)
                        for b in linked:
                            bx0 = max(0, int(b["x0"]) - 4)
                            by0 = max(0, int(b["y0"]) - 4)
                            bx1 = min(W, int(b["x1"]) + 4)
                            by1 = min(H, int(b["y1"]) + 4)
                            ev_region[by0:by1, bx0:bx1] = True
                        gB = it_by_id[B]["g"]
                        protect_ids = (set(recB.get("owned", []) or []) |
                                       set(recB.get("owned_visible", []) or []) |
                                       set((gB or {}).get("block_ids", []) or []))
                        protect = _bbox_mask([by[bid] for bid in protect_ids if bid in by and by[bid]["page"] == pi],
                                             (H, W), pi)
                        erase_mask = ev_region & (gray < 250) & ~protect
                        rec["linked_blocks"] = [b["id"] for b in linked]
                        rec["protected_blocks"] = sorted(protect_ids)
                    else:
                        light = gray < 250
                        _nlab2, lab2, _, _ = cv2.connectedComponentsWithStats(light.astype(np.uint8), 8)
                        lids = np.unique(lab2[C])
                        lids = lids[lids != 0]
                        erase_mask = np.isin(lab2, lids)
                    erase_candidates.append((len(decisions), B, pi, erase_mask.copy()))
            rec["action"] = action
            rec["reason"] = reason or "ok"
            decisions.append(rec)

        # Protect multi-question duplicate clusters (same rule as A1-68: >=3 questions -> review).
    adj = {}
    for d in decisions:
        if d["action"] == "erase_duplicate":
            A, B = int(d["owner"]), int(d["duplicate_in"])
            adj.setdefault(A, set()).add(B)
            adj.setdefault(B, set()).add(A)
    seen = set()
    big_cluster = set()
    for node in list(adj):
        if node in seen:
            continue
        stack = [node]
        comp = set()
        while stack:
            u = stack.pop()
            if u in comp:
                continue
            comp.add(u)
            seen.add(u)
            stack.extend(adj.get(u, ()))
        if len(comp) > 2:
            big_cluster |= comp
    if big_cluster:
        for d in decisions:
            if d["action"] == "erase_duplicate" and (int(d["owner"]) in big_cluster or int(d["duplicate_in"]) in big_cluster):
                d["action"] = "review"
                d["reason"] = "multi_pair_cluster"

    # Build final erase masks only from decisions still approved after protection.
    erase_page = {qid: {} for qid in qids}
    for idx, B, pi, mask in erase_candidates:
        if decisions[idx]["action"] == "erase_duplicate":
            erase_page[B][pi] = erase_page[B].get(pi, np.zeros(mask.shape, bool)) | mask

    # Apply erases to copies of clean crop PNGs.
    dup_dir = clean_dir / "crops" / "predicted_dup"
    dup_dir.mkdir(parents=True, exist_ok=True)
    changed_questions = []
    changed_pixels = 0
    for it in items:
        q = it["q"]
        qid = q["id"]
        pls, _size = placements[q["id"]]
        im = Image.open(clean_dir / q["full_image"]).convert("RGB")
        arr = np.array(im)
        if erase_page.get(qid):
            for page, x0, y0, x1, y1, cx, cy in pls:
                em = erase_page[qid].get(page)
                if em is None:
                    continue
                sub = em[y0:y1, x0:x1]
                if sub.any():
                    yy, xx = np.where(sub)
                    ys_c = cy + yy
                    xs_c = cx + xx
                    arr[ys_c, xs_c] = 255
                    changed_pixels += int(sub.sum())
            out_rel = f"crops/predicted_dup/{Path(q['full_image']).name}"
            Image.fromarray(arr).save(clean_dir / out_rel)
            q["full_image"] = out_rel
            changed_questions.append(str(q["number"]))

    # Persist decisions and updated clean predictions (pre-dup copy kept for audit).
    (clean_dir / "dup_check").mkdir(parents=True, exist_ok=True)
    (clean_dir / "dup_check" / "decisions.json").write_text(
        json.dumps(decisions, ensure_ascii=False, indent=2), encoding="utf8")
    pre = clean_dir / "predictions.pre_dup.json"
    if not pre.exists():
        pre.write_text(pred_path.read_text(encoding="utf8"), encoding="utf8")
    pred_path.write_text(json.dumps(pred, ensure_ascii=False, indent=2), encoding="utf8")
    return dict(
        decisions=len(decisions),
        erase=sum(1 for d in decisions if d.get("action") == "erase_duplicate"),
        review=sum(1 for d in decisions if d.get("action") == "review"),
        changed_questions=changed_questions,
        changed_pixels=changed_pixels,
    )