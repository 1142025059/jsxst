#!/usr/bin/env python3
"""Run VLM-as-judge (prompt_judge_v2) only on cases that fail strict mask eval.

Evaluates both:
  - initial stage (raw_vlm_initial_pages.json, before visual reflection)
  - final stage (service detail questions, after visual reflection)
"""
from __future__ import annotations

import base64
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "service"))
import app.strategies.agent as ag  # noqa: E402
from app.files import crop_image_from_pages  # noqa: E402

BASE = ROOT / "results/service_agent_eval_t1_t10"
RAW = BASE / "question_vs_boilerplate_t1_t10_raw.json"
INIT_EVAL = BASE / "question_vs_boilerplate_t1_t10_initial_eval.json"
FINAL_EVAL = BASE / "question_vs_boilerplate_t1_t10_eval.json"
OUT = BASE / "question_vs_boilerplate_t1_t10_judge"
EVID = OUT / "evidence"
PROMPT = ROOT / "scripts/A1-26/prompt_judge_v2.txt"
REF_DIR = ROOT / "data/A1-36/regression49"
INK = 170


def clip(b, W, H):
    x0, y0, x1, y1 = [int(round(v)) for v in b]
    return max(0, x0), max(0, y0), min(W, x1), min(H, y1)


def ref_to_a4(b, W0, H0):
    W, H = ag.A4_PAGE_WIDTH, ag.A4_PAGE_HEIGHT
    s = min(W / W0, H / H0)
    nw, nh = max(1, int(round(W0 * s))), max(1, int(round(H0 * s)))
    ox, oy = (W - nw) // 2, (H - nh) // 2
    return [ox + b[0] * s, oy + b[1] * s, ox + b[2] * s, oy + b[3] * s]


def frag_mask_rects(f, W, H):
    rects = f.get("mask_rects") or []
    if not rects and f.get("mask_rects_norm"):
        rects = [[r[0] * W, r[1] * H, r[2] * W, r[3] * H] for r in f["mask_rects_norm"]]
    if not rects:
        rects = [f.get("bbox_px") or f.get("bbox")]
    out = []
    for r in rects or []:
        if r and len(r) == 4:
            x0, y0, x1, y1 = clip(r, W, H)
            if x1 > x0 and y1 > y0:
                out.append([x0, y0, x1, y1])
    return out


def grouped(items, key):
    from collections import defaultdict
    out, counts = {}, defaultdict(int)
    for q in items:
        n = str(q[key])
        out[(n, counts[n])] = q
        counts[n] += 1
    return out


def initial_questions_for_task(rec, tmp_dir):
    d = rec["detail"]
    run_id = int(d["id"])
    work = ROOT / f"service/data/runs/run_{run_id}/agent"
    init_pages = json.loads((work / "raw_vlm_initial_pages.json").read_text(encoding="utf8"))
    pages = sorted((work / "pages").glob("page*.jpg"))
    preps = {}
    for pp in pages:
        pn = int(pp.stem.replace("page", ""))
        preps[pn] = ag._prepare_page(pp, pn, tmp_dir / f"run{run_id}_page{pn:04d}_bands.jpg")
    all_blocks = [{"page": pn, "blocks": (init_pages.get(str(pn)) or {}).get("blocks") or []}
                  for pn in sorted(preps)]
    qraw, _ = ag._apply_blocks(all_blocks, preps)
    return ag._normalize_questions(qraw, preps)


def find_q(qs, qno):
    for q in qs:
        if str(q.get("question_no")) == str(qno):
            return q
    return None


def render_case(stage, task_no, task_id, run_id, page_no, question_no, ref_q, pred_q, ref_pages, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    # A4 reference page.
    ref_img = ref_pages[page_no].convert("RGB")
    W, H = ref_img.size
    ref_rects = []
    for f in ref_q["fragments"]:
        if int(f.get("page") or 0) != page_no:
            continue
        x0, y0, x1, y1 = ref_to_a4(f["bbox"], f["_W0"], f["_H0"]) if "_W0" in f else ref_to_a4(f["bbox"], f["_w0"], f["_h0"])
        ref_rects.append([x0, y0, x1, y1])
    # Crop reference (stack if multiple pages; these cases are single page).
    parts = []
    for f in ref_q["fragments"]:
        fn = f["file"]
        with Image.open(REF_DIR / "input" / fn) as im0:
            pn = int(f["page"])
            # use already normalized cache image for page consistency
        if pn != page_no:
            continue
        bb = ref_to_a4(f["bbox"], f["_w0"], f["_h0"])
        x0, y0, x1, y1 = clip(bb, W, H)
        parts.append(ref_img.crop((x0, y0, x1, y1)))
    gap = 12
    rw = max(p.width for p in parts)
    rh = sum(p.height for p in parts) + gap * (len(parts) - 1)
    ref_crop = Image.new("RGB", (rw, rh), "white")
    yy = 0
    for p in parts:
        ref_crop.paste(p, (0, yy))
        yy += p.height + gap
    ref_crop.save(out_dir / "1_ref.jpg", "JPEG", quality=92)

    # Predicted crop: use the actual normalized page image from the run.
    run_page = ROOT / f"service/data/runs/run_{run_id}/agent/pages/page{page_no:04d}.jpg"
    frags = []
    for f in pred_q.get("fragments") or []:
        if int(f.get("page") or 0) != page_no:
            continue
        frags.append({
            "page": page_no,
            "bbox_px": [float(v) for v in (f.get("bbox_px") or f.get("bbox"))],
            "bbox_norm": f.get("bbox_norm"),
            "mask_rects": f.get("mask_rects") or [],
            "mask_rects_norm": f.get("mask_rects_norm") or [],
        })
    crop_image_from_pages({page_no: run_page}, frags, out_dir / "2_pred.jpg")

    # Pred mask rectangles in A4 coordinates.
    pred_rects = []
    for f in frags:
        pred_rects.extend(frag_mask_rects(f, W, H))
    pred_bboxes = [f["bbox_px"] for f in frags]

    # Difference mask (strict ink criterion, same as evaluate_masked.py).
    ink = np.array(ref_img.convert("L")) < INK
    Rb = np.zeros((H, W), bool)
    Pb = np.zeros((H, W), bool)
    for r in ref_rects:
        x0, y0, x1, y1 = clip(r, W, H)
        Rb[y0:y1, x0:x1] = True
    for r in pred_rects:
        x0, y0, x1, y1 = clip(r, W, H)
        Pb[y0:y1, x0:x1] = True
    extra = ink & Pb & ~Rb
    miss = ink & Rb & ~Pb

    # Overview ROI.
    boxes = ref_rects + pred_bboxes
    ux0 = min(b[0] for b in boxes); uy0 = min(b[1] for b in boxes)
    ux1 = max(b[2] for b in boxes); uy1 = max(b[3] for b in boxes)
    pad = 60
    x0 = max(0, int(ux0) - pad); y0 = max(0, int(uy0) - pad)
    x1 = min(W, int(ux1) + pad); y1 = min(H, int(uy1) + pad)
    arr = np.array(ref_img).copy()
    arr[extra] = [255, 0, 255]
    arr[miss] = [0, 255, 255]
    overlay = Image.fromarray(arr).crop((x0, y0, x1, y1)).convert("RGB")
    dr = ImageDraw.Draw(overlay)
    for b in ref_rects:
        bx0, by0, bx1, by1 = [int(round(v)) for v in b]
        dr.rectangle([bx0 - x0, by0 - y0, bx1 - x0, by1 - y0], outline=(0, 180, 0), width=4)
    for b in pred_bboxes:
        bx0, by0, bx1, by1 = [int(round(v)) for v in b]
        dr.rectangle([bx0 - x0, by0 - y0, bx1 - x0, by1 - y0], outline=(220, 30, 30), width=4)
    overlay.save(out_dir / "3_overview.jpg", "JPEG", quality=92)

    # Diff zoom: crop around diff pixels, fall back to ROI center.
    diff = extra | miss
    ys, xs = np.where(diff)
    if len(xs):
        dx0 = max(x0, int(xs.min()) - 30); dx1 = min(x1, int(xs.max()) + 30)
        dy0 = max(y0, int(ys.min()) - 30); dy1 = min(y1, int(ys.max()) + 30)
    else:
        dx0, dy0, dx1, dy1 = x0, y0, x1, y1
    if dx1 - dx0 < 120:
        c = (dx0 + dx1) // 2; dx0 = max(0, c - 60); dx1 = min(W, dx0 + 120)
    if dy1 - dy0 < 120:
        c = (dy0 + dy1) // 2; dy0 = max(0, c - 60); dy1 = min(H, dy0 + 120)
    zoom = Image.fromarray(arr).crop((dx0, dy0, dx1, dy1)).convert("RGB")
    if zoom.width < 600:
        s = 600 / zoom.width
        zoom = zoom.resize((600, max(1, int(round(zoom.height * s)))), Image.Resampling.LANCZOS)
    zoom.save(out_dir / "4_zoom.jpg", "JPEG", quality=92)
    return int(miss.sum()), int(extra.sum()), [page_no, x0, y0, x1, y1]


def main():
    ag.ensure_runtime_env()
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / "judge_results.json").exists():
        raise SystemExit("judge_results.json already exists")
    raw = json.loads(RAW.read_text(encoding="utf8"))
    init_ev = json.loads(INIT_EVAL.read_text(encoding="utf8"))
    final_ev = json.loads(FINAL_EVAL.read_text(encoding="utf8"))
    raw_by_task = {int(r["task_no"]): r for r in raw["runs"]}
    ref_doc = json.loads((REF_DIR / "reference_source.json").read_text(encoding="utf8"))
    refs = {int(t["task"]): t for t in ref_doc["tasks"]}
    task_files = json.loads((REF_DIR / "tasks.json").read_text(encoding="utf8"))
    prompt = PROMPT.read_text(encoding="utf8")

    tmp_prep = OUT / "prep_tmp"
    tmp_prep.mkdir(parents=True, exist_ok=True)

    # Build reference normalized pages per task.
    ref_pages_cache = {}

    def ref_pages(task_no):
        if task_no not in ref_pages_cache:
            pages = {}
            for pn, fn in enumerate(task_files[str(task_no)], 1):
                with Image.open(REF_DIR / "input" / fn) as im0:
                    w0, h0 = im0.size
                    nrm = ag._normalize_a4_page(im0.convert("RGB"))
                pages[pn] = (nrm, w0, h0, fn)
            ref_pages_cache[task_no] = pages
        return ref_pages_cache[task_no]

    # Reconstruct initial questions only for tasks that have initial flags.
    init_needed_tasks = sorted({int(t["task_no"]) for t in init_ev["tasks"] if t["flags"]})
    init_qs = {}
    for tno in init_needed_tasks:
        init_qs[tno] = initial_questions_for_task(raw_by_task[tno], tmp_prep)

    jobs = []

    def enqueue(stage, flags, is_initial):
        for fl in flags:
            tno = int(fl["task_no"]); qno = str(fl["question_no"])
            rec = raw_by_task[tno]; d = rec["detail"]; run_id = int(d["id"]); task_id = int(rec["task_id"])
            if is_initial:
                qs = init_qs[tno]
            else:
                qs = d.get("questions") or []
            pq = find_q(qs, qno)
            if pq is None:
                jobs.append({"stage": stage, "task_no": tno, "task_id": task_id, "run_id": run_id,
                             "question_no": qno, "labels": fl.get("labels"), "miss_px": fl.get("miss_px"),
                             "extra_px": fl.get("extra_px"), "missing_pred": True})
                continue
            ref_task = refs[tno]
            rq = next(x for x in ref_task["questions"] if str(x.get("number")) == qno)
            page_no = int(rq["fragments"][0]["page"])
            rpages = ref_pages(tno)
            ref_img, w0, h0, fn = rpages[page_no]
            rqf = []
            for f in rq["fragments"]:
                if int(f["page"]) == page_no:
                    rqf.append({"page": page_no, "bbox": f["bbox"], "file": fn,
                                "_w0": w0, "_h0": h0, "_W0": w0, "_H0": h0})
            rq_use = {"fragments": rqf}
            # Copy normalized page for render_case.
            ref_pages_map = {page_no: ref_img}
            # normalize pred frags to include bbox_norm etc (initial q already has them; detail q too).
            cid = f"{stage}_T{tno}_Q{qno}"
            ed = EVID / cid
            miss_px, extra_px, roi = render_case(stage, tno, task_id, run_id, page_no, qno,
                                                 rq_use, pq, ref_pages_map, ed)
            jobs.append({"stage": stage, "task_no": tno, "task_id": task_id, "run_id": run_id,
                         "question_no": qno, "labels": fl.get("labels"), "miss_px": miss_px,
                         "extra_px": extra_px, "evidence_dir": str(ed), "case_id": cid})

    enqueue("pre_reflect", init_ev["bad_cases"] if "bad_cases" in init_ev else
            [{"task_no": t["task_no"], **fl} for t in init_ev["tasks"] for fl in t["flags"]], True)
    enqueue("post_reflect", final_ev["bad_cases"], False)

    def judge_job(job):
        if job.get("missing_pred"):
            return {**job, "verdict": "fail", "category": "missing_element", "confidence": "high",
                    "reason": "预测中缺少该题（VLM 分组未输出该题号）", "parse_error": "missing_pred",
                    "seconds": 0.0, "usage": {}}
        ed = Path(job["evidence_dir"])
        imgs = [ed / n for n in ("1_ref.jpg", "2_pred.jpg", "3_overview.jpg", "4_zoom.jpg")]
        content = [{"type": "text", "text": prompt}]
        for p in imgs:
            content.append({"type": "image_url", "image_url": {
                "url": "data:image/jpeg;base64," + base64.b64encode(p.read_bytes()).decode("ascii")}})
        res = ag._call_chat([{"role": "user", "content": content}], max_tokens=700, thinking=False)
        obj = res.get("json") or {}
        return {**job, "verdict": obj.get("verdict"), "category": obj.get("category"),
                "confidence": obj.get("confidence"), "reason": obj.get("reason"),
                "parse_error": None if obj.get("verdict") in ("pass", "fail") else "bad_json",
                "seconds": res.get("seconds"), "usage": res.get("usage") or {}}

    results = []
    with ThreadPoolExecutor(max_workers=5) as ex:
        futs = [ex.submit(judge_job, j) for j in jobs]
        for fut in as_completed(futs):
            results.append(fut.result())
    results.sort(key=lambda r: (r["stage"], r["task_no"], str(r["question_no"])))

    # Summaries.
    def stage_summary(stage, ev_summary):
        rows = [r for r in results if r["stage"] == stage]
        jp = sum(1 for r in rows if r.get("verdict") == "pass")
        jf = sum(1 for r in rows if r.get("verdict") == "fail")
        strict_ok = int(ev_summary["strict_ok"])
        total = int(ev_summary["reference_questions"])
        return {"stage": stage, "strict_ok": strict_ok, "strict_total": total,
                "flagged": len(rows), "judge_pass": jp, "judge_fail": jf,
                "combined_pass": strict_ok + jp, "combined_total": total,
                "combined_pass_rate": round((strict_ok + jp) / total, 4)}

    out = {"mode": "vlm_as_judge_only_on_strict_failures",
           "prompt": str(PROMPT.relative_to(ROOT)),
           "summaries": {
               "pre_reflect": stage_summary("pre_reflect", init_ev["summary"]),
               "post_reflect": stage_summary("post_reflect", final_ev["summary"]),
           },
           "rows": results}
    (OUT / "judge_results.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf8")
    for stage in ("pre_reflect", "post_reflect"):
        print(stage, json.dumps(out["summaries"][stage], ensure_ascii=False))
    for r in results:
        print(r["stage"], f"T{r['task_no']}-Q{r['question_no']}", r.get("labels"),
              "miss", r.get("miss_px"), "extra", r.get("extra_px"), "->",
              r.get("verdict"), r.get("category"), r.get("confidence"), r.get("reason"))


if __name__ == "__main__":
    main()