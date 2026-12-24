#!/usr/bin/env python3
"""Evaluate latest agent_vision runs after task-step A4 page normalization.

No model/DB writes. Reads a4_gap3_once_raw.json and the read-only reference.
"""
from __future__ import annotations
import json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "service"))
from app.strategies.agent import (
    A4_PAGE_WIDTH, A4_PAGE_HEIGHT, _drop_contained_frags, _normalize_a4_page,
)

REF_DIR = ROOT / "data/A1-36/regression49"
OUT_DIR = ROOT / "results/service_agent_eval_t1_t10"
INK, TOL = 170, 30


def grouped(items, key):
    out, counts = {}, defaultdict(int)
    for q in items:
        n = str(q[key]); out[(n, counts[n])] = q; counts[n] += 1
    return out


def clip_box(b, W, H):
    x0, y0, x1, y1 = [int(round(v)) for v in b]
    return max(0, x0), max(0, y0), min(W, x1), min(H, y1)


def ref_box_to_a4(b, W0, H0):
    W, H = A4_PAGE_WIDTH, A4_PAGE_HEIGHT
    scale = min(W / max(1, W0), H / max(1, H0))
    nw = max(1, int(round(W0 * scale)))
    nh = max(1, int(round(H0 * scale)))
    ox, oy = (W - nw) // 2, (H - nh) // 2
    return [ox + b[0] * scale, oy + b[1] * scale, ox + b[2] * scale, oy + b[3] * scale]


def main():
    ref_doc = json.loads((REF_DIR / "reference_source.json").read_text(encoding="utf8"))
    refs = {int(t["task"]): t for t in ref_doc["tasks"]}
    tasks_map = json.loads((REF_DIR / "tasks.json").read_text(encoding="utf8"))
    raw = json.loads((OUT_DIR / "a4_gap3_once_raw.json").read_text(encoding="utf8"))
    raw_by_task = {int(r["task_no"]): r for r in raw}

    tasks_out, bad_cases, dropped_log = [], [], []
    ref_total = pred_total = ok_total = 0
    runs_summary = []

    for t in range(1, 11):
        rec = raw_by_task[t]
        detail = rec["detail"]
        task_id = int(rec["task_id"]); run_id = int(detail["id"])
        runs_summary.append({
            "task_no": t, "task_id": task_id, "run_id": run_id,
            "status": detail.get("status"), "duration_ms": detail.get("duration_ms"),
            "llm_calls": detail.get("llm_calls"), "cost_cny": detail.get("cost_cny"),
            "questions": detail.get("question_count"), "error": detail.get("error"),
            "wall_s": rec.get("wall_s"),
        })
        pred_qs = []
        for q in detail.get("questions") or []:
            q = dict(q)
            q["number"] = q.get("question_no")
            raw_frags = q.get("fragments") or []
            frags = [{**f, "bbox_px": f.get("bbox_px") or f.get("bbox"),
                      "bbox": f.get("bbox") or f.get("bbox_px")} for f in raw_frags]
            deduped = _drop_contained_frags(frags) if frags else []
            if len(deduped) != len(frags):
                dropped_log.append(dict(
                    task_no=t, run_id=run_id, question_no=q.get("question_no"),
                    before=len(frags), after=len(deduped),
                    before_frags=[f.get("bbox_px") for f in frags],
                    after_frags=[f.get("bbox_px") for f in deduped],
                ))
            q["fragments"] = deduped
            pred_qs.append(q)

        # normalized page masks (task-step A4 coordinate space)
        pages = {}
        masks = {}
        orig_sizes = {}
        for pn, fname in enumerate(tasks_map[str(t)], 1):
            orig = REF_DIR / "input" / fname
            W0, H0 = Image.open(orig).size
            orig_sizes[pn] = (W0, H0)
            # use task preview (same source page) normalized exactly as agent does
            # raw preview path is resolved from read-only DB by caller? use original here
            # original and preview preserve aspect; normalizing original matches preview mapping.
            with Image.open(orig) as im:
                norm = _normalize_a4_page(im.convert("RGB"))
            a = np.array(norm.convert("L")) < INK
            masks[pn] = a
            pages[pn] = norm

        R = grouped(refs[t]["questions"], "number")
        P = grouped(pred_qs, "number")
        keys = list(dict.fromkeys(list(R) + list(P)))
        task_flags, ok = [], 0
        ref_total += len(R); pred_total += len(P)
        for key in keys:
            rq, pq = R.get(key), P.get(key)
            if rq is None or pq is None:
                label = "missing" if pq is None else "extra"
                fc = dict(task_no=t, task_name=f"Task{t}", task_id=task_id, run_id=run_id,
                          question_no=key[0], occurrence=key[1], labels=[label],
                          miss_px=0, extra_px=0)
                task_flags.append(fc); bad_cases.append(fc); continue
            rfn = []
            for f in rq["fragments"]:
                pn = int(f["page"])
                W0, H0 = orig_sizes[pn]
                rfn.append(dict(page=pn, bbox=ref_box_to_a4(f["bbox"], W0, H0)))
            pfn = [dict(page=int(f["page"]), bbox=[float(v) for v in f["bbox_px"]])
                   for f in pq["fragments"]]
            miss = extra = 0
            for pn in sorted({int(f["page"]) for f in rfn} | {int(f["page"]) for f in pfn}):
                m = masks[pn]; H, W = m.shape
                Rb = np.zeros((H, W), bool); Pb = np.zeros((H, W), bool)
                for f in rfn:
                    if int(f["page"]) == pn:
                        x0, y0, x1, y1 = clip_box(f["bbox"], W, H)
                        Rb[y0:y1, x0:x1] = True
                for f in pfn:
                    if int(f["page"]) == pn:
                        x0, y0, x1, y1 = clip_box(f["bbox"], W, H)
                        Pb[y0:y1, x0:x1] = True
                miss += int((m & Rb & ~Pb).sum())
                extra += int((m & Pb & ~Rb).sum())
            labels = []
            if miss > TOL: labels.append("missing_ink")
            if extra > TOL: labels.append("extra_ink")
            if not labels:
                ok += 1
            else:
                fc = dict(
                    task_no=t, task_name=f"Task{t}", task_id=task_id, run_id=run_id,
                    question_no=key[0], occurrence=key[1], labels=labels,
                    miss_px=miss, extra_px=extra,
                    ref_fragments=len(rfn), pred_fragments=len(pfn),
                    ref_bbox=[[f["page"], *f["bbox"]] for f in rfn],
                    pred_bbox=[[f["page"], *f["bbox"]] for f in pfn],
                )
                task_flags.append(fc); bad_cases.append(fc)
        ok_total += ok
        tasks_out.append({
            "task_no": t, "task_id": task_id, "run_id": run_id,
            "reference_questions": len(R), "predicted_questions": len(P),
            "ok_questions": ok, "flagged_questions": len(task_flags),
            "flags": task_flags,
        })

    summary = {
        "reference_questions": ref_total,
        "predicted_questions": pred_total,
        "strict_ok": ok_total,
        "flagged_questions": len(bad_cases),
        "fully_clean_tasks": [x["task_no"] for x in tasks_out if not x["flags"]],
        "ink_threshold": INK, "ink_tol_px": TOL,
        "evaluation_mode": "a4_normalized_content_only_no_fragment_count_requirement",
        "postprocess": "_drop_contained_frags overlap>=10% union merge",
    }
    out = {
        "summary": summary, "tasks": tasks_out, "bad_cases": bad_cases,
        "containment_dedup_dropped": dropped_log, "runs": runs_summary,
        "a4_canvas": [A4_PAGE_WIDTH, A4_PAGE_HEIGHT],
    }
    (OUT_DIR / "evaluation_a4_gap3.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    for b in bad_cases:
        print(f"T{b['task_no']}-Q{b['question_no']} labels={b['labels']} miss={b['miss_px']} extra={b['extra_px']} frags={b.get('ref_fragments')}->{b.get('pred_fragments')}")
    print("dropped_log", len(dropped_log))


if __name__ == "__main__":
    main()