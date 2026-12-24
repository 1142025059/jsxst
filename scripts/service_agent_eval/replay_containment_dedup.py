#!/usr/bin/env python3
"""Replay containment dedup postprocess on existing no-review runs (no VLM rerun)."""
from __future__ import annotations
import json, sqlite3, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "service"))
from app.strategies.agent import _drop_contained_frags

REF_DIR = ROOT / "data/A1-36/regression49"
DB_PATH = ROOT / "service/data/jsxst.db"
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

def main():
    ref_doc = json.loads((REF_DIR / "reference_source.json").read_text(encoding="utf8"))
    refs = {int(t["task"]): t for t in ref_doc["tasks"]}
    tasks_map = json.loads((REF_DIR / "tasks.json").read_text(encoding="utf8"))
    runs = json.loads((OUT_DIR / "no_review_once_runs.json").read_text(encoding="utf8"))["runs"]
    run_by_task = {int(r["task_no"]): int(r["run_id"]) for r in runs}
    conn = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True); conn.row_factory = sqlite3.Row
    tasks_out, bad_cases, dropped_log = [], [], []
    ref_total = pred_total = ok_total = 0
    for t in range(1, 11):
        task_row = conn.execute("SELECT id,name FROM tasks WHERE name=?", (f"Task{t}",)).fetchone()
        task_id = int(task_row["id"]); run_id = run_by_task[t]
        pred_qs = [dict(r) for r in conn.execute("SELECT * FROM run_questions WHERE run_id=? ORDER BY sort_order,id", (run_id,))]
        for q in pred_qs:
            q["number"] = q["question_no"]
            raw_frags = json.loads(q["fragments_json"])
            frags = [{**f, "bbox_px": f.get("bbox_px") or f.get("bbox"), "bbox": f.get("bbox") or f.get("bbox_px")} for f in raw_frags]
            deduped = _drop_contained_frags(frags)
            if len(deduped) != len(frags):
                dropped_log.append(dict(task_no=t, run_id=run_id, question_no=q["question_no"],
                                        before=len(frags), after=len(deduped),
                                        before_frags=[f.get("bbox_px") for f in frags],
                                        after_frags=[f.get("bbox_px") for f in deduped]))
            q["fragments"] = deduped
        pages = {int(p["page_order"]): dict(p) for p in conn.execute("SELECT * FROM task_pages WHERE task_id=? ORDER BY page_order", (task_id,))}
        masks = {pn: np.array(Image.open(ROOT / "service/data" / p["preview_path"]).convert("L")) < INK for pn, p in pages.items()}
        R = grouped(refs[t]["questions"], "number"); P = grouped(pred_qs, "number")
        keys = list(dict.fromkeys(list(R) + list(P)))
        task_flags, ok = [], 0
        for key in keys:
            rq, pq = R.get(key), P.get(key)
            if rq is None or pq is None:
                label = "missing" if pq is None else "extra"
                fc = dict(task_no=t, task_name=f"Task{t}", task_id=task_id, run_id=run_id,
                          question_no=key[0], occurrence=key[1], labels=[label])
                task_flags.append(fc); bad_cases.append(fc); continue
            rfn = []
            for f in rq["fragments"]:
                pn = int(f["page"]); orig = REF_DIR / "input" / tasks_map[str(t)][pn - 1]
                W0, H0 = Image.open(orig).size; H, W = masks[pn].shape; b = f["bbox"]
                rfn.append(dict(page=pn, bbox=[b[0]/W0*W, b[1]/H0*H, b[2]/W0*W, b[3]/H0*H]))
            pfn = [dict(page=int(f["page"]), bbox=[float(v) for v in f["bbox_px"]]) for f in pq["fragments"]]
            labels = []
            # Fragment count / page-sequence order are not pass/fail requirements;
            # evaluate only ink coverage and missing/extra question numbers.
            miss = extra = 0
            for pn in sorted({int(f["page"]) for f in rfn} | {int(f["page"]) for f in pfn}):
                m = masks[pn]; H, W = m.shape
                Rb = np.zeros((H, W), bool); Pb = np.zeros((H, W), bool)
                for f in rfn:
                    if int(f["page"]) == pn:
                        x0,y0,x1,y1 = clip_box(f["bbox"], W, H); Rb[y0:y1, x0:x1] = True
                for f in pfn:
                    if int(f["page"]) == pn:
                        x0,y0,x1,y1 = clip_box(f["bbox"], W, H); Pb[y0:y1, x0:x1] = True
                miss += int((m & Rb & ~Pb).sum()); extra += int((m & Pb & ~Rb).sum())
            if miss > TOL: labels.append("missing_ink")
            if extra > TOL: labels.append("extra_ink")
            if not labels: ok += 1
            else:
                fc = dict(task_no=t, task_name=f"Task{t}", task_id=task_id, run_id=run_id,
                          question_no=key[0], occurrence=key[1], labels=labels,
                          miss_px=miss, extra_px=extra, ref_fragments=len(rfn), pred_fragments=len(pfn),
                          ref_bbox=[[f["page"], [round(v,1) for v in f["bbox"]]] for f in rfn],
                          pred_bbox=[[int(f["page"]), [int(v) for v in f["bbox"]]] for f in pfn])
                task_flags.append(fc); bad_cases.append(fc)
        ref_total += len(R); pred_total += len(P); ok_total += ok
        tasks_out.append(dict(task_no=t, task_name=f"Task{t}", task_id=task_id, agent_run_id=run_id,
                              pages=len(pages), reference_questions=len(R), predicted_questions=len(P),
                              strict_ok=ok, flags=task_flags))
        print(f"T{t} run={run_id} ref={len(R)} pred={len(P)} ok={ok} flags={len(task_flags)}")
    summary = dict(tasks=10, reference_questions=ref_total, predicted_questions=pred_total,
                   strict_ok=ok_total, flagged_questions=len(bad_cases),
                   strict_pass_rate=round(ok_total/max(1,ref_total),4),
                   fully_clean_tasks=[x["task_no"] for x in tasks_out if not x["flags"]],
                   tasks_with_flags=[x["task_no"] for x in tasks_out if x["flags"]])
    out = dict(strategy="agent_vision", selection="no_review_once runs 129-138 with containment dedup postprocess",
               no_rerun=True, criteria=dict(ink_threshold=INK, ink_px_tolerance=TOL),
               summary=summary, tasks=tasks_out, bad_cases=bad_cases,
               containment_dedup_dropped=dropped_log)
    (OUT_DIR / "evaluation_containment_dedup.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf8")
    print("SUMMARY", json.dumps(summary, ensure_ascii=False))
    print("DROPPED", json.dumps(dropped_log, ensure_ascii=False))

if __name__ == "__main__":
    main()