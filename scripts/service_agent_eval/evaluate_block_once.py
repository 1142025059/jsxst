#!/usr/bin/env python3
"""Evaluate latest block-list + A4 + gap3 + keep-short-band 10 Task parallel run."""
from __future__ import annotations
import json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "service"))
from app.strategies.agent import A4_PAGE_WIDTH, A4_PAGE_HEIGHT, _drop_contained_frags, _normalize_a4_page

REF_DIR = ROOT / "data/A1-36/regression49"
OUT_DIR = ROOT / "results/service_agent_eval_t1_t10"
INK, TOL = 170, 30

def grouped(items, key):
    out = {}; counts = defaultdict(int)
    for q in items:
        n = str(q[key]); out[(n, counts[n])] = q; counts[n] += 1
    return out

def clip(b, W, H):
    x0, y0, x1, y1 = [int(round(v)) for v in b]
    return max(0, x0), max(0, y0), min(W, x1), min(H, y1)

def ref_to_a4(b, W0, H0):
    W, H = A4_PAGE_WIDTH, A4_PAGE_HEIGHT
    s = min(W / max(1, W0), H / max(1, H0))
    nw = max(1, int(round(W0 * s))); nh = max(1, int(round(H0 * s)))
    ox, oy = (W - nw) // 2, (H - nh) // 2
    return [ox + b[0]*s, oy + b[1]*s, ox + b[2]*s, oy + b[3]*s]

def main():
    ref_doc = json.loads((REF_DIR / "reference_source.json").read_text(encoding="utf8"))
    refs = {int(t["task"]): t for t in ref_doc["tasks"]}
    tasks_map = json.loads((REF_DIR / "tasks.json").read_text(encoding="utf8"))
    raw = json.loads((OUT_DIR / "block_once_raw.json").read_text(encoding="utf8"))
    raw_by_task = {int(r["task_no"]): r for r in raw["runs"]}
    tasks_out, bad_cases, dropped, runs_summary = [], [], [], []
    ok_total = ref_total = pred_total = 0
    for t in range(1, 11):
        rec = raw_by_task[t]; d = rec["detail"]; task_id = int(rec["task_id"]); run_id = int(d["id"])
        runs_summary.append({"task_no": t, "task_id": task_id, "run_id": run_id, "status": d.get("status"),
            "duration_ms": d.get("duration_ms"), "llm_calls": d.get("llm_calls"), "cost_cny": d.get("cost_cny"),
            "questions": d.get("question_count"), "error": d.get("error"), "wall_s": rec.get("wall_s")})
        pred_qs = []
        for q in d.get("questions") or []:
            q = dict(q); q["number"] = q.get("question_no")
            fs = [{**f, "bbox_px": f.get("bbox_px") or f.get("bbox")} for f in (q.get("fragments") or [])]
            dd = _drop_contained_frags(fs) if fs else []
            if len(dd) != len(fs):
                dropped.append({"task_no": t, "run_id": run_id, "question_no": q.get("question_no"),
                                "before": len(fs), "after": len(dd)})
            q["fragments"] = dd; pred_qs.append(q)
        masks, sizes = {}, {}
        for pn, fn in enumerate(tasks_map[str(t)], 1):
            im0 = Image.open(REF_DIR / "input" / fn)
            sizes[pn] = im0.size
            masks[pn] = np.array(_normalize_a4_page(im0.convert("RGB")).convert("L")) < INK
        R = grouped(refs[t]["questions"], "number"); P = grouped(pred_qs, "number")
        keys = list(dict.fromkeys(list(R) + list(P)))
        task_flags, ok = [], 0; ref_total += len(R); pred_total += len(P)
        for key in keys:
            rq, pq = R.get(key), P.get(key)
            if rq is None or pq is None:
                fc = {"task_no": t, "task_name": f"Task{t}", "task_id": task_id, "run_id": run_id,
                      "question_no": key[0], "occurrence": key[1],
                      "labels": ["missing" if pq is None else "extra"], "miss_px": 0, "extra_px": 0}
                task_flags.append(fc); bad_cases.append(fc); continue
            rfn = []
            for f in rq["fragments"]:
                pn = int(f["page"]); W0, H0 = sizes[pn]
                rfn.append({"page": pn, "bbox": ref_to_a4(f["bbox"], W0, H0)})
            pfn = [{"page": int(f["page"]), "bbox": [float(v) for v in f["bbox_px"]]} for f in pq["fragments"]]
            miss = extra = 0
            for pn in sorted({int(f["page"]) for f in rfn} | {int(f["page"]) for f in pfn}):
                m = masks[pn]; H, W = m.shape
                Rb = np.zeros((H, W), bool); Pb = np.zeros((H, W), bool)
                for f in rfn:
                    if int(f["page"]) == pn:
                        x0, y0, x1, y1 = clip(f["bbox"], W, H); Rb[y0:y1, x0:x1] = True
                for f in pfn:
                    if int(f["page"]) == pn:
                        x0, y0, x1, y1 = clip(f["bbox"], W, H); Pb[y0:y1, x0:x1] = True
                miss += int((m & Rb & ~Pb).sum()); extra += int((m & Pb & ~Rb).sum())
            labels = []
            if miss > TOL: labels.append("missing_ink")
            if extra > TOL: labels.append("extra_ink")
            if labels:
                fc = {"task_no": t, "task_name": f"Task{t}", "task_id": task_id, "run_id": run_id,
                      "question_no": key[0], "occurrence": key[1], "labels": labels,
                      "miss_px": miss, "extra_px": extra, "ref_fragments": len(rfn), "pred_fragments": len(pfn),
                      "ref_bbox": [[f["page"], *f["bbox"]] for f in rfn],
                      "pred_bbox": [[f["page"], *f["bbox"]] for f in pfn]}
                task_flags.append(fc); bad_cases.append(fc)
            else:
                ok += 1
        ok_total += ok
        tasks_out.append({"task_no": t, "task_id": task_id, "run_id": run_id,
                          "reference_questions": len(R), "predicted_questions": len(P),
                          "ok_questions": ok, "flagged_questions": len(task_flags), "flags": task_flags})
    summary = {"reference_questions": ref_total, "predicted_questions": pred_total, "strict_ok": ok_total,
               "flagged_questions": len(bad_cases),
               "fully_clean_tasks": [x["task_no"] for x in tasks_out if not x["flags"]],
               "ink_threshold": INK, "ink_tol_px": TOL,
               "evaluation_mode": "a4_normalized_content_only_no_fragment_count_requirement"}
    out = {"summary": summary, "tasks": tasks_out, "bad_cases": bad_cases,
           "containment_dedup_dropped": dropped, "runs": runs_summary,
           "a4_canvas": [A4_PAGE_WIDTH, A4_PAGE_HEIGHT], "wall_s": raw.get("wall_s")}
    (OUT_DIR / "evaluation_block_once.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    for b in bad_cases:
        print(f"T{b['task_no']}-Q{b['question_no']} {b['labels']} miss={b['miss_px']} extra={b['extra_px']}")
    print("dropped", len(dropped))

if __name__ == "__main__":
    main()