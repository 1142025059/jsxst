#!/usr/bin/env python3
"""Evaluate raw_vlm_initial_pages.json (before reflection) with strict block masks."""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "service"))
import app.strategies.agent as ag  # noqa: E402

REF_DIR = ROOT / "data/A1-36/regression49"
INK, TOL = 170, 30


def clip(b, W, H):
    x0, y0, x1, y1 = [int(round(v)) for v in b]
    return max(0, x0), max(0, y0), min(W, x1), min(H, y1)


def ref_to_a4(b, W0, H0):
    W, H = ag.A4_PAGE_WIDTH, ag.A4_PAGE_HEIGHT
    s = min(W / W0, H / H0)
    nw, nh = max(1, int(round(W0 * s))), max(1, int(round(H0 * s)))
    ox, oy = (W - nw) // 2, (H - nh) // 2
    return [ox + b[0] * s, oy + b[1] * s, ox + b[2] * s, oy + b[3] * s]


def frag_rects(f, W, H):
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
    out, counts = {}, defaultdict(int)
    for q in items:
        n = str(q[key])
        out[(n, counts[n])] = q
        counts[n] += 1
    return out


def eval_task(tno, raw_rec, refs, task_files, tmp_dir):
    d = raw_rec["detail"]
    run_id = d["id"]
    work = ROOT / f"service/data/runs/run_{run_id}/agent"
    init_pages = json.loads((work / "raw_vlm_initial_pages.json").read_text(encoding="utf8"))
    preps = {}
    for pn in range(1, len(task_files) + 1):
        pp = work / "pages" / f"page{pn:04d}.jpg"
        preps[pn] = ag._prepare_page(pp, pn, tmp_dir / f"run{run_id}_page{pn:04d}_bands.jpg")
    all_blocks = [{"page": pn, "blocks": (init_pages.get(str(pn)) or {}).get("blocks") or []}
                  for pn in sorted(preps)]
    qraw, rejected = ag._apply_blocks(all_blocks, preps)
    qs = ag._normalize_questions(qraw, preps)
    R = grouped(refs[tno]["questions"], "number")
    P = grouped(qs, "question_no")
    masks, sizes = {}, {}
    for pn, fn in enumerate(task_files, 1):
        im0 = Image.open(REF_DIR / "input" / fn)
        sizes[pn] = im0.size
        masks[pn] = np.array(ag._normalize_a4_page(im0.convert("RGB")).convert("L")) < INK
    flags, ok = [], 0
    for key in list(dict.fromkeys(list(R) + list(P))):
        rq, pq = R.get(key), P.get(key)
        if rq is None or pq is None:
            flags.append({"question_no": key[0], "labels": ["missing" if pq is None else "extra"]})
            continue
        rfn = []
        for f in rq["fragments"]:
            pn = int(f["page"])
            W0, H0 = sizes[pn]
            rfn.append((pn, ref_to_a4(f["bbox"], W0, H0)))
        pfn = [{"page": int(f["page"]),
                "bbox_px": [float(v) for v in (f.get("bbox_px") or f.get("bbox"))],
                "mask_rects": [[float(v) for v in r] for r in (f.get("mask_rects") or [])],
                "mask_rects_norm": [[float(v) for v in r] for r in (f.get("mask_rects_norm") or [])]}
               for f in pq["fragments"]]
        miss = extra = 0
        for pn in sorted({x[0] for x in rfn} | {x["page"] for x in pfn}):
            m = masks[pn]
            H, W = m.shape
            Rb = np.zeros((H, W), bool)
            Pb = np.zeros((H, W), bool)
            for p, bb in rfn:
                if p == pn:
                    x0, y0, x1, y1 = clip(bb, W, H)
                    Rb[y0:y1, x0:x1] = True
            for f in pfn:
                if f["page"] == pn:
                    for x0, y0, x1, y1 in frag_rects(f, W, H):
                        Pb[y0:y1, x0:x1] = True
            miss += int((m & Rb & ~Pb).sum())
            extra += int((m & Pb & ~Rb).sum())
        labels = []
        if miss > TOL:
            labels.append("missing_ink")
        if extra > TOL:
            labels.append("extra_ink")
        if labels:
            flags.append({"question_no": key[0], "labels": labels, "miss_px": miss, "extra_px": extra})
        else:
            ok += 1
    return {"task_no": tno, "run_id": run_id, "reference_questions": len(R),
            "predicted_questions": len(P), "ok_questions": ok,
            "flagged_questions": len(flags), "flags": flags, "rejected": rejected}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    raw = json.loads(Path(args.raw).read_text(encoding="utf8"))
    out_path = Path(args.out)
    ref_doc = json.loads((REF_DIR / "reference_source.json").read_text(encoding="utf8"))
    refs = {int(t["task"]): t for t in ref_doc["tasks"]}
    task_files = json.loads((REF_DIR / "tasks.json").read_text(encoding="utf8"))
    tmp_dir = out_path.parent / "initial_eval_annot_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    tasks = []
    for rec in sorted(raw["runs"], key=lambda r: int(r["task_no"])):
        tno = int(rec["task_no"])
        tasks.append(eval_task(tno, rec, refs, task_files[str(tno)], tmp_dir))
    summary = {
        "reference_questions": sum(t["reference_questions"] for t in tasks),
        "predicted_questions": sum(t["predicted_questions"] for t in tasks),
        "strict_ok": sum(t["ok_questions"] for t in tasks),
        "flagged_questions": sum(t["flagged_questions"] for t in tasks),
        "fully_clean_tasks": [t["task_no"] for t in tasks if not t["flags"]],
        "stage": "initial_only_before_visual_reflect",
    }
    out = {"summary": summary, "tasks": tasks, "raw_path": str(args.raw)}
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    for t in tasks:
        print(f"T{t['task_no']} initial: ok={t['ok_questions']}/{t['reference_questions']} flags={t['flags']}")


if __name__ == "__main__":
    main()