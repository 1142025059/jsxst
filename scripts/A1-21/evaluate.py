"""Evaluate an A1-13 variant with the same A1-03 structural + ink criteria as A1-11/A1-12."""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
PROJ = HERE.parents[1]
BASE = PROJ / "data/A1-21"
INPUT = PROJ / "data/A1-21/input"
REF_SRC = PROJ / "data/A1-21/reference_source.json"
INK_PX_TOL = 30
IOU_INFO = 0.80
TASK_IMAGES = {
    1: ["t1-page1.jpg", "t1-page2.jpg", "t1-page3.jpg", "t1-page4.jpg"],
    2: ["t2-page1.jpg", "t2-page2.jpg", "t2-page3.jpg", "t2-page4.jpg"],
    3: ["t3-page1.jpg", "t3-page2.jpg", "t3-page3.jpg"],
    4: ["t4-page1.jpg", "t4-page2.jpg"],
    5: ["t5-page1.jpg", "t5-page2.jpg"],
    6: ["t6-page1.jpg", "t6-page2.jpg", "t6-page3.jpg", "t6-page4.jpg"],
    7: ["t7-page1.jpg", "t7-page2.jpg", "t7-page3.jpg", "t7-page4.jpg"],
    8: ["t8-page1.jpg", "t8-page2.jpg"],
    9: ["t9-page1.jpg", "t9-page2.jpg"],
}


def area(b): return max(0, b[2] - b[0]) * max(0, b[3] - b[1])
def inter(a, b): return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))


def grouped(items):
    out, counts, order = {}, defaultdict(int), []
    for q in items:
        label = str(q["number"]); key = (label, counts[label]); counts[label] += 1
        out[key] = q; order.append(key)
    return out, order


def render(images, q, out_path):
    parts = [images[f["page"] - 1].crop(tuple(f["bbox"])) for f in q["fragments"]]
    canvas = Image.new("RGB", (max(p.width for p in parts) + 20, sum(p.height + 12 for p in parts) + 8), "white")
    y = 10
    for p in parts:
        canvas.paste(p, (10, y)); y += p.height + 12
    canvas.save(out_path)


def build_reference(pred_tasks, out_dir):
    raw = json.loads(REF_SRC.read_text(encoding="utf8"))["tasks"]
    refs = []
    for t, g in zip(pred_tasks, raw, strict=True):
        ti = t["task"]; images = [Image.open(INPUT / n) for n in TASK_IMAGES[ti]]
        gold = []
        for q in g["questions"]:
            gold.append(dict(id=q["id"], number=str(q["number"]),
                             fragments=[dict(page=int(f["page"]), bbox=[int(round(v)) for v in f["bbox"]])
                                        for f in q["fragments"]]))
        cdir = out_dir / "crops/reference"; cdir.mkdir(parents=True, exist_ok=True)
        for q in gold:
            out = cdir / f"t{ti}-ref-{q['id']:02d}.png"
            render(images, q, out)
            q["full_image"] = f"crops/reference/{out.name}"
        refs.append(dict(task=ti, source_id="electronic_v1_9task", images=TASK_IMAGES[ti], questions=gold))
    return dict(tasks=refs)


_masks = {}
def get_mask(task_i, page, imgs):
    k = (task_i, page)
    if k not in _masks:
        _masks[k] = np.array(Image.open(INPUT / imgs[page - 1]).convert("L")) < 170
    return _masks[k]


def ink_metrics(task_i, page, ref_bbox, pred_bbox, imgs):
    m = get_mask(task_i, page, imgs); H, W = m.shape
    def cl(b):
        x0, y0, x1, y1 = [int(round(v)) for v in b]
        return max(0, x0), max(0, y0), min(W, x1), min(H, y1)
    rx0, ry0, rx1, ry1 = cl(ref_bbox); px0, py0, px1, py1 = cl(pred_bbox)
    oy, ox = min(ry0, py0), min(rx0, px0)
    Hc, Wc = max(ry1, py1) - oy, max(rx1, px1) - ox
    if Hc <= 0 or Wc <= 0:
        return dict(ref_ink=0, pred_ink=0, miss_px=0, extra_px=0, miss_frac=0.0, extra_frac=0.0)
    R = np.zeros((Hc, Wc), bool); P = np.zeros_like(R)
    if ry1 > ry0 and rx1 > rx0:
        R[ry0 - oy:ry1 - oy, rx0 - ox:rx1 - ox] = m[ry0:ry1, rx0:rx1]
    if py1 > py0 and px1 > px0:
        P[py0 - oy:py1 - oy, px0 - ox:px1 - ox] = m[py0:py1, px0:px1]
    missed = int((R & ~P).sum()); extra = int((P & ~R).sum())
    return dict(ref_ink=int(R.sum()), pred_ink=int(P.sum()), miss_px=missed, extra_px=extra,
                miss_frac=round(missed / max(1, int(R.sum())), 4),
                extra_frac=round(extra / max(1, int(P.sum())), 4))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()
    out_dir = BASE / args.tag
    pred = json.loads((out_dir / "predictions.json").read_text(encoding="utf8"))
    pred_tasks = pred["tasks"]
    # render predicted crops for variants that did not pre-render (e.g. pure VLM)
    for t in pred_tasks:
        images = [Image.open(INPUT / n) for n in TASK_IMAGES[t["task"]]]
        cdir = out_dir / "crops/predicted"; cdir.mkdir(parents=True, exist_ok=True)
        for q in t["questions"]:
            if q.get("full_image"):
                continue
            if not q.get("fragments"):
                continue
            out = cdir / f"t{t['task']}-pred-{q['id']:02d}.png"
            try:
                render(images, q, out)
                q["full_image"] = f"crops/predicted/{out.name}"
            except Exception:
                pass
    ref_doc = build_reference(pred_tasks, out_dir)
    (out_dir / "reference.json").write_text(json.dumps(ref_doc, ensure_ascii=False, indent=2), encoding="utf8")
    ref = ref_doc["tasks"]
    summaries, cases = [], []
    for task, gold in zip(pred_tasks, ref, strict=True):
        ti = task["task"]; imgs = task["images"]
        g, go = grouped(gold["questions"]); p, po = grouped(task["questions"])
        keys = list(dict.fromkeys(go + po))
        s = dict(task=ti, reference_questions=len(gold["questions"]),
                 reference_fragments=sum(len(q["fragments"]) for q in gold["questions"]),
                 predicted_questions=len(task["questions"]),
                 predicted_fragments=sum(len(q["fragments"]) for q in task["questions"]),
                 matched_keys=0, missing=0, extra=0, fragment_count_mismatch=0,
                 page_sequence_mismatch=0, content_mismatch=0, ok_questions=0,
                 margin_only=0, rows_total=len(keys))
        for key in keys:
            r, q = g.get(key), p.get(key); labels, metrics = [], []
            if r is not None and q is not None:
                s["matched_keys"] += 1
                rf, pf = r["fragments"], q["fragments"]
                if len(rf) != len(pf):
                    s["fragment_count_mismatch"] += 1; labels.append("fragment_count_mismatch")
                if [f["page"] for f in rf] != [f["page"] for f in pf]:
                    s["page_sequence_mismatch"] += 1; labels.append("page_sequence_mismatch")
                for a, b in zip(rf, pf):
                    ba, bb = a["bbox"], b["bbox"]; ia = inter(ba, bb)
                    iou = ia / max(1, area(ba) + area(bb) - ia)
                    if a["page"] == b["page"]:
                        met = ink_metrics(ti, a["page"], ba, bb, imgs)
                        met.update(pair=len(metrics) + 1, iou=round(iou, 4), same_page=True)
                    else:
                        met = dict(pair=len(metrics) + 1, iou=0.0, same_page=False,
                                   ref_ink=0, pred_ink=0, miss_px=0, extra_px=0, miss_frac=0.0, extra_frac=0.0)
                    metrics.append(met)
                bad_geo = any((not m["same_page"]) or m["miss_px"] > INK_PX_TOL or m["extra_px"] > INK_PX_TOL for m in metrics)
                if bad_geo:
                    s["content_mismatch"] += 1; labels.append("content_mismatch")
                elif any(m["iou"] < IOU_INFO for m in metrics):
                    s["margin_only"] += 1
                if not labels:
                    s["ok_questions"] += 1
            elif r is not None:
                s["missing"] += 1; labels.append("missing")
            else:
                s["extra"] += 1; labels.append("extra")
            if labels:
                cases.append(dict(case_id=f"T{ti}-{key[0]}-{key[1]}", task=ti, number=key[0], occurrence=key[1],
                                  labels=labels, reference=r, prediction=q, metrics=metrics,
                                  ref_image=r["full_image"] if r else None,
                                  pred_image=(q.get("full_image") if q else None)))
        summaries.append(s)
    keys = ["reference_questions", "reference_fragments", "predicted_questions", "predicted_fragments",
            "matched_keys", "missing", "extra", "fragment_count_mismatch", "page_sequence_mismatch",
            "content_mismatch", "ok_questions", "margin_only", "rows_total"]
    total = {k: sum(x[k] for x in summaries) for k in keys}
    total["bad_rows"] = len(cases)
    total["ref_ok_rate"] = round(total["ok_questions"] / max(1, total["reference_questions"]), 4)
    out = dict(experiment="A1-21", variant=args.tag, model=pred.get("model"),
               criteria=dict(ink_px_tolerance=INK_PX_TOL, iou_info_only=IOU_INFO),
               tasks=summaries, total=total, cases=cases,
               label_counts=dict(Counter(l for c in cases for l in c["labels"])))
    (out_dir / "comparison.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf8")
    (out_dir / "bad_cases.json").write_text(json.dumps(dict(total_bad_rows=len(cases), cases=cases),
                                                       ensure_ascii=False, indent=2), encoding="utf8")
    print(args.tag, pred.get("model"))
    for x in summaries:
        print(" ", {k: x[k] for k in ["task", "reference_questions", "predicted_questions", "predicted_fragments",
                                      "ok_questions", "missing", "extra", "margin_only"]})
    print("TOTAL", json.dumps(total, ensure_ascii=False))
    print("LABELS", out["label_counts"])


if __name__ == "__main__":
    main()
