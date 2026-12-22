"""A1-04 offline evaluation: frozen A1-03 criteria (structural matching + ink content).
Reads predictions.json (first cold run) and test manifest ONLY for evaluation/reference.
Writes reference.json, comparison.json, bad_cases.json, crops/reference/*.
"""
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
PROJ = HERE.parents[1]
LEGACY_DATA = PROJ / "data/a1_ocr"
TEST = LEGACY_DATA / "local/clean_math_v1/test"
DATA = PROJ / "data/A1-04"

INK_PX_TOL = 30          # same as A1-03
IOU_INFO = 0.80          # same as A1-03


def area(b):
    return max(0, b[2] - b[0]) * max(0, b[3] - b[1])


def inter(a, b):
    return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))


def grouped(items):
    out, counts, order = {}, defaultdict(int), []
    for q in items:
        label = str(q["number"])
        key = (label, counts[label])
        counts[label] += 1
        out[key] = q
        order.append(key)
    return out, order


def render(images, q, out_path):
    parts = [images[f["page"] - 1].crop(f["bbox"]) for f in q["fragments"]]
    canvas = Image.new("RGB", (max(p.width for p in parts) + 20, sum(p.height + 12 for p in parts) + 8), "white")
    y = 10
    for p in parts:
        canvas.paste(p, (10, y))
        y += p.height + 12
    canvas.save(out_path)


_masks = {}


def get_mask(task_i, page, imgs):
    k = (task_i, page)
    if k not in _masks:
        _masks[k] = np.array(Image.open(DATA / "input" / imgs[page - 1]).convert("L")) < 170
    return _masks[k]


def ink_metrics(task_i, page, ref_bbox, pred_bbox, imgs):
    m = get_mask(task_i, page, imgs)
    H, W = m.shape

    def cl(b):
        x0, y0, x1, y1 = [int(round(v)) for v in b]
        return max(0, x0), max(0, y0), min(W, x1), min(H, y1)

    rx0, ry0, rx1, ry1 = cl(ref_bbox)
    px0, py0, px1, py1 = cl(pred_bbox)
    oy, ox = min(ry0, py0), min(rx0, px0)
    Hc, Wc = max(ry1, py1) - oy, max(rx1, px1) - ox
    if Hc <= 0 or Wc <= 0:
        return dict(ref_ink=0, pred_ink=0, miss_px=0, extra_px=0, miss_frac=0.0, extra_frac=0.0)
    R = np.zeros((Hc, Wc), bool)
    P = np.zeros_like(R)
    if ry1 > ry0 and rx1 > rx0:
        R[ry0 - oy:ry1 - oy, rx0 - ox:rx1 - ox] = m[ry0:ry1, rx0:rx1]
    if py1 > py0 and px1 > px0:
        P[py0 - oy:py1 - oy, px0 - ox:px1 - ox] = m[py0:py1, px0:px1]
    missed = int((R & ~P).sum())
    extra = int((P & ~R).sum())
    return dict(ref_ink=int(R.sum()), pred_ink=int(P.sum()), miss_px=missed, extra_px=extra,
                miss_frac=round(missed / max(1, int(R.sum())), 4),
                extra_frac=round(extra / max(1, int(P.sum())), 4))


def build_reference(pred_tasks):
    manifest = json.loads((TEST / "manifest.json").read_text(encoding="utf8"))
    pages_by_sid = defaultdict(list)
    for r in manifest:
        pages_by_sid[r["source_id"]].append(r)
    for sid in pages_by_sid:
        pages_by_sid[sid].sort(key=lambda r: r["page_number"])

    refs = []
    for t in pred_tasks:
        ti, sid = t["task"], t["source_id"]
        pages = pages_by_sid[sid]
        assert len(pages) == len(t["images"]), (sid, len(pages), len(t["images"]))
        images = [Image.open(DATA / "input" / n) for n in t["images"]]
        gold, by_label = [], {}
        for pi, r in enumerate(pages, 1):
            for label, kind, box in zip(r["question_ids"], r["kinds"], r["bboxes"], strict=True):
                label = str(label)
                bbox = [int(round(v)) for v in box]
                if kind == "whole":
                    q = dict(id=len(gold) + 1, number=label, fragments=[])
                    gold.append(q)
                    by_label.setdefault(label, []).append(q)
                else:
                    assert kind == "continuation", (sid, r["file"], label, kind)
                    q = by_label[label][-1]
                q["fragments"].append(dict(page=pi, bbox=bbox))
        for q in gold:
            out = DATA / "crops/reference" / f"t{ti}-ref-{q['id']:02d}.png"
            render(images, q, out)
            q["full_image"] = f"crops/reference/{out.name}"
        refs.append(dict(task=ti, source_id=sid, pages=len(pages), questions=gold))
    return dict(tasks=refs)


def main():
    (DATA / "crops/reference").mkdir(parents=True, exist_ok=True)
    pred = json.loads((DATA / "predictions.json").read_text(encoding="utf8"))["tasks"]
    ref_doc = build_reference(pred)
    (DATA / "reference.json").write_text(json.dumps(ref_doc, ensure_ascii=False, indent=2), encoding="utf8")
    ref = ref_doc["tasks"]

    analysis_path = DATA / "case_analysis.json"
    analysis = json.loads(analysis_path.read_text(encoding="utf8")) if analysis_path.exists() else {}

    summaries, cases, benign_margin = [], [], []
    for task, gold in zip(pred, ref, strict=True):
        ti = task["task"]
        imgs = task["images"]
        g, go = grouped(gold["questions"])
        p, po = grouped(task["questions"])
        keys = list(dict.fromkeys(go + po))
        s = dict(task=ti, source_id=task["source_id"], pages=len(imgs), seconds=task.get("seconds"),
                 reference_questions=len(gold["questions"]),
                 reference_fragments=sum(len(q["fragments"]) for q in gold["questions"]),
                 predicted_questions=len(task["questions"]),
                 predicted_fragments=sum(len(q["fragments"]) for q in task["questions"]),
                 matched_keys=0, missing=0, extra=0, fragment_count_mismatch=0,
                 page_sequence_mismatch=0, content_mismatch=0, ok_questions=0,
                 margin_only=0, rows_total=len(keys))
        for key in keys:
            r, q = g.get(key), p.get(key)
            labels, metrics = [], []
            if r is not None and q is not None:
                s["matched_keys"] += 1
                rf, pf = r["fragments"], q["fragments"]
                if len(rf) != len(pf):
                    s["fragment_count_mismatch"] += 1
                    labels.append("fragment_count_mismatch")
                if [f["page"] for f in rf] != [f["page"] for f in pf]:
                    s["page_sequence_mismatch"] += 1
                    labels.append("page_sequence_mismatch")
                for a, b in zip(rf, pf):
                    ba, bb = a["bbox"], b["bbox"]
                    ia = inter(ba, bb)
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
                    s["content_mismatch"] += 1
                    labels.append("content_mismatch")
                elif any(m["iou"] < IOU_INFO for m in metrics):
                    s["margin_only"] += 1
                    benign_margin.append(dict(task=ti, key=list(key), metrics=metrics))
                if not labels:
                    s["ok_questions"] += 1
            elif r is not None:
                s["missing"] += 1
                labels.append("missing")
            else:
                s["extra"] += 1
                labels.append("extra")
            if labels:
                cid = f"T{ti}-{key[0]}-{key[1]}"
                info = analysis.get(cid, {})
                cases.append(dict(
                    case_id=cid, task=ti, source_id=task["source_id"],
                    number=key[0], occurrence=key[1], labels=labels,
                    category=info.get("category", "unclassified"),
                    cause_code=info.get("cause_code", "unclassified"),
                    cause_title=info.get("cause_title", "未归类"),
                    cause_detail=info.get("cause_detail", ""),
                    reference=r, prediction=q, metrics=metrics,
                    ref_image=r["full_image"] if r else None,
                    pred_image=q["full_image"] if q else None,
                ))
        summaries.append(s)

    keys = ["pages", "reference_questions", "reference_fragments", "predicted_questions",
            "predicted_fragments", "matched_keys", "missing", "extra", "fragment_count_mismatch",
            "page_sequence_mismatch", "content_mismatch", "ok_questions", "margin_only", "rows_total"]
    total = {k: sum(x[k] for x in summaries) for k in keys}
    total["seconds"] = round(sum(x["seconds"] or 0 for x in summaries), 3)
    total["bad_rows"] = len(cases)
    total["ref_ok_rate"] = round(total["ok_questions"] / max(1, total["reference_questions"]), 4)

    cat_counts = Counter(c["category"] for c in cases)
    out = dict(
        experiment="A1-04",
        criteria=dict(ink_px_tolerance=INK_PX_TOL, iou_info_only=IOU_INFO,
                      note="沿用 A1-03：按题号+同号出现序匹配；content_mismatch：配对分片墨迹差异>30px 或页序不符；"
                           "margin_only：仅 IoU<0.8 但墨迹差异<=30px（参考框含白边，不算 Bad Case）"),
        tasks=summaries, total=total, cases=cases,
        category_counts=dict(cat_counts),
        benign_margin_list=benign_margin,
        label_counts=dict(Counter(l for c in cases for l in c["labels"])),
        unclassified=[c["case_id"] for c in cases if c["category"] == "unclassified"],
    )
    (DATA / "comparison.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf8")
    (DATA / "bad_cases.json").write_text(json.dumps(dict(
        experiment="A1-04", total_bad_rows=len(cases), category_counts=dict(cat_counts),
        label_counts=out["label_counts"], cases=cases), ensure_ascii=False, indent=2), encoding="utf8")

    print("TASKS")
    for x in summaries:
        print(" ", x)
    print("TOTAL", json.dumps(total, ensure_ascii=False))
    print("CATEGORIES", dict(cat_counts))
    print("LABELS", out["label_counts"])
    print("CASES")
    for c in cases:
        print(" ", c["case_id"], c["labels"], c["category"], c["cause_code"], c["cause_title"])


if __name__ == "__main__":
    main()
