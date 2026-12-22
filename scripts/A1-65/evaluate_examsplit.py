"""A1-65: evaluate ExamSplit predictions against the A1-64 reference scheme.

Same strict0 rule as A1-64:
  - pair questions by (number, occurrence)
  - require same fragment count/page sequence
  - per same-page fragment, miss=0 and extra=0 on original page ink (<170)
Flags are then written to flags.json for optional VLM judge evidence.
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
PROJ = HERE.parents[1]
D36 = PROJ / "data/A1-36"
D57 = PROJ / "data/A1-57" / "base"
D61 = PROJ / "data/A1-61" / "base"
D61B = PROJ / "data/A1-61" / "base_new20"
INK = 170

TAG_CONFIG = {
    "val_reg": (D36 / "regression49", D36 / "regression49" / "reference_source.json"),
    "val_test": (D36, D36 / "reference_source.json"),
    "val_v6": (D57, D57 / "reference_source.json"),
    "test_new10": (D61, D61 / "reference_source.json"),
    "test_new20": (D61B, D61B / "reference_source.json"),
}


def group_questions(qs):
    out = {}
    cnt = {}
    for q in qs:
        n = str(q["number"])
        c = cnt.get(n, 0)
        cnt[n] = c + 1
        out[(n, c)] = q
    return out


def clip_box(b, W, H):
    x1, y1, x2, y2 = [int(round(v)) for v in b]
    x1 = max(0, min(W, x1)); y1 = max(0, min(H, y1))
    x2 = max(0, min(W, x2)); y2 = max(0, min(H, y2))
    return [x1, y1, x2, y2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(PROJ / "data/A1-65/main"))
    args = ap.parse_args()
    out_root = Path(args.out)

    all_summary = {}
    for tag, (base, ref_path) in TAG_CONFIG.items():
        pred_doc = json.loads((out_root / tag / "predictions.json").read_text(encoding="utf8"))
        ref_doc = json.loads(ref_path.read_text(encoding="utf8"))
        tasks_map = json.loads((base / "tasks.json").read_text(encoding="utf8"))
        pred_tasks = {int(t["task"]): t for t in pred_doc["tasks"]}
        ref_tasks = {int(t["task"]): t for t in ref_doc["tasks"]}

        gray_cache = {}
        def ink_page(ti, page):
            key = (ti, page)
            if key not in gray_cache:
                fn = tasks_map[str(ti)][page - 1]
                gray = np.array(Image.open(base / "input" / fn).convert("L"))
                gray_cache[key] = gray < INK
            return gray_cache[key]

        flags = []
        n_ref_q = 0
        tot_pred_q = 0
        for ti in sorted(ref_tasks):
            G = group_questions(ref_tasks[ti]["questions"])
            PG = group_questions(pred_tasks.get(ti, {}).get("questions", []))
            n_ref_q += len(G)
            tot_pred_q += len(PG)
            for key in list(dict.fromkeys(list(PG) + list(G))):
                r, p = G.get(key), PG.get(key)
                if r is None or p is None:
                    flags.append(dict(task=ti, key=list(key),
                                      reasons=["missing_pred_question" if r else "extra_pred_question"],
                                      fragments=[]))
                    continue
                rf = r.get("fragments", [])
                pf = p.get("fragments", [])
                reasons = []
                if len(rf) != len(pf):
                    reasons.append("fragment_count_mismatch")
                if [f["page"] for f in rf] != [f["page"] for f in pf]:
                    reasons.append("page_sequence_mismatch")
                fr = []
                for fi, (a, b) in enumerate(zip(rf, pf)):
                    if a["page"] != b["page"]:
                        fr.append(dict(fi=fi, note="cross_page"))
                        continue
                    page = a["page"]
                    ink = ink_page(ti, page)
                    H, W = ink.shape
                    rb = clip_box(a["bbox"], W, H)
                    pb = clip_box(b["bbox"], W, H)
                    Rbox = np.zeros_like(ink); Rbox[rb[1]:rb[3], rb[0]:rb[2]] = True
                    Pbox = np.zeros_like(ink); Pbox[pb[1]:pb[3], pb[0]:pb[2]] = True
                    R = ink & Rbox
                    Pm = ink & Pbox
                    miss = int((R & ~Pm).sum())
                    extra = int((Pm & ~Rbox).sum())
                    if miss or extra:
                        reasons.append("ink_diff")
                    fr.append(dict(fi=fi, page=page, ref_bbox=rb, pred_bbox=pb,
                                   miss_px=miss, extra_px=extra))
                if reasons:
                    flags.append(dict(task=ti, key=list(key), reasons=reasons, fragments=fr))

        rule_pass = n_ref_q - len(flags)
        reason_counter = Counter(r for f in flags for r in f["reasons"])
        summary = {
            "tag": tag,
            "tasks": len(ref_tasks),
            "n_ref_questions": n_ref_q,
            "n_pred_questions": tot_pred_q,
            "n_flags": len(flags),
            "rule_pass": rule_pass,
            "rule_pass_rate": round(rule_pass / n_ref_q * 100, 2) if n_ref_q else 0,
            "reason_counts": dict(reason_counter),
        }
        all_summary[tag] = summary
        flags_dir = out_root / tag / "flags"
        flags_dir.mkdir(parents=True, exist_ok=True)
        (flags_dir / "flags.json").write_text(
            json.dumps(dict(rule="strict0 miss>0 or extra>0; paired fragments; missing/extra/fragment/page seq",
                            n_ref_questions=n_ref_q, rule_pass=rule_pass, flags=flags),
                       ensure_ascii=False, indent=2),
            encoding="utf8",
        )
        print(tag, json.dumps(summary, ensure_ascii=False), flush=True)

    total_ref = sum(v["n_ref_questions"] for v in all_summary.values())
    total_pred = sum(v["n_pred_questions"] for v in all_summary.values())
    total_flags = sum(v["n_flags"] for v in all_summary.values())
    overall = dict(
        tags=all_summary,
        total=dict(tasks=sum(v["tasks"] for v in all_summary.values()),
                   n_ref_questions=total_ref,
                   n_pred_questions=total_pred,
                   n_flags=total_flags,
                   rule_pass=total_ref - total_flags,
                   rule_pass_rate=round((total_ref - total_flags) / total_ref * 100, 2)),
    )
    (out_root / "summary_rule.json").write_text(json.dumps(overall, ensure_ascii=False, indent=2), encoding="utf8")
    print("OVERALL", json.dumps(overall["total"], ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()