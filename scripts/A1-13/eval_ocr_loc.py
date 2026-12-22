"""A1-13 evaluation: OCR localization coverage/leakage vs reference question boxes.
Reference labels are used ONLY here (evaluation), never in extraction.
"""
import json
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
PROJ = HERE.parents[1]
OUT = PROJ / "data/A1-13/ocr"
REF = json.loads((PROJ / "data/A1-11/reference_source.json").read_text(encoding="utf8"))
TASKS = {1: ["t1-page1.jpg"], 2: ["t2-page1.jpg", "t2-page2.jpg"], 3: ["t3-page1.jpg"]}
INPUT = PROJ / "data/A1-11/input"
INK = 170


def ref_masks():
    masks = {}
    for t in REF["tasks"]:
        ti = t["task"]
        for q in t["questions"]:
            for f in q["fragments"]:
                pg = int(f["page"])
                key = (ti, pg)
                if key not in masks:
                    w, h = Image.open(INPUT / TASKS[ti][pg - 1]).size
                    masks[key] = np.zeros((h, w), dtype=bool)
                x0, y0, x1, y1 = [int(round(v)) for v in f["bbox"]]
                masks[key][max(0, y0):y1, max(0, x0):x1] = True
    return masks


def load_lines(engine, ti, pi):
    if engine == "rapidocr_local":
        p = OUT / "rapidocr_local" / f"t{ti}_p{pi}.json"
    elif engine == "qwen3.5-ocr":
        p = OUT / "qwen3.5-ocr" / f"t{ti}_p{pi}_loc.json"
    elif engine == "qwen-vl-ocr-2025-11-20":
        p = OUT / "qwen-vl-ocr-2025-11-20" / f"t{ti}_p{pi}_loc.json"
    else:
        raise ValueError(engine)
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf8"))


def main():
    refs = ref_masks()
    engines = ["rapidocr_local", "qwen3.5-ocr", "qwen-vl-ocr-2025-11-20"]
    rows = []
    for eng in engines:
        agg = dict(qink=0, cov=0, leak=0, box_ink=0, box_refink=0, n_lines=0,
                   qink_total=0, page_leak_outside_ref_total=0)
        per_page = []
        for ti, imgs in TASKS.items():
            for pi, name in enumerate(imgs, 1):
                doc = load_lines(eng, ti, pi)
                if doc is None:
                    continue
                w, h = doc["width"], doc["height"]
                gray = np.array(Image.open(INPUT / name).convert("L"))
                ink = gray < INK
                refm = refs[(ti, pi)]
                union = np.zeros((h, w), dtype=bool)
                for ln in doc.get("lines", []):
                    x0, y0, x1, y1 = ln["bbox_px"]
                    x0, x1 = max(0, int(round(x0))), min(w, int(round(x1)))
                    y0, y1 = max(0, int(round(y0))), min(h, int(round(y1)))
                    if x1 > x0 and y1 > y0:
                        union[y0:y1, x0:x1] = True
                qink_m = ink & refm
                qink = int(qink_m.sum())
                cov = int((qink_m & union).sum())
                leak = int((ink & union & ~refm).sum())
                box_ink = int((ink & union).sum())
                box_ref = int((ink & union & refm).sum())
                lines = doc.get("lines", [])
                hs = sorted([ln["bbox_px"][3] - ln["bbox_px"][1] for ln in lines])
                rec = dict(engine=eng, task=ti, page=pi, lines=len(lines), qink=qink, covered=cov,
                           recall=round(cov / max(1, qink), 4), leakage_px=leak,
                           leakage_ratio=round(leak / max(1, qink), 4),
                           box_ink=box_ink, box_refink=box_ref,
                           precision=round(box_ref / max(1, box_ink), 4),
                           median_line_h=round(float(np.median(hs)), 1) if hs else None)
                per_page.append(rec)
                agg["qink"] += qink; agg["cov"] += cov; agg["leak"] += leak
                agg["box_ink"] += box_ink; agg["box_refink"] += box_ref
                agg["n_lines"] += len(lines)
        rows.append(dict(engine=eng, per_page=per_page,
                         total_lines=agg["n_lines"],
                         recall=round(agg["cov"] / max(1, agg["qink"]), 4),
                         leakage_px=agg["leak"],
                         leakage_ratio=round(agg["leak"] / max(1, agg["qink"]), 4),
                         precision=round(agg["box_refink"] / max(1, agg["box_ink"]), 4),
                         question_ink=agg["qink"]))
    out = dict(experiment="A1-13", stage="ocr_localization_eval",
               criteria="ink=gray<170; ref mask=union of reference fragment bboxes; recall=ref ink covered by OCR line boxes; leakage=OCR-box ink outside ref boxes; precision=ref ink / all ink inside OCR boxes",
               engines=rows)
    (PROJ / "data/A1-13/ocr_eval.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf8")
    for r in rows:
        print(r["engine"], "lines", r["total_lines"], "recall", r["recall"], "leak_px", r["leakage_px"],
              "leak_ratio", r["leakage_ratio"], "precision", r["precision"])
        for pp in r["per_page"]:
            print("   T%d p%d lines=%d recall=%.4f leak=%d precision=%.4f medH=%s" % (
                pp["task"], pp["page"], pp["lines"], pp["recall"], pp["leakage_px"], pp["precision"], pp["median_line_h"]))


if __name__ == "__main__":
    main()
