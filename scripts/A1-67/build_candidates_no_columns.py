# -*- coding: utf-8 -*-
"""A1-67: T8 candidate blocks WITHOUT column splitting.

直接使用整页 Qwen OCR 行作为 text blocks（保留原页完整 bbox），并在整页 mask 上
提取残余墨迹作为 figure blocks；不调用 columns(mask)，也不按栏裁剪/分配。
"""
import argparse
import importlib.util
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
PROJ = HERE.parents[1]
BASE = PROJ / "data/A1-61/base_new20"
INPUT = BASE / "input"
OCR_DIR = BASE / "ocr_qwen35"
OUT = PROJ / "data/A1-67"


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def build_page_blocks(bc, bcs, v6, im, qlines, font, page, colno=1):
    rows = []
    for q in qlines:
        x0, y0, x1, y1 = q["x0"], q["y0"], q["x1"], q["y1"]
        box = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
        rows.append((box, q["text"], 1.0))
    boxes = bc.to_page_boxes(rows, 0, colno, page)
    lines = bc.line_merge(boxes)  # A1-25 identity_lines in caller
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
                    a["x0"] = min(a["x0"], b["x0"]); a["y0"] = min(a["y0"], b["y0"])
                    a["x1"] = max(a["x1"], b["x1"]); a["y1"] = max(a["y1"], b["y1"])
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", type=int, default=8)
    args = ap.parse_args()
    tasks_map = json.loads((BASE / "tasks.json").read_text(encoding="utf8"))
    images = tasks_map[str(args.task)]
    bc = load_module(PROJ / "scripts/A1-11/build_candidates.py", "bc_a11")
    bc.line_merge = lambda boxes: [
        dict(x0=b["x0"], y0=b["y0"], x1=b["x1"], y1=b["y1"], text=b["text"],
             column=b["column"], page=b["page"], kind="text", score=b["score"])
        for b in sorted(boxes, key=lambda z: (z["y0"], z["x0"]))
    ]
    bcs = load_module(PROJ / "scripts/A1-23/build_candidates_snap.py", "bcs_a23")
    v6 = load_module(PROJ / "scripts/A1-06/split_images_v6.py", "v6_a67")

    tdir = OUT / "candidates" / f"t{args.task}"
    tdir.mkdir(parents=True, exist_ok=True)
    blocks = []
    furniture = []
    for pi, name in enumerate(images, 1):
        im = Image.open(INPUT / name).convert("RGB")
        ocr_doc = json.loads((OCR_DIR / f"t{args.task}_p{pi}_loc.json").read_text(encoding="utf8"))
        qlines = []
        for ln in ocr_doc["lines"]:
            x0, y0, x1, y1 = ln["bbox_px"]
            if x1 - x0 < 2 or y1 - y0 < 2:
                continue
            qlines.append(dict(x0=x0, y0=y0, x1=x1, y1=y1, text=ln["text"]))
        hs = sorted(y1 - y0 for q in qlines if len(q["text"].strip()) > 2)
        font = int(np.median(hs)) if hs else 28
        page_blocks = build_page_blocks(bc, bcs, v6, im, qlines, font, pi)
        page_blocks, sf_stats, dropped = bcs.split_absorb_furniture(im, page_blocks)
        for r in dropped:
            furniture.append(dict(page=pi, bbox=[int(r[0]), int(r[1]), int(r[2]), int(r[3])]))
        page_blocks.sort(key=lambda b: (b["y0"], b["x0"]))
        for b in page_blocks:
            b["id"] = f"B{len(blocks) + 1}"
            blocks.append(b)
        bcs.snap_blocks_to_ink(im, page_blocks)
        for b in page_blocks:
            b.pop("_font", None)
    # draw annotated pages for VLM grouping
    for pi, name in enumerate(images, 1):
        im = Image.open(INPUT / name).convert("RGB")
        bc.annotate(im, [b for b in blocks if b["page"] == pi], tdir / f"page{pi}_annot.jpg")
    doc = dict(task=args.task, images=images, blocks=blocks, furniture=furniture,
               source_engine="qwen3.5-ocr", mode="direct_blocks_no_columns",
               line_merge=False, residual_attach=False, column_split=False)
    (tdir / "blocks.json").write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf8")
    print(f"T{args.task}: blocks={len(blocks)} text={sum(b['kind']=='text' for b in blocks)} figs={sum(b['kind']=='figure' for b in blocks)}")
    for b in blocks:
        if b["page"] == 1 and (b["y0"] < 320 or b["y0"] > 1430):
            print(b["id"], b["kind"], [b["x0"], b["y0"], b["x1"], b["y1"]], repr(b.get("text", "")[:45]))


if __name__ == "__main__":
    main()