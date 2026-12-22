"""A1-11 candidate block generator (OCR + image residual regions).

For each of the 3 validation Tasks (pilot4_v3, 4 pages):
  1. run RapidOCR per column (via frozen v6 layout; same OCR cache)
  2. merge OCR rows on the same text line into one candidate block
  3. residual ink not covered by OCR boxes: attach small/near-line fragments to that
     text block, otherwise merge into a 'figure' candidate region
Outputs per-task blocks.json (B1..Bn with page/column/bbox/kind/text) and
annotated page images with block IDs drawn.
No reference labels are used.
"""
import importlib.util
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
PROJ = HERE.parents[1]
DATA = PROJ / "data/A1-11"
INPUT = DATA / "input"
OUT = DATA / "candidates"
V6 = PROJ / "scripts/A1-06/split_images_v6.py"
CACHE = DATA / "ocr_cache"
TASKS = {
    1: ["t1-page1.jpg"],
    2: ["t2-page1.jpg", "t2-page2.jpg"],
    3: ["t3-page1.jpg"],
}


def load_v6():
    spec = importlib.util.spec_from_file_location("v6_for_candidates", V6)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.CACHE = CACHE
    return mod


def to_page_boxes(rows, l, colno, page):
    out = []
    for q, t, c in rows:
        xs = [p[0] for p in q]
        ys = [p[1] for p in q]
        out.append(dict(x0=int(round(l + min(xs))), y0=int(round(min(ys))),
                        x1=int(round(l + max(xs))), y1=int(round(max(ys))),
                        text=str(t), score=float(c), column=colno, page=page))
    return out


def line_merge(boxes):
    boxes.sort(key=lambda b: (b["y0"], b["x0"]))
    lines = []
    for b in boxes:
        h = max(1, b["y1"] - b["y0"])
        placed = False
        for ln in lines:
            ov = min(ln["y1"], b["y1"]) - max(ln["y0"], b["y0"])
            # same visual line AND horizontally near: a far-apart box (e.g. a figure
            # axis label sitting at the same height as an options row) must stay separate
            gap = max(0, max(ln["x0"], b["x0"]) - min(ln["x1"], b["x1"]))
            gap_max = 2.0 * max(h, max(1, ln["y1"] - ln["y0"]))
            if ov > 0.55 * min(max(1, ln["y1"] - ln["y0"]), h) and gap <= gap_max:
                ln["x0"] = min(ln["x0"], b["x0"])
                ln["y0"] = min(ln["y0"], b["y0"])
                ln["x1"] = max(ln["x1"], b["x1"])
                ln["y1"] = max(ln["y1"], b["y1"])
                ln["parts"].append((b["x0"], b["text"]))
                placed = True
                break
        if not placed:
            lines.append(dict(x0=b["x0"], y0=b["y0"], x1=b["x1"], y1=b["y1"],
                              parts=[(b["x0"], b["text"])], column=b["column"], page=b["page"],
                              kind="text", score=b["score"]))
    for ln in lines:
        ln["text"] = " ".join(t for x, t in sorted(ln["parts"]))
        ln.pop("parts", None)
    return lines


def build_page(im, l, r, mask, rows, font, page, colno):
    boxes = to_page_boxes(rows, l, colno, page)
    lines = line_merge(boxes)
    orig = [dict(x0=ln["x0"], y0=ln["y0"], x1=ln["x1"], y1=ln["y1"]) for ln in lines]
    # residual ink after removing OCR text pixels
    cm = mask.copy()
    Hc, Wc = cm.shape
    for q, t, c in rows:
        xs = [p[0] for p in q]
        ys = [p[1] for p in q]
        x0 = max(0, int(min(xs)) - 2)
        y0 = max(0, int(min(ys)) - 2)
        x1 = min(Wc, int(max(xs)) + 3)
        y1 = min(Hc, int(max(ys)) + 3)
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
        bx0 = l + xx + int(xs.min())
        bx1 = l + xx + int(xs.max()) + 1
        by0 = yy + int(ys.min())
        by1 = yy + int(ys.max()) + 1
        ink = len(xs)
        attached = False
        # attach only small residual fragments close to an ORIGINAL text line box;
        # never use already-expanded line boxes (prevents cross-line cascade).
        if (by1 - by0) <= int(1.8 * font) and ink <= 3 * font * font:
            best = None
            for li, ln in enumerate(orig):
                pad_x = max(4, int(0.45 * font))
                pad_y = max(4, int(0.55 * font))
                hov = not (bx1 + pad_x < ln["x0"] or bx0 - pad_x > ln["x1"])
                if not hov:
                    continue
                if by1 < ln["y0"] - pad_y or by0 > ln["y1"] + pad_y:
                    continue
                vdist = max(0, max(ln["y0"] - by1, by0 - ln["y1"]))
                if best is None or vdist < best[0]:
                    best = (vdist, li)
            if best is not None:
                ln = lines[best[1]]
                ln["x0"] = min(ln["x0"], bx0); ln["x1"] = max(ln["x1"], bx1)
                ln["y0"] = min(ln["y0"], by0); ln["y1"] = max(ln["y1"], by1)
                attached = True
        if not attached:
            figs.append(dict(x0=bx0, y0=by0, x1=bx1, y1=by1, ink=ink, column=colno, page=page,
                             kind="figure", text="[图示/非文字区域]", score=0.0))
    # merge nearby figure regions within the same column
    merged = True
    gap = int(font * 0.8)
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
    for f in figs:
        f.pop("ink", None)
    return lines + figs


def annotate(im, blocks, out_path):
    ann = im.convert("RGB").copy()
    d = ImageDraw.Draw(ann)
    try:
        font = ImageFont.truetype("C:/Windows/Fonts/arialbd.ttf", 20)
    except Exception:
        font = ImageFont.load_default()
    for b in blocks:
        color = (20, 90, 220) if b["kind"] == "text" else (220, 70, 20)
        x0, y0, x1, y1 = b["x0"], b["y0"], b["x1"], b["y1"]
        d.rectangle((x0, y0, x1, y1), outline=color, width=2)
        label = b["id"]
        tw = max(1, d.textlength(label, font=font))
        th = 20
        ty = max(0, y0 - th - 2)
        d.rectangle((x0, ty, x0 + tw + 8, ty + th + 2), fill=(255, 255, 255), outline=color)
        d.text((x0 + 3, ty + 1), label, fill=color, font=font)
    ann.save(out_path, quality=91)


def main():
    if not (DATA / "input").exists():
        raise SystemExit("missing data/A1-11/input")
    OUT.mkdir(parents=True, exist_ok=True)
    v6 = load_v6()
    overview = []
    for ti, imgs in TASKS.items():
        tdir = OUT / f"t{ti}"
        tdir.mkdir(parents=True, exist_ok=True)
        blocks = []
        pages = []
        for pi, name in enumerate(imgs, 1):
            im = Image.open(INPUT / name).convert("RGB")
            page_blocks = []
            for ci, (l, r, mask, rows) in enumerate(v6.layout(im, page=pi), 1):
                font = v6.font_size(rows) or 28
                page_blocks += build_page(im, l, r, mask, rows, font, pi, ci)
            page_blocks.sort(key=lambda b: (b["column"], b["y0"], b["x0"]))
            for b in page_blocks:
                b["id"] = f"B{len(blocks) + 1}"
                blocks.append(b)
            pages.append(name)
        # annotated page images with the global block IDs of this task
        for pi, name in enumerate(imgs, 1):
            im = Image.open(INPUT / name).convert("RGB")
            annotate(im, [b for b in blocks if b["page"] == pi], tdir / f"page{pi}_annot.jpg")
        doc = dict(task=ti, images=pages, blocks=blocks)
        (tdir / "blocks.json").write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf8")
        n_text = sum(b["kind"] == "text" for b in blocks)
        n_fig = len(blocks) - n_text
        print(f"T{ti}: pages={len(imgs)} blocks={len(blocks)} (text={n_text}, figure={n_fig})", flush=True)
        overview.append(dict(task=ti, pages=len(imgs), blocks=len(blocks), text=n_text, figure=n_fig))
    (OUT / "overview.json").write_text(json.dumps(overview, ensure_ascii=False, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
