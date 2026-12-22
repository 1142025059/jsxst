"""A1-26: candidate blocks from connected-component analysis + rules (NO OCR).

Idea (user 2026-12-20): geometry comes from ink, ownership comes from the VLM.
Every candidate block is derived purely from image ink (no OCR text / no OCR bbox):
  1. ink mask = gray < 170; page-edge binding lines cleared by A1-06 clean_margin;
     columns from A1-06 columns() (projection gaps, no OCR);
  2. per column: cv2 connected components; estimate font = median glyph height;
  3. rule classification of components:
       noise   : area < 12 px                    -> dropped
       hr      : long thin horizontal stroke     -> figure-like block (ruling/underline/fraction/answer line)
       vr      : long thin vertical stroke       -> figure-like block (brace / column separator / grid line)
       big     : tall+wide component (h>1.8f & w>0.6f & area>1.2 f^2) -> figure-like block (diagram part)
       glyph   : everything else
  4. glyphs are clustered into text-line blocks by rules:
       same-row  : vertical overlap >= 0.45 * min(h) and horizontal gap <= 1.0 * font
       near-sup  : horizontal gap <= 0.45 * font and vertical gap <= 0.35 * font
                   (keeps superscripts / subscripts / fraction bars attached to their base glyph)
  5. figure-like components (hr/vr/big) are merged when their gap <= 0.8 * font (grid lines etc.);
  6. B1..Bn ids per task, page annotation images, blocks.json / overview.json / rule_stats.json.

No OCR, no reference labels, no line_merge, no residual-attach, no snap.
"""
import argparse
import importlib.util
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
PROJ = HERE.parents[1]
INPUT = PROJ / "data/A1-24/input"
OUTBASE = PROJ / "data/A1-26"
TASKS = {}

INK_THR = 170
MIN_AREA = 12
GAP_SAME_ROW = 1.0        # * font
GAP_SUP_H = 0.45          # * font
GAP_SUP_V = 0.35          # * font
HR_LEN = 2.5              # * font (w >= HR_LEN*f)
HR_THICK = 0.35           # * font (h <= HR_THICK*f)
VR_LEN = 2.5
VR_THICK = 0.35
BIG_H = 1.8               # * font
BIG_AREA = 1.2            # * font^2
FIG_MERGE_GAP = 0.8       # * font


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def page_layout(im, v6):
    """Column split without OCR: v6.clean_margin + v6.columns on the ink mask."""
    mask0 = np.array(im.convert("L")) < INK_THR
    mask, cleared = v6.clean_margin(mask0)
    cols = []
    for l, r in v6.columns(mask):
        cols.append((int(l), int(r), mask[:, l:r]))
    return cols, cleared


def estimate_font(mask):
    """Line-height proxy: median height of horizontal ink bands (rows with >=3 ink px, gap <=2)."""
    rs = mask.sum(axis=1)
    act = rs >= 3
    hs, s, gap = [], None, 0
    e = 0
    for y, v in enumerate(act):
        if v:
            if s is None:
                s = y
            e = y; gap = 0
        elif s is not None:
            gap += 1
            if gap > 2:
                hs.append(e + 1 - s); s = None; gap = 0
    if s is not None:
        hs.append(e + 1 - s)
    hs = [h for h in hs if 8 <= h <= 120]
    if not hs:
        return 28
    med = float(np.median(hs))
    # text lines dominate; cap by the lower half if a page is full of big figures
    hs2 = [h for h in hs if h <= 1.6 * med] or hs
    return max(14, min(90, int(np.median(hs2))))


def column_blocks(submask, l, page, colno):
    """CC analysis + rules on one column -> (text_blocks, figure_blocks, stats)."""
    H, Wc = submask.shape
    n, lab, st, _ = cv2.connectedComponentsWithStats(np.ascontiguousarray(submask.astype("uint8")), connectivity=8)
    font = estimate_font(submask)
    comps, noise = [], 0
    for i in range(1, n):
        x, y, w, h, a = [int(v) for v in st[i]]
        if a < MIN_AREA:
            noise += 1
            continue
        comps.append(dict(li=i, x0=x, y0=y, x1=x + w, y1=y + h, w=w, h=h, area=a))

    glyph_ids, figs = [], []
    n_hr = n_vr = n_big = 0
    for c in comps:
        if c["w"] >= HR_LEN * font and c["h"] <= HR_THICK * font:
            figs.append(c); n_hr += 1
        elif c["h"] >= VR_LEN * font and c["w"] <= VR_THICK * font:
            figs.append(c); n_vr += 1
        elif c["h"] > BIG_H * font and c["w"] > 0.6 * font and c["area"] > BIG_AREA * font * font:
            figs.append(c); n_big += 1
        else:
            glyph_ids.append(c["li"])
    # glyph mask (only glyph components) -> rectangular dilation -> line-level clusters
    gmask = np.isin(lab, glyph_ids).astype("uint8")
    kh = max(3, int(round(0.18 * font)))
    kw = max(7, int(round(0.95 * font)))
    dil = cv2.dilate(gmask, np.ones((kh, kw), dtype="uint8"))
    nc, clab, cst, _ = cv2.connectedComponentsWithStats(dil, connectivity=8)
    text_blocks = []
    n_dot = 0
    for i in range(1, nc):
        sub = (clab == i) & (gmask > 0)
        ys, xs = np.nonzero(sub)
        if len(xs) < MIN_AREA:
            continue
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        # isolated small dot (halftone margin pattern / speck) -> noise, not a block
        if (x1 - x0) < 0.4 * font and (y1 - y0) < 0.4 * font:
            n_dot += 1
            continue
        text_blocks.append(dict(x0=l + x0, y0=y0, x1=l + x1, y1=y1, ink=int(len(xs)),
                                column=colno, page=page, kind="text", text="[连通域文本块]", score=0.0))
    # merge nearby figure comps (same column)
    gap = FIG_MERGE_GAP * font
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
                    a["area"] += b["area"]
                    figs.pop(j)
                    merged = True
                    break
            if merged:
                break
    fig_blocks = []
    for f in figs:
        fig_blocks.append(dict(x0=l + f["x0"], y0=f["y0"], x1=l + f["x1"], y1=f["y1"], ink=f["area"],
                               column=colno, page=page, kind="figure", text="[图示/非文字区域]", score=0.0))
    stats = dict(font=font, cc=n - 1, noise=noise, dots=n_dot, glyphs=len(glyph_ids), n_hr=n_hr, n_vr=n_vr,
                 n_big=n_big, text_blocks=len(text_blocks), figure_blocks=len(fig_blocks), kh=kh, kw=kw)
    return text_blocks, fig_blocks, stats


def page_cleanup(page_blocks, page_w, font):
    """Page-level rules: drop border/dotted-line slivers and vertical margin-text strips.

    - sliver: min(w,h) <= 0.12*font and max(w,h) >= 0.8*font (dotted border bits, rules);
    - vertical margin text: >=3 small char-like blocks stacked in x within 0.8*font,
      vertical span >= 2.5*font, lying in the page left/right band (x1 <= 0.13*W or x0 >= 0.87*W).
    """
    keep, dropped_sliver, margin_cand = [], 0, []
    for b in page_blocks:
        w, h = b["x1"] - b["x0"], b["y1"] - b["y0"]
        if min(w, h) <= 0.12 * font and max(w, h) >= 0.8 * font:
            dropped_sliver += 1
            continue
        in_band = (b["x1"] <= 0.13 * page_w or b["x0"] >= 0.87 * page_w)
        if in_band and w <= 2.4 * font and h <= 2.4 * font:
            margin_cand.append(b)
        else:
            keep.append(b)
    margin_drop = set()
    stacks = []
    for b in sorted(margin_cand, key=lambda x: (x["x0"] + x["x1"]) / 2):
        xc = (b["x0"] + b["x1"]) / 2
        placed = False
        for st in stacks:
            if abs(xc - st["xc"]) <= 0.8 * font:
                st["items"].append(b); st["xc"] = sum((i["x0"] + i["x1"]) / 2 for i in st["items"]) / len(st["items"])
                placed = True
                break
        if not placed:
            stacks.append(dict(xc=xc, items=[b]))
    for st in stacks:
        ys = [i["y0"] for i in st["items"]]; ye = [i["y1"] for i in st["items"]]
        if len(st["items"]) >= 3 and (max(ye) - min(ys)) >= 2.5 * font:
            for i in st["items"]:
                margin_drop.add(id(i))
    out = [b for b in keep + margin_cand if id(b) not in margin_drop]
    return out, dict(dropped_sliver=dropped_sliver, dropped_margin_text=len(margin_drop))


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
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="candidates")
    args = ap.parse_args()
    global TASKS
    if not TASKS:
        TASKS = {int(k): v for k, v in json.loads((OUTBASE / "tasks.json").read_text(encoding="utf8")).items()}
    v6 = load_module(PROJ / "scripts/A1-06/split_images_v6.py", "v6_a126")
    out_root = OUTBASE / args.tag
    out_root.mkdir(parents=True, exist_ok=True)
    overview, rule_stats = [], []
    for ti, imgs in TASKS.items():
        tdir = out_root / f"t{ti}"; tdir.mkdir(parents=True, exist_ok=True)
        blocks = []
        page_stats = []
        for pi, name in enumerate(imgs, 1):
            im = Image.open(INPUT / name).convert("RGB")
            cols, cleared = page_layout(im, v6)
            page_blocks = []
            for ci, (l, r, submask) in enumerate(cols, 1):
                tb, fb, stt = column_blocks(submask, l, pi, ci)
                page_blocks += tb + fb
                page_stats.append(dict(page=pi, column=ci, l=l, r=r, cleared_cols=len(cleared), **stt))
            page_blocks.sort(key=lambda b: (b["column"], b["y0"], b["x0"]))
            pfonts = [ps["font"] for ps in page_stats if ps.get("page") == pi and "font" in ps]
            pf = int(np.median(pfonts)) if pfonts else 28
            page_blocks, cln = page_cleanup(page_blocks, im.width, pf)
            page_stats.append(dict(page=pi, column=0, cleanup=cln))
            for b in page_blocks:
                b["id"] = f"B{len(blocks) + 1}"
                blocks.append(b)
        for pi, name in enumerate(imgs, 1):
            im = Image.open(INPUT / name).convert("RGB")
            annotate(im, [b for b in blocks if b["page"] == pi], tdir / f"page{pi}_annot.jpg")
        doc = dict(task=ti, images=list(imgs), blocks=blocks,
                   source="cc_rules (no OCR): connected components + rule clustering into line blocks; figures/rules merged by gap",
                   params=dict(INK_THR=INK_THR, MIN_AREA=MIN_AREA, GAP_SAME_ROW=GAP_SAME_ROW, GAP_SUP_H=GAP_SUP_H,
                               GAP_SUP_V=GAP_SUP_V, HR_LEN=HR_LEN, HR_THICK=HR_THICK, VR_LEN=VR_LEN,
                               VR_THICK=VR_THICK, BIG_H=BIG_H, BIG_AREA=BIG_AREA, FIG_MERGE_GAP=FIG_MERGE_GAP))
        (tdir / "blocks.json").write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf8")
        n_text = sum(b["kind"] == "text" for b in blocks)
        n_fig = len(blocks) - n_text
        print(f"T{ti}: blocks={len(blocks)} (text={n_text}, figure={n_fig}) pages={len(imgs)}", flush=True)
        overview.append(dict(task=ti, pages=len(imgs), blocks=len(blocks), text=n_text, figure=n_fig))
        rule_stats.append(dict(task=ti, pages=page_stats))
    (out_root / "overview.json").write_text(json.dumps(overview, ensure_ascii=False, indent=2), encoding="utf8")
    (out_root / "rule_stats.json").write_text(json.dumps(rule_stats, ensure_ascii=False, indent=2), encoding="utf8")
    print("saved", out_root)


if __name__ == "__main__":
    main()