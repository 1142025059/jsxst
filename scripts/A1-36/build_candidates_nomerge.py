"""A1-25: candidate blocks WITHOUT rule-based line_merge and WITHOUT residual-ink attach.

Same pipeline as A1-23/build_candidates_snap.py (Qwen OCR rows -> residual figure regions
-> cross-column tail merge -> page-furniture cleanup -> snap to ink -> B1..Bn ids), with
changes requested by the user (2026-12-20):
  * `line_merge` is removed: every OCR line box becomes its own candidate text block and
    is handed to the VLM grouping stage directly (the VLM decides which lines belong to
    which question). Previously line_merge cascaded same-visual-line boxes (margin text
    "答"/"准考证号", neighbour-column lines, next question's first line) into one block
    and the error propagated through grouping / postprocess.
  * the A1-11 `build_page` residual-ink "attach small residual fragment to nearest OCR
    line" rule is removed (`build_page_no_attach` below): residual ink components are
    emitted as 'figure' blocks (small blocks) and the VLM grouping stage decides their
    ownership (or ignores them). Rule-based ownership was wrong on T8 p2 where Q12's
    answer line + triangle was closer to Q13's first line (vdist 4.8 vs 23.0) and got
    absorbed into Q13.

Candidate generation uses image + OCR outputs only; no reference labels.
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
INPUT = PROJ / "data/A1-36/input"
OUTBASE = PROJ / "data/A1-36"
TASKS = {}


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def identity_lines(boxes):
    """A1-25 replacement for A1-11 line_merge: keep every OCR box as its own text block."""
    boxes = sorted(boxes, key=lambda b: (b["y0"], b["x0"]))
    return [dict(x0=b["x0"], y0=b["y0"], x1=b["x1"], y1=b["y1"], text=b["text"],
                 column=b["column"], page=b["page"], kind="text", score=b["score"])
            for b in boxes]


def build_page_no_attach(bc, im, l, r, mask, rows, font, page, colno):
    """A1-11 build_page with the residual-ink 'attach to nearest OCR line' rule removed.

    All residual ink components (>=12 px) become 'figure' blocks (small blocks); nearby
    figures within the same column are merged with the same 0.8*font gap as A1-11.
    Ownership is left to the VLM grouping stage (or IGN / furniture cleanup).
    """
    boxes = bc.to_page_boxes(rows, l, colno, page)
    lines = bc.line_merge(boxes)  # A1-25: identity_lines -> every OCR row is its own block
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
        figs.append(dict(x0=bx0, y0=by0, x1=bx1, y1=by1, ink=ink, column=colno, page=page,
                         kind="figure", text="[图示/非文字区域]", score=0.0))
    # merge nearby figure regions within the same column (same as A1-11)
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


def layout_no_ocr(v6, im):
    """Same column layout/mask as v6.layout, without the unused RapidOCR calls.

    A1-36 feeds qwen3.5-ocr line boxes into candidate generation; the rows returned by
    v6.layout() come from a separate RapidOCR run and are discarded by the caller. The
    mask and column split only depend on the grayscale threshold + margin cleanup, so
    skipping RapidOCR leaves candidate blocks unchanged while avoiding CPU OCR latency.
    """
    mask0 = np.array(im.convert('L')) < 170
    mask, _cleared = v6.clean_margin(mask0)
    for l, r in v6.columns(mask):
        yield l, r, mask[:, l:r]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", default="qwen3.5-ocr")
    ap.add_argument("--tag", default="candidates")
    args = ap.parse_args()
    global TASKS
    if not TASKS:
        TASKS = {int(k): v for k, v in json.loads((OUTBASE / "tasks.json").read_text(encoding="utf8")).items()}
    bc = load_module(PROJ / "scripts/A1-11/build_candidates.py", "bc_a11")
    bc.line_merge = identity_lines  # A1-25: no rule-based line merge
    bcs = load_module(PROJ / "scripts/A1-23/build_candidates_snap.py", "bcs_a23")
    v6 = load_module(PROJ / "scripts/A1-06/split_images_v6.py", "v6_a125")
    ocr_dir = OUTBASE / "ocr_qwen35"
    out_root = OUTBASE / args.tag
    out_root.mkdir(parents=True, exist_ok=True)
    overview = []
    snap_report = []
    stats_tot = dict(split=0, absorbed=0, furniture=0)
    for ti, imgs in TASKS.items():
        tdir = out_root / f"t{ti}"; tdir.mkdir(parents=True, exist_ok=True)
        blocks = []
        fix = []
        furniture = []
        for pi, name in enumerate(imgs, 1):
            im = Image.open(INPUT / name).convert("RGB")
            ocr_doc = json.loads((ocr_dir / f"t{ti}_p{pi}_loc.json").read_text(encoding="utf8"))
            qlines = []
            for ln in ocr_doc["lines"]:
                x0, y0, x1, y1 = ln["bbox_px"]
                if x1 - x0 < 2 or y1 - y0 < 2:
                    continue
                qlines.append(dict(x0=x0, y0=y0, x1=x1, y1=y1, text=ln["text"]))
            layout_cols = list(layout_no_ocr(v6, im))
            page_blocks = []
            page_fonts = []
            for ci, (l, r, mask) in enumerate(layout_cols, 1):
                rows = []
                for q in qlines:
                    # assign by maximum horizontal overlap with the column
                    ov = max(0.0, min(q["x1"], r) - max(q["x0"], l))
                    if ov < 0.5 * (q["x1"] - q["x0"]):
                        continue
                    bx0, bx1 = max(l, q["x0"]), min(r, q["x1"])
                    by0, by1 = max(0, q["y0"]), min(im.height, q["y1"])
                    if bx1 - bx0 < 2 or by1 - by0 < 2:
                        continue
                    box = [[bx0 - l, by0], [bx1 - l, by0], [bx1 - l, by1], [bx0 - l, by1]]
                    rows.append((box, q["text"], 1.0))
                font = v6.font_size(rows) or 28
                page_fonts.append(font)
                nb = build_page_no_attach(bc, im, l, r, mask, rows, font, pi, ci)
                for bb in nb:
                    bb["_font"] = font
                page_blocks += nb
            page_blocks, n_tail = bcs.merge_cross_column_text_tails(
                page_blocks, qlines, [(l, r) for l, r, _ in layout_cols], min(page_fonts) if page_fonts else 28)
            page_blocks, sf_stats, dropped = bcs.split_absorb_furniture(im, page_blocks)
            for r in dropped:
                furniture.append(dict(page=pi, bbox=[int(r[0]), int(r[1]), int(r[2]), int(r[3])]))
            stats_tot["split"] += sf_stats["split"]; stats_tot["absorbed"] += sf_stats["absorbed"]; stats_tot["furniture"] += sf_stats["furniture"]
            page_blocks.sort(key=lambda b: (b["column"], b["y0"], b["x0"]))
            for b in page_blocks:
                b["id"] = f"B{len(blocks) + 1}"
                blocks.append(b)
            old_map = bcs.snap_blocks_to_ink(im, page_blocks)
            for b in page_blocks:
                if id(b) in old_map:
                    fix.append(dict(page=pi, id=b["id"], old=old_map[id(b)], new=[b["x0"], b["y0"], b["x1"], b["y1"]]))
                b.pop("_font", None)
        for pi, name in enumerate(imgs, 1):
            im = Image.open(INPUT / name).convert("RGB")
            bc.annotate(im, [b for b in blocks if b["page"] == pi], tdir / f"page{pi}_annot.jpg")
        doc = dict(task=ti, images=list(imgs), blocks=blocks, furniture=furniture,
                   source_engine=args.engine, line_merge=False, residual_attach=False)
        (tdir / "blocks.json").write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf8")
        n_text = sum(b["kind"] == "text" for b in blocks)
        n_fig = len(blocks) - n_text
        print(f"T{ti}: blocks={len(blocks)} (text={n_text}, figure={n_fig}) snapped={len(fix)}", flush=True)
        overview.append(dict(task=ti, pages=len(imgs), blocks=len(blocks), text=n_text, figure=n_fig, snapped=len(fix)))
        snap_report.append(dict(task=ti, fixes=fix))
    (out_root / "overview.json").write_text(json.dumps(overview, ensure_ascii=False, indent=2), encoding="utf8")
    (out_root / "snap_report.json").write_text(json.dumps(snap_report, ensure_ascii=False, indent=2), encoding="utf8")
    (out_root / "cleanup_stats.json").write_text(json.dumps(stats_tot, ensure_ascii=False, indent=2), encoding="utf8")
    print("cleanup stats", stats_tot)
    print("saved", out_root)


if __name__ == "__main__":
    main()