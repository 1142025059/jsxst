"""A1-21: A1-19 snap refined: components with 0.2<=coverage<0.5 by winning text block also snap when horizontally contained (x-overlap>=0.5) and vertically adjacent (y-overlap>0); fixes subscript/descent tails cut by line box.

Same A1-11 candidate logic (line merge + residual figure regions + annotation),
swapping only the OCR line source. Candidate generation uses image + Qwen OCR
outputs only; no reference labels.
"""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

from PIL import Image
import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
PROJ = HERE.parents[1]
INPUT = PROJ / "data/A1-21/input"
OUTBASE = PROJ / "data/A1-21"
TASKS = {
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


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def snap_blocks_to_ink(im, page_blocks, min_frac=0.5, cap_ratio=0.75):
    """Ink-aware bbox snap: each ink connected component that lies >=min_frac inside one
    text block extends that block's bbox to the component's full extent (per-edge cap
    cap_ratio*font to avoid runaway growth). Returns dict id(block) -> old bbox."""
    gray = np.array(im.convert("L"))
    ink = (gray < 170).astype("uint8")
    n, lab, st, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    texts = [b for b in page_blocks if b["kind"] == "text"]
    old = {}
    if not texts or n <= 1:
        return old
    # ownership competes across ALL blocks (text + figure) so figure components are
    # not stolen by wide text-line boxes; only text blocks get expanded.
    owners_pool = page_blocks
    areas = {id(b): max(1, (b["x1"] - b["x0"]) * (b["y1"] - b["y0"])) for b in owners_pool}
    for cid in range(1, n):
        cx, cy, cw, ch, ca = [int(v) for v in st[cid]]
        if ca < 3:
            continue
        best_cnt, best_b = 0, None
        for b in owners_pool:
            xa, ya, xb, yb = max(cx, b["x0"]), max(cy, b["y0"]), min(cx + cw, b["x1"]), min(cy + ch, b["y1"])
            if xb <= xa or yb <= ya:
                continue
            cnt = int((lab[ya:yb, xa:xb] == cid).sum())
            if cnt <= 0:
                continue
            if cnt > best_cnt or (cnt == best_cnt and best_b is not None and areas[id(b)] < areas[id(best_b)]):
                best_cnt, best_b = cnt, b
        if best_b is None or best_b["kind"] != "text":
            continue
        ratio = best_cnt / ca
        if ratio < min_frac:
            # sub-line components (subscripts, fraction tails) often have <50% pixels
            # inside a tight OCR line box; accept if horizontally inside (>=0.5) and
            # vertically touching (>=1 row) the winning text block.
            b0 = best_b
            xov = max(0, min(cx + cw, b0["x1"]) - max(cx, b0["x0"])) / max(1, cw)
            yov = min(cy + ch, b0["y1"]) - max(cy, b0["y0"])
            if not (ratio >= 0.2 and xov >= 0.5 and yov > 0):
                continue
        ys, xs = np.where(lab[cy:cy + ch, cx:cx + cw] == cid)
        if len(xs) == 0:
            continue
        bx0, by0 = cx + int(xs.min()), cy + int(ys.min())
        bx1, by1 = cx + int(xs.max()) + 1, cy + int(ys.max()) + 1
        b = best_b
        f = float(b.get("_font", 36))
        cap = max(6, int(round(cap_ratio * f)))
        nx0 = max(b["x0"] - cap, min(b["x0"], bx0))
        ny0 = max(b["y0"] - cap, min(b["y0"], by0))
        nx1 = min(b["x1"] + cap, max(b["x1"], bx1))
        ny1 = min(b["y1"] + cap, max(b["y1"], by1))
        if (nx0, ny0, nx1, ny1) != (b["x0"], b["y0"], b["x1"], b["y1"]):
            if id(b) not in old:
                old[id(b)] = [b["x0"], b["y0"], b["x1"], b["y1"]]
            b["x0"], b["y0"], b["x1"], b["y1"] = int(nx0), int(ny0), int(nx1), int(ny1)
    return old


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", default="qwen3.5-ocr")
    ap.add_argument("--tag", default="candidates")
    args = ap.parse_args()
    bc = load_module(PROJ / "scripts/A1-11/build_candidates.py", "bc_a11")
    v6 = load_module(PROJ / "scripts/A1-06/split_images_v6.py", "v6_a13")
    v6.CACHE = PROJ / "data/A1-05/ocr_cache"
    ocr_dir = OUTBASE / "ocr_qwen35"
    out_root = OUTBASE / args.tag
    out_root.mkdir(parents=True, exist_ok=True)
    overview = []
    snap_report = []
    for ti, imgs in TASKS.items():
        tdir = out_root / f"t{ti}"; tdir.mkdir(parents=True, exist_ok=True)
        blocks = []
        fix = []
        for pi, name in enumerate(imgs, 1):
            im = Image.open(INPUT / name).convert("RGB")
            ocr_doc = json.loads((ocr_dir / f"t{ti}_p{pi}_loc.json").read_text(encoding="utf8"))
            qlines = []
            for ln in ocr_doc["lines"]:
                x0, y0, x1, y1 = ln["bbox_px"]
                if x1 - x0 < 2 or y1 - y0 < 2:
                    continue
                qlines.append(dict(x0=x0, y0=y0, x1=x1, y1=y1, text=ln["text"]))
            layout_cols = [(l, r, mask, rows) for l, r, mask, rows in v6.layout(im, page=pi)]
            col_bounds = [(l, r) for l, r, _, _ in layout_cols]
            page_blocks = []
            for ci, (l, r, mask, _rows) in enumerate(layout_cols, 1):
                cw = max(1, r - l)
                rows = []
                for q in qlines:
                    # assign by maximum horizontal overlap with the column
                    ov = max(0.0, min(q["x1"], r) - max(q["x0"], l))
                    if ov < 0.5 * max(1.0, min(q["x0"] - l + q["x1"] - l, 2 * cw) / 2.0 if False else (q["x1"] - q["x0"])):
                        continue
                    if ov < 0.5 * (q["x1"] - q["x0"]):
                        continue
                    bx0, bx1 = max(l, q["x0"]), min(r, q["x1"])
                    by0, by1 = max(0, q["y0"]), min(im.height, q["y1"])
                    if bx1 - bx0 < 2 or by1 - by0 < 2:
                        continue
                    box = [[bx0 - l, by0], [bx1 - l, by0], [bx1 - l, by1], [bx0 - l, by1]]
                    rows.append((box, q["text"], 1.0))
                font = v6.font_size(rows) or 28
                nb = bc.build_page(im, l, r, mask, rows, font, pi, ci)
                for bb in nb:
                    bb["_font"] = font
                page_blocks += nb
            page_blocks.sort(key=lambda b: (b["column"], b["y0"], b["x0"]))
            for b in page_blocks:
                b["id"] = f"B{len(blocks) + 1}"
                blocks.append(b)
            old_map = snap_blocks_to_ink(im, page_blocks)
            for b in page_blocks:
                if id(b) in old_map:
                    fix.append(dict(page=pi, id=b["id"], old=old_map[id(b)], new=[b["x0"], b["y0"], b["x1"], b["y1"]]))
                b.pop("_font", None)
        for pi, name in enumerate(imgs, 1):
            im = Image.open(INPUT / name).convert("RGB")
            bc.annotate(im, [b for b in blocks if b["page"] == pi], tdir / f"page{pi}_annot.jpg")
        doc = dict(task=ti, images=list(imgs), blocks=blocks, source_engine=args.engine)
        (tdir / "blocks.json").write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf8")
        n_text = sum(b["kind"] == "text" for b in blocks)
        n_fig = len(blocks) - n_text
        print(f"T{ti}: blocks={len(blocks)} (text={n_text}, figure={n_fig}) snapped={len(fix)}", flush=True)
        overview.append(dict(task=ti, pages=len(imgs), blocks=len(blocks), text=n_text, figure=n_fig, snapped=len(fix)))
        snap_report.append(dict(task=ti, fixes=fix))
    (out_root / "overview.json").write_text(json.dumps(overview, ensure_ascii=False, indent=2), encoding="utf8")
    (out_root / "snap_report.json").write_text(json.dumps(snap_report, ensure_ascii=False, indent=2), encoding="utf8")
    print("saved", out_root)


if __name__ == "__main__":
    main()
