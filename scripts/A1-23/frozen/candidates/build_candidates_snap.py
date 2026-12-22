"""A1-23: A1-22 candidates + page-furniture filter (split footer line, drop footer text, absorb label part into figure).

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
INPUT = PROJ / "data/A1-23/input"
OUTBASE = PROJ / "data/A1-23"
TASKS = {int(k): v for k, v in json.loads((PROJ / "data/A1-23/tasks.json").read_text(encoding="utf8")).items()}


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


import re
FURNITURE_RE = re.compile(r"(第\s*\d+\s*页|共\s*\d+\s*页)")


def split_absorb_furniture(im, page_blocks):
    """T2-Q17 cleanup (generic): drop page-furniture blocks; if a furniture block's OCR
    line also contains diagram label(s) (separated by a large blank column gap), absorb
    those small label segments into the adjacent figure block before dropping the rest.
    Only page-furniture blocks are modified; all other text blocks stay intact."""
    gray = np.array(im.convert("L"))
    ink = gray < 170
    figs = [b for b in page_blocks if b["kind"] == "figure"]
    texts = [b for b in page_blocks if b["kind"] == "text"]
    fig_box = {id(f): [f["x0"], f["y0"], f["x1"], f["y1"]] for f in figs}
    kept_texts, stats = [], dict(split=0, absorbed=0, furniture=0)
    dropped = []

    def find_owner(sb, f, require_small=True):
        sw, sh = sb[2] - sb[0], sb[3] - sb[1]
        if require_small and not (sh <= 1.6 * f and sw <= 7.0 * f):
            return None
        s_area = max(1, sw * sh)
        m = max(8, int(round(0.3 * f)))
        for ff in figs:
            fb = fig_box[id(ff)]
            ox0, oy0 = max(sb[0], fb[0]), max(sb[1], fb[1])
            ox1, oy1 = min(sb[2], fb[2]), min(sb[3], fb[3])
            ov = max(0, ox1 - ox0) * max(0, oy1 - oy0)
            contained = ov / s_area
            xc = (sb[0] + sb[2]) / 2.0
            ygap = max(0, max(fb[1] - sb[3], sb[1] - fb[3]))
            near_target = ((fb[0] - m) <= xc <= (fb[2] + m) and ygap <= m and
                           not (sb[2] < fb[0] - m or sb[0] > fb[2] + m))
            if contained >= 0.5 or near_target:
                return ff
        return None

    def absorb(ff, sb):
        cur = fig_box[id(ff)]
        fig_box[id(ff)] = [min(cur[0], sb[0]), min(cur[1], sb[1]),
                           max(cur[2], sb[2]), max(cur[3], sb[3])]
        stats["absorbed"] += 1

    for b in texts:
        f = float(b.get("_font", 36))
        x0, y0, x1, y1 = b["x0"], b["y0"], b["x1"], b["y1"]
        if FURNITURE_RE.search(b.get("text", "")):
            # split furniture line into segments; absorb small label parts near a figure, drop rest
            gap_min = max(int(round(1.5 * f)), 30)
            cols = ink[y0:y1, x0:x1].any(axis=0)
            segs, s0, i, n = [], 0, 0, len(cols)
            while i < n:
                if not cols[i]:
                    j = i
                    while j < n and not cols[j]:
                        j += 1
                    if i > 0 and j < n and (j - i) >= gap_min:
                        segs.append((s0, i)); s0 = j
                    i = j
                else:
                    i += 1
            segs.append((s0, n))
            if len(segs) > 1:
                stats["split"] += 1
            for a0, a1 in segs:
                sub = ink[y0:y1, x0 + a0:x0 + a1]
                ys, xs = np.where(sub)
                if len(xs) == 0:
                    continue
                sb = [x0 + a0 + int(xs.min()), y0 + int(ys.min()),
                      x0 + a0 + int(xs.max()) + 1, y0 + int(ys.max()) + 1]
                ff = find_owner(sb, f, require_small=True)
                if ff is not None:
                    absorb(ff, sb)
                else:
                    dropped.append(sb)
            stats["furniture"] += 1
            continue
        # non-furniture intact blocks are kept as-is (absorbing diagram labels into figures
        # changed grouping behavior on T2 Q6/Q7; only page-furniture blocks are handled here)
        kept_texts.append(b)

    for ff in figs:
        fb = fig_box[id(ff)]
        ff["x0"], ff["y0"], ff["x1"], ff["y1"] = int(fb[0]), int(fb[1]), int(fb[2]), int(fb[3])
    return kept_texts + figs, stats, dropped


def merge_cross_column_text_tails(page_blocks, qlines, col_bounds, font):
    """A text line whose OCR box slightly crosses a column boundary gets clipped at the
    boundary when the column's text block is built; the leftover tail ink in the next
    column is then detected as a residual 'figure' region (e.g. T8 Q19 tail '1 时' next to
    Q20). Absorb such figure regions back into the text block of the crossing OCR line."""
    if not col_bounds:
        return page_blocks, 0
    merged = 0
    removed = set()
    for f in page_blocks:
        if f["kind"] != "figure":
            continue
        fh = f["y1"] - f["y0"]; fw = f["x1"] - f["x0"]
        if fh > 1.8 * font or fw > 8.0 * font:
            continue
        for q in qlines:
            qw = q["x1"] - q["x0"]; qh = q["y1"] - q["y0"]
            crosses = any((q["x0"] < r - 1 and q["x1"] > r + 1) for _l, r in col_bounds)
            if not crosses:
                continue
            vov = min(f["y1"], q["y1"]) - max(f["y0"], q["y0"])
            hov = min(f["x1"], q["x1"]) - max(f["x0"], q["x0"])
            if vov < 0.6 * min(fh, qh) or hov < 0.8 * fw:
                continue
            # locate the text block built from this OCR line (largest overlap with q bbox)
            best, best_area = None, 0
            for b in page_blocks:
                if b["kind"] != "text" or b is f:
                    continue
                ix0, iy0 = max(b["x0"], q["x0"]), max(b["y0"], q["y0"])
                ix1, iy1 = min(b["x1"], q["x1"]), min(b["y1"], q["y1"])
                if ix1 <= ix0 or iy1 <= iy0:
                    continue
                area = (ix1 - ix0) * (iy1 - iy0)
                if area > best_area:
                    best, best_area = b, area
            if best is None or best_area < 0.4 * max(1.0, qw * qh):
                continue
            best["x0"] = min(best["x0"], f["x0"])
            best["y0"] = min(best["y0"], f["y0"])
            best["x1"] = max(best["x1"], f["x1"])
            best["y1"] = max(best["y1"], f["y1"])
            removed.add(id(f))
            merged += 1
            break
    if removed:
        page_blocks = [b for b in page_blocks if id(b) not in removed]
    return page_blocks, merged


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
            layout_cols = [(l, r, mask, rows) for l, r, mask, rows in v6.layout(im, page=pi)]
            col_bounds = [(l, r) for l, r, _, _ in layout_cols]
            page_blocks = []
            page_fonts = []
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
                page_fonts.append(font)
                nb = bc.build_page(im, l, r, mask, rows, font, pi, ci)
                for bb in nb:
                    bb["_font"] = font
                page_blocks += nb
            page_blocks, n_tail = merge_cross_column_text_tails(
                page_blocks, qlines, [(l, r) for l, r, _, _ in layout_cols], min(page_fonts) if page_fonts else 28)
            page_blocks, sf_stats, dropped = split_absorb_furniture(im, page_blocks)
            for r in dropped:
                furniture.append(dict(page=pi, bbox=[int(r[0]), int(r[1]), int(r[2]), int(r[3])]))
            stats_tot["split"] += sf_stats["split"]; stats_tot["absorbed"] += sf_stats["absorbed"]; stats_tot["furniture"] += sf_stats["furniture"]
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
        doc = dict(task=ti, images=list(imgs), blocks=blocks, furniture=furniture, source_engine=args.engine)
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
