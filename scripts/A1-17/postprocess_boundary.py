"""A1-12 deterministic boundary post-process for block-grouping predictions.

When a question fragment's kept block overlaps an IGNORED block
(heading/footer), ink connected components
are assigned to the page block covering most of the component; components owned
by outside blocks are excluded from the fragment's crop, and padding is clamped
so it does not re-include excluded ink. Fragments without such overlap keep the
A1-11 behavior unchanged.

No per-task/per-question hardcoding; uses only page pixels + candidate blocks +
grouping output.
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
PROJ = HERE.parents[1]
DATA = PROJ / "data/A1-17"
INPUT = DATA / "input"
CANDS = DATA / "candidates"
PAD = (4, 3, 5, 4)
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
INK_THR = 170


def build_fragment_boxes(kept, ignored, page_img, page_blocks):
    """kept: list of blocks in one (page,column) run; ignored: block ids ignored."""
    H, W = page_img.shape
    U = [min(b["x0"] for b in kept), min(b["y0"] for b in kept),
         max(b["x1"] for b in kept), max(b["y1"] for b in kept)]
    # trigger only when a kept block overlaps an IGNORED block (heading/footer etc.).
    # Overlaps with other questions' blocks are semantic grouping issues, not ignored-ink leakage.
    kept_ids = {b["id"] for b in kept}
    ignored = set(ignored)
    overlap_outside = False
    for b in page_blocks:
        if b["id"] in kept_ids or b["id"] not in ignored:
            continue
        if min(U[2], b["x1"]) > max(U[0], b["x0"]) and min(U[3], b["y1"]) > max(U[1], b["y0"]):
            overlap_outside = True
            break
    def padded(u):
        x0, y0, x1, y1 = u
        return [max(0, x0 - PAD[0]), max(0, y0 - PAD[1]),
                min(W, x1 + PAD[2]), min(H, y1 + PAD[3])]
    if not overlap_outside:
        return padded(U)

    x0, y0, x1, y1 = padded(U)
    region = page_img[y0:y1, x0:x1]
    ink = (region < INK_THR).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    # ownership by block coverage fraction of each component
    kept_boxes = [(b["x0"], b["y0"], b["x1"], b["y1"]) for b in kept]
    other_boxes = []
    for b in page_blocks:
        if b["id"] in kept_ids or b["id"] not in ignored:
            continue
        other_boxes.append((b["x0"], b["y0"], b["x1"], b["y1"]))
    keep_mask = np.zeros_like(ink, dtype=bool)
    excl_mask = np.zeros_like(ink, dtype=bool)
    for i in range(1, n):
        ys, xs = np.where(lab == i)
        if len(xs) == 0:
            continue
        gx, gy = xs + x0, ys + y0
        def cov(box):
            bx0, by0, bx1, by1 = box
            return int(((gx >= bx0) & (gx < bx1) & (gy >= by0) & (gy < by1)).sum())
        kcov = max((cov(bx) for bx in kept_boxes), default=0)
        ocov = max((cov(bx) for bx in other_boxes), default=0)
        # ties/near-ties: keep with kept block (heading glyphs have ocov >> kcov)
        if kcov > 0 and kcov >= ocov:
            keep_mask[ys, xs] = True
        else:
            excl_mask[ys, xs] = True
    if not keep_mask.any():
        return padded(U)
    ys, xs = np.where(keep_mask)
    tx0, tx1 = int(xs.min()) + x0, int(xs.max()) + x0 + 1
    ty0, ty1 = int(ys.min()) + y0, int(ys.max()) + y0 + 1
    bx0, by0, bx1, by1 = padded([tx0, ty0, tx1, ty1])
    ex_ys, ex_xs = np.where(excl_mask)
    ex_ys, ex_xs = ex_ys + y0, ex_xs + x0
    if len(ex_xs):
        # shrink each padded edge inward while its outermost strip holds excluded ink
        while by0 < ty0:
            row = (ex_ys == by0) & (ex_xs >= bx0) & (ex_xs < bx1)
            if not row.any(): break
            by0 += 1
        while by1 > ty1:
            row = (ex_ys == by1 - 1) & (ex_xs >= bx0) & (ex_xs < bx1)
            if not row.any(): break
            by1 -= 1
        while bx0 < tx0:
            col = (ex_xs == bx0) & (ex_ys >= by0) & (ex_ys < by1)
            if not col.any(): break
            bx0 += 1
        while bx1 > tx1:
            col = (ex_xs == bx1 - 1) & (ex_ys >= by0) & (ex_ys < by1)
            if not col.any(): break
            bx1 -= 1
        # ensure at least tight bbox
        bx0, by0 = min(bx0, tx0), min(by0, ty0)
        bx1, by1 = max(bx1, tx1), max(by1, ty1)
    return [bx0, by0, bx1, by1]


def process(src_dir, dst_dir):
    src = Path(src_dir)
    dst = Path(dst_dir)
    dst.mkdir(parents=True, exist_ok=True)
    (dst / "crops/predicted").mkdir(parents=True, exist_ok=True)
    pred = json.loads((src / "predictions.json").read_text(encoding="utf8"))
    pages_cache = {}
    reco_tasks = []
    for task in pred["tasks"]:
        ti = task["task"]
        images = TASKS[ti]
        blocks = json.loads((CANDS / f"t{ti}/blocks.json").read_text(encoding="utf8"))["blocks"]
        by_id = {b["id"]: b for b in blocks}
        pages_gray = []
        pages_rgb = []
        for n in images:
            pages_rgb.append(Image.open(INPUT / n).convert("RGB"))
            pages_gray.append(np.array(Image.open(INPUT / n).convert("L")))
        grp = task["grouping"]
        ignored_ids = set(grp.get("ignored_blocks", []))
        qs_out = []
        for qi, g in enumerate(grp["questions"], 1):
            ids = sorted(g["block_ids"], key=lambda x: int(x[1:]))
            runs = []
            for bid in ids:
                b = by_id[bid]
                key = (b["page"], b["column"])
                if runs and runs[-1][0] == key:
                    runs[-1][1].append(b)
                else:
                    runs.append((key, [b]))
            frags = []
            for (page, column), bs in runs:
                page_blocks = [b for b in blocks if b["page"] == page]
                bbox = build_fragment_boxes(bs, ignored_ids, pages_gray[page - 1], page_blocks)
                frags.append(dict(page=page, column=column, bbox=[int(v) for v in bbox]))
            q = dict(id=qi, number=g["number"], fragments=frags)
            parts = [pages_rgb[f["page"] - 1].crop(tuple(f["bbox"])) for f in q["fragments"]]
            canvas = Image.new("RGB", (max(p.width for p in parts) + 20,
                                      sum(p.height + 12 for p in parts) + 8), "white")
            yy = 10
            for p in parts:
                canvas.paste(p, (12, yy))
                yy += p.height + 12
            op = dst / f"crops/predicted/t{ti}-post-{q['id']:02d}.png"
            canvas.save(op)
            q["full_image"] = f"crops/predicted/{op.name}"
            qs_out.append(q)
        nt = dict(task=ti, images=images, questions=qs_out, seconds=0.0,
                  grouping=grp, block_count=task.get("block_count"))
        reco_tasks.append(nt)
    out = dict(experiment="A1-17", variant="group_prompt_v3_post", method="deterministic overlap ink ownership + pad clamp",
               tasks=reco_tasks, total=dict(tasks=len(reco_tasks),
               predicted_questions=sum(len(t["questions"]) for t in reco_tasks),
               predicted_fragments=sum(len(q["fragments"]) for t in reco_tasks for q in t["questions"])))
    (dst / "predictions.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf8")
    print("wrote", dst)


if __name__ == "__main__":
    process(sys.argv[1], sys.argv[2])
