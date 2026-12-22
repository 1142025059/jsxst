"""A1-24: post-process v2 (user-proposed clean scheme).

OCR blocks -> VLM grouping -> merge big boxes per question (per page/column run)
-> compose fragments in absolute page coordinates -> blank illegal content only.

No geometry-based splitting: no mixed text/figure split, no blank-band XY-cut,
no foreign-ink cutting, no text-ink attachment. Post-process only removes illegal
content (page furniture / standalone page numbers / ink owned by blocks not in
this question) by painting it white on the delivered crop.
"""
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import cv2
from PIL import Image

HERE = Path(__file__).resolve().parent
PROJ = HERE.parents[1]
SRC = PROJ / "data/A1-23"
INPUT = SRC / "input"
CANDS = SRC / "candidates"
GROUP = SRC / "group_prompt_v3/predictions.json"
OUT = SRC / "group_prompt_v3_post_multi"
PAD = (4, 3, 5, 4)
INK = 170

sys.path.insert(0, str(HERE))
from crop_compose import compose_fragments


def median_font(blocks):
    hs = sorted(b["y1"] - b["y0"] for b in blocks if b["kind"] == "text")
    return float(hs[len(hs) // 2]) if hs else 36.0


def is_page_number_block(b, H, W):
    """Standalone page number in top/bottom margin: pure short digits, small, centred."""
    if b["kind"] != "text":
        return False
    t = re.sub(r"\s+", "", b.get("text", ""))
    if not (t.isdigit() and len(t) <= 3):
        return False
    cy = (b["y0"] + b["y1"]) / 2.0
    cx = (b["x0"] + b["x1"]) / 2.0
    if not (cy > 0.90 * H or cy < 0.08 * H):
        return False
    if not (0.25 * W <= cx <= 0.75 * W):
        return False
    return (b["y1"] - b["y0"]) <= 0.06 * H and (b["x1"] - b["x0"]) <= 0.12 * W


class PageCtx:
    def __init__(self, path, blocks, page_no):
        self.img = np.array(Image.open(path).convert("L"))
        self.H, self.W = self.img.shape
        self.ink = (self.img < INK).astype(np.uint8)
        self.page = page_no
        self.blocks = [b for b in blocks if b["page"] == page_no]
        self.font = median_font(blocks)
        self._owners = None

    def owners(self):
        if self._owners is not None:
            return self._owners
        n, lab, st, _ = cv2.connectedComponentsWithStats(self.ink, connectivity=8)
        owners = {}
        bl = self.blocks
        for cid in range(1, n):
            cx, cy, cw, ch, ca = [int(v) for v in st[cid]]
            x0, y0, x1, y1 = cx, cy, cx + cw, cy + ch
            best = None
            for b in bl:
                ox0, oy0, ox1, oy1 = max(x0, b["x0"]), max(y0, b["y0"]), min(x1, b["x1"]), min(y1, b["y1"])
                if ox1 <= ox0 or oy1 <= oy0:
                    continue
                cnt = int((lab[oy0:oy1, ox0:ox1] == cid).sum())
                if cnt <= 0:
                    continue
                area = max(1, (b["x1"] - b["x0"]) * (b["y1"] - b["y0"]))
                key = (cnt, -area)
                if best is None or key > best[0]:
                    best = (key, b["id"])
            owners[cid] = best[1] if best else None
        self._owners = (lab, st, owners)
        return self._owners


def main():
    t0 = time.perf_counter()
    pred = json.loads(GROUP.read_text(encoding="utf8"))
    _docs = {ti: json.loads((CANDS / f"t{ti}/blocks.json").read_text(encoding="utf8"))
             for ti in sorted({t["task"] for t in pred["tasks"]})}
    tasks_blocks = {ti: d["blocks"] for ti, d in _docs.items()}
    tasks_furniture = {ti: d.get("furniture", []) for ti, d in _docs.items()}
    tasks = []
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "crops/predicted").mkdir(parents=True, exist_ok=True)
    stats = []
    for task in pred["tasks"]:
        ti = task["task"]
        images = task["images"]
        blocks = tasks_blocks[ti]
        by_id = {b["id"]: b for b in blocks}
        pages = {}
        furn_by_page = {}
        for f in tasks_furniture.get(ti, []):
            furn_by_page.setdefault(f["page"], []).append(f["bbox"])
        for pi, name in enumerate(images, 1):
            ctx = PageCtx(INPUT / name, blocks, pi)
            # page-number blocks in top/bottom margin are furniture too
            for b in ctx.blocks:
                if is_page_number_block(b, ctx.H, ctx.W):
                    furn_by_page.setdefault(pi, []).append([b["x0"], b["y0"], b["x1"], b["y1"]])
                    b["_page_number"] = True
            pages[pi] = ctx
        page_number_ids = {b["id"] for b in blocks if b.get("_page_number")}
        # blank furniture regions (incl. page numbers) on base page images + ink
        base_imgs = {}
        for pi, ctx in pages.items():
            for r in furn_by_page.get(pi, []):
                x0, y0, x1, y1 = [int(v) for v in r]
                x0, y0 = max(0, x0 - 2), max(0, y0 - 2)
                x1, y1 = min(ctx.W, x1 + 2), min(ctx.H, y1 + 2)
                ctx.img[y0:y1, x0:x1] = 255
                ctx.ink[y0:y1, x0:x1] = 0
            ctx._owners = None
            base_imgs[pi] = ctx.img
        grouping = task["grouping"]
        qs_out = []
        for qi, g in enumerate(grouping["questions"], 1):
            ids = [bid for bid in sorted(g["block_ids"], key=lambda x: int(x[1:]))
                   if bid in by_id and bid not in page_number_ids]
            runs = []
            for bid in ids:
                b = by_id[bid]
                key = (b["page"], b["column"])
                if runs and runs[-1][0] == key:
                    runs[-1][1].append(b)
                else:
                    runs.append((key, [b]))
            kept_ids_by_page = {}
            for bid in ids:
                b = by_id[bid]
                kept_ids_by_page.setdefault(b["page"], set()).add(bid)
            frags = []
            for (page, column), bs in runs:
                ctx = pages[page]
                W, H = ctx.W, ctx.H
                U = [min(b["x0"] for b in bs), min(b["y0"] for b in bs),
                     max(b["x1"] for b in bs), max(b["y1"] for b in bs)]
                orig = [max(0, U[0] - PAD[0]), max(0, U[1] - PAD[1]),
                        min(W, U[2] + PAD[2]), min(H, U[3] + PAD[3])]
                frags.append(dict(page=page, column=column, bbox=orig))
            # render: per-question blanked page images (illegal components painted white)
            used_pages = sorted({f["page"] for f in frags})
            q_pages = {}
            for pi in used_pages:
                ctx = pages[pi]
                lab, st, owners = ctx.owners()
                kept = kept_ids_by_page.get(pi, set())
                bad_ids = {cid for cid, ow in owners.items() if ow is not None and ow not in kept}
                img = ctx.img.copy()
                if bad_ids:
                    bad_mask = np.isin(lab, list(bad_ids))
                    # dilate 3px to also wipe anti-aliased halo pixels of illegal ink
                    bad_mask = cv2.dilate(bad_mask.astype(np.uint8),
                                          cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))).astype(bool)
                    img[bad_mask] = 255
                q_pages[pi] = Image.fromarray(img).convert("RGB")
            pages_im = [q_pages.get(pi) or Image.fromarray(base_imgs[pi]).convert("RGB")
                        for pi in range(1, len(images) + 1)]
            q = dict(id=qi, number=g["number"], fragments=frags)
            canvas = compose_fragments(pages_im, q["fragments"])
            op = OUT / f"crops/predicted/t{ti}-multi-{q['id']:02d}.png"
            canvas.save(op)
            q["full_image"] = f"crops/predicted/{op.name}"
            qs_out.append(q)
        tasks.append(dict(task=ti, images=images, questions=qs_out, grouping=grouping))
        stats.append((ti, len(qs_out), sum(len(q["fragments"]) for q in qs_out)))
    doc = dict(experiment="A1-24", variant="group_prompt_v3_post_multi_v2",
               method="merge big boxes per question run; compose in absolute coords; blank illegal content only (no geometry split)",
               source_predictions=str(GROUP), tasks=tasks,
               total=dict(tasks=len(tasks), predicted_questions=sum(len(t["questions"]) for t in tasks),
                          predicted_fragments=sum(len(q["fragments"]) for t in tasks for q in t["questions"]),
                          seconds=round(time.perf_counter() - t0, 3)))
    (OUT / "predictions.json").write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf8")
    for ti, nq, nf in stats:
        print(f"T{ti}: q={nq} frags={nf}")
    print("TOTAL", doc["total"])


if __name__ == "__main__":
    main()
