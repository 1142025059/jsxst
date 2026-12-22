"""A1-36 post-process: bounded blanking + expanded fragment boxes (扩框).

Based on A1-23/postprocess_multi.py + A1-25/crop_compose.compose_fragments.
Changes vs A1-25 rev2 (2026-12-20, user request: 加入扩框策略，并允许少量冗余内容):
  1. Each question fragment bbox (union of its VLM-assigned blocks + PAD) is expanded
     outward by EX / EY proportional to the page's median text-line height:
         EX = max(10, round(0.45 * font)),  EY = max(14, round(1.5 * font))
     This pulls in formula ink that Qwen OCR did not box (e.g. the top of the y^2
     superscript in T8-Q5, which is a 3x6px un-owned component sitting above the OCR
     line box) and residual figure fragments sitting between OCR lines of the same
     question (e.g. T17-Q14 braces B78/B85).
  2. During illegal-ink blanking for a question, a residual 'figure' block whose ink
     component lies FULLY inside the expanded fragment bbox is kept (not painted white),
     so OCR-missed formula fragments that VLM marking ignored still show up in the
     delivered crop. Neighbouring question's text blocks are still blanked.
  Everything else (merge big boxes per question run, compact fragment stacking, blank
  illegal content) is identical to A1-25 rev2.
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
SRC = PROJ / "data/A1-36"
INPUT = PROJ / "data/A1-36/input"
CANDS = SRC / "candidates"
GROUP = SRC / "group_prompt_v3_2/predictions.json"
OUT = SRC / "group_prompt_v3_2_boundedblank_expand"
PAD = (4, 3, 5, 4)
INK = 170
EXP_X_RATIO = 0.45
EXP_Y_RATIO = 1.5
EXP_X_MIN = 10
EXP_Y_MIN = 14
KEEP_FIGURE_IN_EXPANDED = True

sys.path.insert(0, str(HERE))
from crop_compose import compose_fragments
from candidate_filter import filter_blocks_doc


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


def expand_bbox(bbox, ex, ey, W, H):
    x0, y0, x1, y1 = bbox
    return [max(0, x0 - ex), max(0, y0 - ey), min(W, x1 + ex), min(H, y1 + ey)]


def prepare_task_pages(images, blocks, furniture, input_dir):
    """Prepare per-page contexts with furniture/page numbers erased (shared with flags/evidence)."""
    furn_by_page = {}
    for f in furniture or []:
        furn_by_page.setdefault(f["page"], []).append(f["bbox"])
    pages = {}
    for pi, name in enumerate(images, 1):
        ctx = PageCtx(input_dir / name, blocks, pi)
        for b in ctx.blocks:
            if is_page_number_block(b, ctx.H, ctx.W):
                # A1-39: only exclude page-number blocks from candidate grouping;
                # never erase their pixels from the page (false positives near the
                # bottom margin can be legitimate graph tick labels like "1").
                b["_page_number"] = True
        pages[pi] = ctx
    page_number_ids = {b["id"] for b in blocks if b.get("_page_number")}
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
    return pages, page_number_ids, base_imgs


def frag_range_mask(frag_boxes, H, W):
    """Union of current question's expanded fragment boxes: the ONLY area allowed to be painted."""
    m = np.zeros((H, W), dtype=np.uint8)
    for x0, y0, x1, y1 in frag_boxes:
        xa, ya = max(0, int(x0)), max(0, int(y0))
        xb, yb = min(W, int(x1)), min(H, int(y1))
        if xb > xa and yb > ya:
            m[ya:yb, xa:xb] = 1
    return m.astype(bool)


def _intersects_frag(cb, frag_boxes):
    return any(not (cb[2] <= fb[0] or cb[0] >= fb[2] or cb[3] <= fb[1] or cb[1] >= fb[3])
               for fb in frag_boxes)


def _tiny_component_near_kept(ctx, cb, kept_boxes):
    """A1-40: keep tiny superscript/brace/tick fragments sitting on a kept text line."""
    if cb[2] - cb[0] > 0.7 * ctx.font or cb[3] - cb[1] > 0.7 * ctx.font:
        return False
    for kb in kept_boxes:
        if cb[2] < kb[0] or cb[0] > kb[2]:
            continue
        gap_y = max(kb[1] - cb[3], cb[1] - kb[3])
        if gap_y <= max(6.0, 0.25 * ctx.font):
            return True
    return False


def _protected_residual(ctx, by_id, block_qowner, qi, ow, kept_boxes, frag_boxes):
    """Keep small residual/figure/ignored fragments lying wholly inside this question's range.

    Never protects an explicitly foreign text block (neighbour options/sentences must still blank).
    """
    ob = by_id[ow]
    owq = block_qowner.get(ow)
    if ob.get("kind") == "text" and owq is not None and owq != qi:
        return False
    bb = [ob["x0"], ob["y0"], ob["x1"], ob["y1"]]
    if not any(bb[0] >= fb[0] - 2 and bb[1] >= fb[1] - 2 and
               bb[2] <= fb[2] + 2 and bb[3] <= fb[3] + 2 for fb in frag_boxes):
        return False
    bw, bh = bb[2] - bb[0], bb[3] - bb[1]
    if bh > 2.5 * ctx.font or bw > 10.0 * ctx.font:
        return False
    frag_area = sum(max(1, (fb[2] - fb[0]) * (fb[3] - fb[1])) for fb in frag_boxes)
    if bw * bh > 0.20 * frag_area:
        return False
    # must sit adjacent to this question's kept content (not random small noise in empty margin)
    for kb in kept_boxes:
        if bb[2] < kb[0] - 0.5 * ctx.font or bb[0] > kb[2] + 0.5 * ctx.font:
            continue
        gap_y = max(kb[1] - bb[3], bb[1] - kb[3])
        if gap_y <= max(6.0, 0.5 * ctx.font):
            return True
    return False


def compute_bad_ids(ctx, by_id, block_qowner, qi, kept_ids, frag_boxes, excluded_ids=None):
    """Bounded blanking policy (A1-35):
      - paint only inside current fragment judgment boxes;
      - protect small residual figure / ignored fragments wholly inside range;
      - protect tiny superscript-like components next to kept text;
      - foreign full text lines still blanked (inside range only).
    A1-44: excluded_ids are blocks removed by the second-pass VLM single-question
    check; they are always painted white (inside fragment range) and never
    protected as residual/tiny content.
    """
    excluded_ids = set(excluded_ids or ())
    lab, st, owners = ctx.owners()
    kept_boxes = []
    for kid in kept_ids:
        kb = by_id.get(kid)
        if kb and kb["page"] == ctx.page:
            kept_boxes.append([kb["x0"], kb["y0"], kb["x1"], kb["y1"]])
    bad_ids = set()
    for cid, ow in owners.items():
        if ow is None or ow in kept_ids or ow not in by_id:
            continue
        x, y, w, h, _a = [int(v) for v in st[cid]]
        cb = [x, y, x + w, y + h]
        if not _intersects_frag(cb, frag_boxes):
            continue
        if ow in excluded_ids:
            bad_ids.add(cid)
            continue
        # A1-40: only protect tiny residual figure/ignored components near kept
        # text; never tiny fragments owned by foreign TEXT blocks (neighbor option
        # digits would otherwise survive as visible noise and trigger foreign_content).
        if by_id[ow].get("kind") != "text" and _tiny_component_near_kept(ctx, cb, kept_boxes):
            continue
        if _protected_residual(ctx, by_id, block_qowner, qi, ow, kept_boxes, frag_boxes):
            continue
        bad_ids.add(cid)
    return bad_ids, lab


def blank_question_page(ctx, by_id, block_qowner, qi, kept_ids, frag_boxes, excluded_ids=None):
    bad_ids, lab = compute_bad_ids(ctx, by_id, block_qowner, qi, kept_ids, frag_boxes, excluded_ids)
    img = ctx.img.copy()
    if bad_ids:
        raw_bad = np.isin(lab, list(bad_ids))
        bad_mask = cv2.dilate(raw_bad.astype(np.uint8),
                              cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))).astype(bool)
        # A1-39: dilation must never eat protected/kept ink next to a bad component.
        bad_mask &= ~((ctx.ink > 0) & ~raw_bad)
        # hard judgment range: never paint outside the current question's fragment boxes
        bad_mask &= frag_range_mask(frag_boxes, ctx.H, ctx.W)
        img[bad_mask] = 255
    return img


def main():
    t0 = time.perf_counter()
    pred = json.loads(GROUP.read_text(encoding="utf8"))
    _docs = {}
    tasks_map = json.loads((SRC / "tasks.json").read_text(encoding="utf8"))
    for ti in sorted({t["task"] for t in pred["tasks"]}):
        raw_doc = json.loads((CANDS / f"t{ti}/blocks.json").read_text(encoding="utf8"))
        _docs[ti], dropped = filter_blocks_doc(raw_doc, INPUT, tasks_map[str(ti)])
        if dropped:
            print(f"[filter] T{ti} dropped {[(d['id'], d['area_ratio'], d['text_blocks'], d['text_chars']) for d in dropped]}", flush=True)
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
        pages, page_number_ids, base_imgs = prepare_task_pages(
            images, blocks, tasks_furniture.get(ti, []), INPUT)
        grouping = task["grouping"]
        # block -> question ordinal from VLM grouping (ignored/unowned = absent)
        block_qowner = {}
        for _qi, _g in enumerate(grouping["questions"], 1):
            for _bid in _g["block_ids"]:
                block_qowner.setdefault(_bid, _qi)
        qs_out = []
        for qi, g in enumerate(grouping["questions"], 1):
            excluded = set(g.get("excluded_block_ids", []))
            ids = [bid for bid in sorted(g["block_ids"], key=lambda x: int(x[1:]))
                   if bid in by_id and bid not in page_number_ids and bid not in excluded]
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
                ex = max(EXP_X_MIN, int(round(EXP_X_RATIO * ctx.font)))
                ey = max(EXP_Y_MIN, int(round(EXP_Y_RATIO * ctx.font)))
                orig = expand_bbox(orig, ex, ey, W, H)
                frags.append(dict(page=page, column=column, bbox=orig))
            used_pages = sorted({f["page"] for f in frags})
            q_pages = {}
            for pi in used_pages:
                ctx = pages[pi]
                kept = kept_ids_by_page.get(pi, set())
                frag_boxes = [f["bbox"] for f in frags if f["page"] == pi]
                img = blank_question_page(ctx, by_id, block_qowner, qi, kept, frag_boxes, excluded)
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
    doc = dict(experiment="A1-56", variant="group_prompt_v3_2_boundedblank_expand",
               method="A1-36 expansion + bounded blanking: paint only inside current fragment boxes; protect small adjacent figure/ignored residual blocks and tiny near-text components; foreign text blanked only within range",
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

