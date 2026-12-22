"""A1-18: multi-region fragment post-process with pixel ink ownership + XY-cut.

Reuses A1-17 9-Task candidates and prompt_v3 grouping. For each fragment run:
 - connected-component ownership: ink components assigned to page block covering most pixels;
 - if original padded fragment bbox contains foreign ink (not owned by kept blocks), refine:
   * recursively split owned ink by major blank column/row bands;
   * if foreign ink remains inside a tight bbox, cut just above/beside the foreign cluster;
   * padding clamped so it never crosses any ink outside the tight bbox.
Non-triggered fragments keep the original A1-11 union+pad bbox unchanged.
"""
import json, re, sys, time
from pathlib import Path
import numpy as np, cv2
from PIL import Image
import sys as _sys
_sys.path.insert(0, str(Path(__file__).resolve().parent))
from crop_compose import compose_fragments

FIG_CUE_RE = re.compile(r"(如图|图示|图中|图所示|见图|下图|上图|图\s*\d)")

HERE = Path(__file__).resolve().parent
PROJ = HERE.parents[1]
SRC = PROJ / "data/A1-23"
INPUT = SRC / "input"
CANDS = SRC / "candidates"
GROUP = SRC / "group_prompt_v3/predictions.json"
OUT = PROJ / "data/A1-23/group_prompt_v3_post_multi"
PAD = (4, 3, 5, 4)
INK = 170


def median_font(blocks):
    hs = sorted(b["y1"] - b["y0"] for b in blocks if b["kind"] == "text")
    return float(hs[len(hs) // 2]) if hs else 36.0


class PageCtx:
    def __init__(self, path, blocks):
        self.img = np.array(Image.open(path).convert("L"))
        self.H, self.W = self.img.shape
        self.ink = (self.img < INK).astype(np.uint8)
        self.blocks = [b for b in blocks if b["page"] == self._page_hint(path)]
        self.font = median_font(blocks)
        self._owners = None

    @staticmethod
    def _page_hint(path):
        # filename t{ti}-page{pi}.jpg
        return int(str(path).split("page")[1].split(".")[0])

    def owners(self):
        if self._owners is not None:
            return self._owners
        n, lab, st, _ = cv2.connectedComponentsWithStats(self.ink, connectivity=8)
        owners = {}
        bl = self.blocks
        for cid in range(1, n):
            cx, cy, cw, ch, ca = [int(v) for v in st[cid]]
            x0, y0, x1, y1 = cx, cy, cx + cw, cy + ch
            best = None  # (count, -block_area, block_id)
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


def pad_clamped(tight, ink, W, H):
    tx0, ty0, tx1, ty1 = tight
    x0, y0 = max(0, tx0 - PAD[0]), max(0, ty0 - PAD[1])
    x1, y1 = min(W, tx1 + PAD[2]), min(H, ty1 + PAD[3])
    while y0 < ty0 and ink[y0, x0:x1].any():
        y0 += 1
    while y1 > ty1 and ink[y1 - 1, x0:x1].any():
        y1 -= 1
    while x0 < tx0 and ink[y0:y1, x0].any():
        x0 += 1
    while x1 > tx1 and ink[y0:y1, x1 - 1].any():
        x1 -= 1
    return [int(x0), int(y0), int(x1), int(y1)]


class Region:
    def __init__(self, owned, foreign, ink, W, H, font, fig_boxes=()):
        self.owned = owned    # full-page bool
        self.foreign = foreign
        self.ink = ink
        self.W, self.H, self.font = W, H, font
        self.fig_boxes = list(fig_boxes)  # significant figure block bboxes (for text+figure side-by-side splits)

    @staticmethod
    def tight(mask, bbox):
        x0, y0, x1, y1 = bbox
        sub = mask[y0:y1, x0:x1]
        ys, xs = np.where(sub)
        if len(xs) == 0:
            return None
        return [x0 + int(xs.min()), y0 + int(ys.min()), x0 + int(xs.max()) + 1, y0 + int(ys.max()) + 1]

    def major_split(self, box, mask):
        x0, y0, x1, y1 = box
        sub = mask[y0:y1, x0:x1]
        col_gap_min = max(24, int(round(0.85 * self.font)))
        row_gap_min = max(36, int(round(2.0 * self.font)))
        best = None  # (gap_len, axis, a, b)
        cols_any = sub.any(axis=0)
        hmin_v = max(64, int(round(2.0 * self.font)))
        # zero runs interior; vertical split only when both sides are tall clusters
        # (avoids splitting ragged single paragraph / options by blank columns under a short first line)
        i = 0; L = len(cols_any)
        while i < L:
            if not cols_any[i]:
                j = i
                while j < L and not cols_any[j]:
                    j += 1
                if i > 0 and j < L and (j - i) >= 2:
                    ltb = self.tight(mask, [x0, y0, x0 + i, y1])
                    rtb = self.tight(mask, [x0 + j, y0, x1, y1])
                    # vertical text|figure split only when figures lie on exactly ONE side
                    # (a single side-by-side figure), that side is at least about as tall as
                    # the text side, and both sides are tall clusters. Figures on both sides
                    # (figure fragments mixed inside the text area) or a shorter figure side
                    # mean the run is one integrated question block -> do not split.
                    fig_left = any(x0 <= (fb[0] + fb[2]) / 2 < x0 + i for fb in self.fig_boxes)
                    fig_right = any(x0 + j <= (fb[0] + fb[2]) / 2 < x1 for fb in self.fig_boxes)
                    has_fig = (fig_left != fig_right)
                    if ltb is not None and rtb is not None:
                        lh, rh = ltb[3] - ltb[1], rtb[3] - rtb[1]
                        if has_fig:
                            has_fig = (rh >= 0.9 * lh) if fig_right else (lh >= 0.9 * rh)
                    gap_ok = (j - i) >= col_gap_min
                    if not gap_ok and has_fig:
                        # narrow but real gap between a text column and an adjacent figure block
                        # (e.g. option D nearly touching the figure): allow only when the cut is
                        # right at the figure block's edge, not inside a diagram's internal gap.
                        gap_ok = any(abs((x0 + j) - fb[0]) <= 4 or abs((x0 + i) - fb[2]) <= 4
                                     for fb in self.fig_boxes)
                    if (ltb is not None and rtb is not None and has_fig and gap_ok and
                            lh >= hmin_v and rh >= hmin_v):
                        if best is None or (j - i) > best[0]:
                            best = (j - i, "v", i, j)
                i = j
            else:
                i += 1
        rows_any = sub.any(axis=1)
        i = 0; L = len(rows_any)
        while i < L:
            if not rows_any[i]:
                j = i
                while j < L and not rows_any[j]:
                    j += 1
                if i > 0 and j < L and (j - i) >= row_gap_min:
                    if best is None or (j - i) > best[0]:
                        best = (j - i, "h", i, j)
                i = j
            else:
                i += 1
        return best

    def decompose(self, box, depth=0):
        box = self.tight(self.owned, box)
        if box is None:
            return []
        if depth > 6:
            return [box]
        ms = self.major_split(box, self.owned)
        if ms:
            glen, axis, a, b = ms
            x0, y0, x1, y1 = box
            if axis == "v":
                mid = (a + b) // 2
                cut = x0 + mid
                left = self.decompose([x0, y0, cut, y1], depth + 1)
                right = self.decompose([cut, y0, x1, y1], depth + 1)
                return left + right
            else:
                mid = (a + b) // 2
                cut = y0 + mid
                top = self.decompose([x0, y0, x1, cut], depth + 1)
                bot = self.decompose([x0, cut, x1, y1], depth + 1)
                return top + bot
        # foreign ink inside tight bbox?
        fx0, fy0, fx1, fy1 = box
        fsub = self.foreign[fy0:fy1, fx0:fx1] & self.ink[fy0:fy1, fx0:fx1]
        if fsub.any():
            fys, fxs = np.where(fsub)
            fb = [fx0 + int(fxs.min()), fy0 + int(fys.min()), fx0 + int(fxs.max()) + 1, fy0 + int(fys.max()) + 1]
            cands = []
            for ycut in (fb[1] - 1, fb[1], fb[3]):
                if fy0 < ycut < fy1:
                    cands.append(("h", ycut))
            for xcut in (fb[0] - 1, fb[0], fb[2]):
                if fx0 < xcut < fx1:
                    cands.append(("v", xcut))
            # also allow cutting at the nearest blank row/column band just outside the
            # foreign cluster, so the cut separates whole lines/blocks instead of slicing
            # through an owned text line (e.g. T10 Q5: blank gap between line1 and line2)
            own = self.owned[fy0:fy1, fx0:fx1]
            def add_blank_run(axis, arr, start, step, base, limit):
                k, last = start, start
                while 0 <= k < limit and not arr[k]:
                    last = k
                    k += step
                if last == start:  # immediate neighbour is not empty -> no blank band here
                    return
                a, b = sorted((start, last))
                if (b - a + 1) >= 2:
                    cut = base + (a + b + 1) // 2
                    lo, hi = (fy0, fy1) if axis == "h" else (fx0, fx1)
                    if lo < cut < hi:
                        cands.append((axis, cut))
            rows_any = own.any(axis=1); cols_any = own.any(axis=0)
            fry0, fry1 = fb[1] - fy0, fb[3] - fy0
            fcx0, fcx1 = fb[0] - fx0, fb[2] - fx0
            add_blank_run("h", rows_any, fry0 - 1, -1, fy0, len(rows_any))
            add_blank_run("h", rows_any, fry1, 1, fy0, len(rows_any))
            add_blank_run("v", cols_any, fcx0 - 1, -1, fx0, len(cols_any))
            add_blank_run("v", cols_any, fcx1, 1, fx0, len(cols_any))
            best = None
            for axis, cut in cands:
                if axis == "h":
                    parts = [(fx0, fy0, fx1, cut), (fx0, cut, fx1, fy1)]
                    ink_at = int(self.owned[max(0, cut - 1), fx0:fx1].any() or self.owned[min(self.H - 1, cut), fx0:fx1].any())
                else:
                    parts = [(fx0, fy0, cut, fy1), (cut, fy0, fx1, fy1)]
                    ink_at = int(self.owned[fy0:fy1, max(0, cut - 1)].any() or self.owned[fy0:fy1, min(self.W - 1, cut)].any())
                tights, ok = [], True
                fcount = 0
                for p in parts:
                    tb = self.tight(self.owned, p)
                    if tb is None:
                        ok = False; break
                    tights.append(tb)
                    fcount += int((self.foreign[tb[1]:tb[3], tb[0]:tb[2]] & self.ink[tb[1]:tb[3], tb[0]:tb[2]]).sum())
                if not ok:
                    continue
                score = (fcount, ink_at, 0 if axis == "h" else 1)
                if best is None or score < best[0]:
                    best = (score, axis, cut, parts)
            if best is not None:
                score, axis, cut, parts = best
                out = []
                for p in parts:
                    out += self.decompose(p, depth + 1)
                return out
        return [box]


def build_run(ctx, bs, keep_ids):
    W, H = ctx.W, ctx.H
    U = [min(b["x0"] for b in bs), min(b["y0"] for b in bs), max(b["x1"] for b in bs), max(b["y1"] for b in bs)]
    orig = [max(0, U[0] - PAD[0]), max(0, U[1] - PAD[1]), min(W, U[2] + PAD[2]), min(H, U[3] + PAD[3])]
    ox0, oy0, ox1, oy1 = orig
    lab, st, owners = ctx.owners()
    # cheap trigger: any ink component inside original bbox not owned by this run's kept blocks
    sub_lab = lab[oy0:oy1, ox0:ox1]
    cids = [int(c) for c in np.unique(sub_lab) if c != 0]
    has_foreign = any((owners.get(c) is not None and owners.get(c) not in keep_ids) for c in cids)
    # relaxed trigger: a run that also contains a significant figure block beside text
    # (text+figure side-by-side on one page) is split by XY-cut even without foreign ink.
    mixed = (any(b["kind"] == "figure" for b in bs) and any(b["kind"] == "text" for b in bs))
    if not has_foreign and not mixed:
        return [orig]
    # triggered: collect kept-owned comps and unowned stray comps inside block union U as owned;
    # comps owned by other blocks near this run are foreign
    keep_cids, foreign_cids = [], []
    for cid in range(1, st.shape[0]):
        ow = owners.get(cid)
        cx, cy, cw, ch, _ = [int(v) for v in st[cid]]
        near_run = (cx < ox1 + 6 and cx + cw > ox0 - 6 and cy < oy1 + 6 and cy + ch > oy0 - 6)
        if not near_run:
            continue
        if ow in keep_ids:
            keep_cids.append(cid)
        elif ow is None:
            # include unowned ink only if it touches a kept block (not merely inside the
            # union rectangle, which also spans dropped page furniture between blocks)
            if any(cx < b["x1"] + 6 and cx + cw > b["x0"] - 6 and
                   cy < b["y1"] + 6 and cy + ch > b["y0"] - 6 for b in bs):
                keep_cids.append(cid)
        else:
            foreign_cids.append(cid)
    if not keep_cids:
        return [orig]
    near = np.isin(lab, keep_cids)
    foreign = np.isin(lab, foreign_cids) if foreign_cids else np.zeros_like(near)
    ys, xs = np.where(near)
    box = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
    fig_boxes = []
    for b in bs:
        if b["kind"] == "figure":
            h = b["y1"] - b["y0"]; w = b["x1"] - b["x0"]
            if h >= max(48, int(1.2 * ctx.font)) or (w * h) >= 8 * ctx.font * ctx.font:
                fig_boxes.append([b["x0"], b["y0"], b["x1"], b["y1"]])
    reg = Region(near, foreign, ctx.ink, W, H, ctx.font, fig_boxes)
    tights = reg.decompose(box)
    if len(tights) <= 1 and not has_foreign:
        return [orig]
    if len(tights) > 1:
        tights = attach_text_owned_ink(bs, tights, lab, st, owners, keep_ids)
    return [pad_clamped(t, ctx.ink, W, H) for t in tights]


def attach_text_owned_ink(bs, tights, lab, st, owners, keep_ids):
    """Mixed text+figure runs: ink owned by a kept text block can be spatially separated
    from the block's main text line by a blank gap (e.g. a formula label merged into the
    OCR text line, sitting at the right end of the line next to the figure). After the
    spatial XY-cut it lands in the figure fragment and the text fragment looks truncated.
    Keep each text block's owned ink together with the fragment holding the majority of
    that block's ink (figure fragment keeps its own spatial ink as before)."""
    text_ids = {b["id"] for b in bs if b["kind"] == "text"} & keep_ids
    if not text_ids:
        return tights
    # comps per owner block (bbox + pixel count)
    comp_info = {}
    for cid in range(1, st.shape[0]):
        ow = owners.get(cid)
        if ow not in text_ids:
            continue
        cx, cy, cw, ch, ca = [int(v) for v in st[cid]]
        info = comp_info.setdefault(ow, dict(area=0, bbox=[cx, cy, cx + cw, cy + ch], comps=[]))
        info["area"] += int(ca)
        info["bbox"] = [min(info["bbox"][0], cx), min(info["bbox"][1], cy),
                        max(info["bbox"][2], cx + cw), max(info["bbox"][3], cy + ch)]
        info["comps"].append((cx, cy, cx + cw, cy + ch, int(ca)))
    if not comp_info:
        return tights
    # how much of each text block's owned ink lies inside each tight box
    inside = {i: {} for i in range(len(tights))}
    for i, t in enumerate(tights):
        tx0, ty0, tx1, ty1 = t
        sub = lab[ty0:ty1, tx0:tx1]
        vals, cnts = np.unique(sub, return_counts=True)
        for cid, cnt in zip(vals.tolist(), cnts.tolist()):
            ow = owners.get(cid)
            if ow in text_ids:
                inside[i][ow] = inside[i].get(ow, 0) + int(cnt)
    out = [list(t) for t in tights]
    for ow, info in comp_info.items():
        best_i, best_cnt = None, 0
        for i, d in inside.items():
            c = d.get(ow, 0)
            if c > best_cnt:
                best_i, best_cnt = i, c
        if best_i is None or best_cnt < 0.5 * max(1, info["area"]):
            continue
        b = info["bbox"]
        cur = out[best_i]
        # only extend when the extra owned ink is adjacent to the same fragment (no runaway growth)
        nb = [min(cur[0], b[0]), min(cur[1], b[1]), max(cur[2], b[2]), max(cur[3], b[3])]
        if (nb[2] - nb[0]) > 1.5 * (cur[2] - cur[0]) + 4 * info["area"] ** 0.5:
            continue
        out[best_i] = nb
    return out


def 0:
    """Rule: figure blocks belong to the question whose stem references a figure
    (如图/图示/图中/...), not merely to the geometrically nearest previous question.
    If a figure was grouped into a question with no figure cue while a nearby question
    on the same page has a figure cue and its text band overlaps/touches the figure,
    move the figure block to that question."""
    qs = grouping.get("questions", [])
    if not qs:
        return 0
    meta = []
    for q in qs:
        bs = [by_id[i] for i in q["block_ids"] if i in by_id]
        texts = [b for b in bs if b["kind"] == "text"]
        figs = [b for b in bs if b["kind"] == "figure"]
        cue = any(FIG_CUE_RE.search(b.get("text", "")) for b in texts)
        by_page = {}
        for b in texts:
            pb = by_page.setdefault(b["page"], [b["y0"], b["y1"]])
            pb[0] = min(pb[0], b["y0"]); pb[1] = max(pb[1], b["y1"])
        meta.append(dict(q=q, cue=cue, figs=figs, y_by_page=by_page))
    moved = 0
    for m in meta:
        if m["cue"] or not m["figs"]:
            continue
        for f in list(m["figs"]):
            best, best_d = None, None
            for m2 in meta:
                if m2 is m or not m2["cue"]:
                    continue
                yr = m2["y_by_page"].get(f["page"])
                if yr is None:
                    continue
                gap = max(0, max(yr[0] - f["y1"], f["y0"] - yr[1]))
                if gap > 2.5 * font:
                    continue
                if best_d is None or gap < best_d:
                    best, best_d = m2, gap
            if best is None:
                continue
            if f["id"] in m["q"]["block_ids"] and f["id"] not in best["q"]["block_ids"]:
                m["q"]["block_ids"].remove(f["id"])
                best["q"]["block_ids"].append(f["id"])
                best["q"]["block_ids"].sort(key=lambda x: int(x[1:]))
                moved += 1
    return moved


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
        ti = task["task"]; images = task["images"]; blocks = tasks_blocks[ti]
        by_id = {b["id"]: b for b in blocks}
        pages = {}
        furn_by_page = {}
        for f in tasks_furniture.get(ti, []):
            furn_by_page.setdefault(f["page"], []).append(f["bbox"])
        for pi, name in enumerate(images, 1):
            pb = [b for b in blocks if b["page"] == pi]
            ctx = PageCtx(INPUT / name, blocks)
            ctx.blocks = pb
            # rule-based furniture filter: blank out dropped page header/footer rects
            for r in furn_by_page.get(pi, []):
                x0, y0, x1, y1 = [int(v) for v in r]
                x0, y0 = max(0, x0 - 2), max(0, y0 - 2)
                x1, y1 = min(ctx.W, x1 + 2), min(ctx.H, y1 + 2)
                ctx.img[y0:y1, x0:x1] = 255
                ctx.ink[y0:y1, x0:x1] = 0
            ctx._owners = None
            pages[pi] = ctx
        grouping = task["grouping"]
        if grouping:
            font = ctx.font if pages else 36.0
            0
        qs_out = []
        for qi, g in enumerate(grouping["questions"], 1):
            ids = sorted(g["block_ids"], key=lambda x: int(x[1:]))
            runs = []
            for bid in ids:
                b = by_id[bid]; key = (b["page"], b["column"])
                if runs and runs[-1][0] == key:
                    runs[-1][1].append(b)
                else:
                    runs.append((key, [b]))
            frags = []
            for (page, column), bs in runs:
                ctx = pages[page]
                keep_ids = {b["id"] for b in bs}
                boxes = build_run(ctx, bs, keep_ids)
                for bx in boxes:
                    frags.append(dict(page=page, column=column, bbox=bx))
            q = dict(id=qi, number=g["number"], fragments=frags)
            # render crops: compose same-page fragments in absolute page coordinates
            # on furniture-blanked page images
            pages_im = [Image.fromarray(pages[pi].img).convert("RGB") for pi in range(1, len(images) + 1)]
            canvas = compose_fragments(pages_im, q["fragments"])
            op = OUT / f"crops/predicted/t{ti}-multi-{q['id']:02d}.png"
            canvas.save(op)
            q["full_image"] = f"crops/predicted/{op.name}"
            qs_out.append(q)
        tasks.append(dict(task=ti, images=images, questions=qs_out, grouping=grouping))
        stats.append((ti, len(qs_out), sum(len(q["fragments"]) for q in qs_out)))
    doc = dict(experiment="A1-23", variant="group_prompt_v3_post_multi",
               method="pixel ink ownership vs all blocks + XY-cut multi-region fragments + clamped padding",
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
