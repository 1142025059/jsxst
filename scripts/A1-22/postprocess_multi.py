"""A1-18: multi-region fragment post-process with pixel ink ownership + XY-cut.

Reuses A1-17 9-Task candidates and prompt_v3 grouping. For each fragment run:
 - connected-component ownership: ink components assigned to page block covering most pixels;
 - if original padded fragment bbox contains foreign ink (not owned by kept blocks), refine:
   * recursively split owned ink by major blank column/row bands;
   * if foreign ink remains inside a tight bbox, cut just above/beside the foreign cluster;
   * padding clamped so it never crosses any ink outside the tight bbox.
Non-triggered fragments keep the original A1-11 union+pad bbox unchanged.
"""
import json, sys, time
from pathlib import Path
import numpy as np, cv2
from PIL import Image

HERE = Path(__file__).resolve().parent
PROJ = HERE.parents[1]
SRC = PROJ / "data/A1-22"
INPUT = SRC / "input"
CANDS = SRC / "candidates"
GROUP = SRC / "group_prompt_v3/predictions.json"
OUT = PROJ / "data/A1-22/group_prompt_v3_post_multi"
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
                if i > 0 and j < L and (j - i) >= col_gap_min:
                    ltb = self.tight(mask, [x0, y0, x0 + i, y1])
                    rtb = self.tight(mask, [x0 + j, y0, x1, y1])
                    # require at least one peer side anchored by a significant figure block
                    # (text+figure side-by-side); prevents splitting ragged text/options columns
                    has_fig = any(((fb[0] + fb[2]) / 2 < x0 + i) or ((fb[0] + fb[2]) / 2 >= x0 + j) for fb in self.fig_boxes)
                    if (ltb is not None and rtb is not None and has_fig and
                            (ltb[3] - ltb[1]) >= hmin_v and (rtb[3] - rtb[1]) >= hmin_v):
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
            best = None
            for axis, cut in cands:
                if axis == "h":
                    parts = [(fx0, fy0, fx1, cut), (fx0, cut, fx1, fy1)]
                else:
                    parts = [(fx0, fy0, cut, fy1), (cut, fy0, fx1, fy1)]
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
                score = (fcount, 0 if axis == "h" else 1)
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
    # trigger only when a component owned by ANOTHER real block lies in the fragment bbox
    if not any((owners.get(c) is not None and owners.get(c) not in keep_ids) for c in cids):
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
            # include unowned ink only if its component bbox intersects the unpadded block union
            if cx < U[2] and cx + cw > U[0] and cy < U[3] and cy + ch > U[1]:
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
    return [pad_clamped(t, ctx.ink, W, H) for t in tights]


def main():
    t0 = time.perf_counter()
    pred = json.loads(GROUP.read_text(encoding="utf8"))
    tasks_blocks = {ti: json.loads((CANDS / f"t{ti}/blocks.json").read_text(encoding="utf8"))["blocks"]
                    for ti in sorted({t["task"] for t in pred["tasks"]})}
    tasks = []
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "crops/predicted").mkdir(parents=True, exist_ok=True)
    stats = []
    for task in pred["tasks"]:
        ti = task["task"]; images = task["images"]; blocks = tasks_blocks[ti]
        by_id = {b["id"]: b for b in blocks}
        pages = {}
        for pi, name in enumerate(images, 1):
            pb = [b for b in blocks if b["page"] == pi]
            ctx = PageCtx(INPUT / name, blocks)
            ctx.blocks = pb
            pages[pi] = ctx
        grouping = task["grouping"]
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
            # render crops
            pil_pages = {}
            pages_im = [Image.open(INPUT / n).convert("RGB") for n in images]
            parts = [pages_im[f["page"] - 1].crop(tuple(f["bbox"])) for f in q["fragments"]]
            canvas = Image.new("RGB", (max(p.width for p in parts) + 20, sum(p.height + 12 for p in parts) + 8), "white")
            yy = 10
            for p in parts:
                canvas.paste(p, (12, yy)); yy += p.height + 12
            op = OUT / f"crops/predicted/t{ti}-multi-{q['id']:02d}.png"
            canvas.save(op)
            q["full_image"] = f"crops/predicted/{op.name}"
            qs_out.append(q)
        tasks.append(dict(task=ti, images=images, questions=qs_out, grouping=grouping))
        stats.append((ti, len(qs_out), sum(len(q["fragments"]) for q in qs_out)))
    doc = dict(experiment="A1-22", variant="group_prompt_v3_post_multi",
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
