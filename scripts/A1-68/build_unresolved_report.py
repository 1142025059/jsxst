# -*- coding: utf-8 -*-
"""Build a self-contained HTML report for the bad cases still unresolved after A1-68.

Only reads existing A1-64 / A1-67 / A1-68 artifacts and original input pages.
No OCR / VLM / judge calls and no re-running of the pipeline.
"""
import base64
import html
import io
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

P = Path(r"C:\workspace\interview\____offerGiveMe\project\jsxst")
OUT = P / "results/A1-68/unresolved_report"
OUT.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(P / "scripts/A1-68"))
from a1_68_dup_check import placements_for_frags  # noqa: E402

sys.path.insert(0, str(P / "scripts/A1-64"))
import candidate_filter as cf  # noqa: E402

BASE_NEW20 = P / "data/A1-61/base_new20"
TASKS = json.loads((BASE_NEW20 / "tasks.json").read_text(encoding="utf8"))
REF = json.loads((BASE_NEW20 / "reference_source.json").read_text(encoding="utf8"))
ALL68 = json.loads((P / "data/A1-68/run5/all_decisions.json").read_text(encoding="utf8"))

C_GREEN = (0, 170, 80)
C_RED = (220, 48, 48)
C_BLUE = (37, 99, 235)
C_FIG = (147, 51, 234)
C_GRAY = (100, 116, 139)
C_MISS = (0, 168, 255)
C_EXTRA = (255, 128, 0)
C_AMBER = (180, 83, 9)
C_DARK = (15, 23, 42)


def read_json(p):
    return json.loads(Path(p).read_text(encoding="utf8"))


def esc(s):
    return html.escape(str(s), quote=True)


def get_font(size, bold=True):
    paths = [r"C:\Windows\Fonts\msyhbd.ttc", r"C:\Windows\Fonts\msyh.ttc"] if bold else [r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\arial.ttf"]
    for p in paths:
        if Path(p).exists():
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                pass
    return ImageFont.load_default()


def b64_jpeg(im, quality=92):
    if isinstance(im, np.ndarray):
        im = Image.fromarray(im)
    im = im.convert("RGB")
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=quality, optimize=True)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def compose_crop(pages_rgb, frags, pad=12, gap=12):
    pls, size = placements_for_frags(frags, pad=pad, gap=gap)
    out = np.full((size[1], size[0], 3), 255, np.uint8)
    for page, x0, y0, x1, y1, cx, cy in pls:
        out[cy:cy + (y1 - y0), cx:cx + (x1 - x0)] = pages_rgb[page - 1][y0:y1, x0:x1]
    return out


def task_maps(tid):
    images = TASKS[str(tid)]
    pages_rgb = [np.array(Image.open(BASE_NEW20 / "input" / fn).convert("RGB")) for fn in images]
    pages_gray = [np.array(Image.open(BASE_NEW20 / "input" / fn).convert("L")) for fn in images]
    return images, pages_rgb, pages_gray


def reference_frags(tid, qnum):
    t = next(x for x in REF["tasks"] if x["task"] == tid)
    q = next(q for q in t["questions"] if str(q["number"]) == str(qnum))
    return q["fragments"]


def grouping_owner(group_path, tid):
    d = read_json(group_path)
    t = next(x for x in d["tasks"] if x["task"] == tid)
    g = t["grouping"]
    owner = {}
    for q in g["questions"]:
        for bid in q["block_ids"]:
            owner[bid] = "Q" + str(q["number"])
    ignored = set(g.get("ignored_blocks", []))
    for bid in ignored:
        owner[bid] = "IGN"
    return owner, ignored, g


def load_blocks(cand_path, images, filtered):
    raw_doc = read_json(cand_path)
    if filtered:
        doc, _ = cf.filter_blocks_doc(raw_doc, BASE_NEW20 / "input", images)
        return doc["blocks"]
    return raw_doc["blocks"]


def delivered_mask(gray, crop_path, fragments):
    crop = np.array(Image.open(crop_path).convert("L"))
    H, W = gray.shape
    out = np.zeros((H, W), dtype=bool)
    pls, _ = placements_for_frags(fragments, pad=12, gap=12)
    for page, x0, y0, x1, y1, cx, cy in pls:
        if page != 1:
            continue
        h, w = y1 - y0, x1 - x0
        out[y0:y1, x0:x1] = crop[cy:cy + h, cx:cx + w] < 170
    return out


def compute_metrics(gray, ref_frags, pred_frags, crop_path):
    Pdel = delivered_mask(gray, crop_path, pred_frags)
    H, W = gray.shape
    miss = np.zeros((H, W), dtype=bool)
    extra = np.zeros((H, W), dtype=bool)
    per = []
    for rf, pf in zip(ref_frags, pred_frags):
        rb = [int(round(v)) for v in rf["bbox"]]
        pb = [int(round(v)) for v in pf["bbox"]]
        Rbox = np.zeros((H, W), dtype=bool)
        Rbox[rb[1]:rb[3], rb[0]:rb[2]] = True
        Pbox = np.zeros((H, W), dtype=bool)
        Pbox[pb[1]:pb[3], pb[0]:pb[2]] = True
        R = (gray < 170) & Rbox
        Pd = Pdel & Pbox
        mi = R & ~Pd
        ex = Pd & ~Rbox
        miss |= mi
        extra |= ex
        per.append(dict(miss=int(mi.sum()), extra=int(ex.sum()), ref_bbox=rb, pred_bbox=pb))
    return miss, extra, per


def dashed_rect(draw, box, color, width=3, dash=10, gap=6):
    x0, y0, x1, y1 = box
    def line(a, b, c, d):
        dx, dy = c - a, d - b
        ln = max(1.0, (dx * dx + dy * dy) ** 0.5)
        ux, uy = dx / ln, dy / ln
        pos = 0.0
        while pos < ln:
            e = min(ln, pos + dash)
            draw.line([(a + ux * pos, b + uy * pos), (a + ux * e, b + uy * e)], fill=color, width=width)
            pos += dash + gap
    line(x0, y0, x1, y0)
    line(x1, y0, x1, y1)
    line(x1, y1, x0, y1)
    line(x0, y1, x0, y0)


def tint_np(arr, mask_sub, color, alpha=0.78):
    if not mask_sub.any():
        return
    arr[mask_sub] = arr[mask_sub] * (1 - alpha) + np.array(color, dtype=np.float32) * alpha


def make_overlay(page_rgb, ref_frags, pred_frags, miss, extra, frag_idx=0, note=""):
    """Original-page ROI overlay + a zoom panel of the diff area."""
    rf = ref_frags[frag_idx]
    pf = pred_frags[frag_idx]
    boxes = [rf["bbox"], pf["bbox"]]
    margin = 38
    x0 = max(0, min(b[0] for b in boxes) - margin)
    y0 = max(0, min(b[1] for b in boxes) - margin)
    x1 = min(page_rgb.shape[1], max(b[2] for b in boxes) + margin)
    y1 = min(page_rgb.shape[0], max(b[3] for b in boxes) + margin)
    scale = 2.0
    crop = page_rgb[y0:y1, x0:x1]
    main = Image.fromarray(crop).resize((int(round((x1 - x0) * scale)), int(round((y1 - y0) * scale))), Image.LANCZOS)
    Wm, Hm = main.size
    arr = np.array(main).astype(np.float32)

    def scaled_mask(m):
        sub = (m[y0:y1, x0:x1] * 255).astype(np.uint8)
        return np.array(Image.fromarray(sub).resize((Wm, Hm), Image.NEAREST)) > 0

    tint_np(arr, scaled_mask(miss), C_MISS)
    tint_np(arr, scaled_mask(extra), C_EXTRA)
    main = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    d = ImageDraw.Draw(main)

    def mb(b):
        return [int(round((b[0] - x0) * scale)), int(round((b[1] - y0) * scale)),
                int(round((b[2] - x0) * scale)), int(round((b[3] - y0) * scale))]

    d.rectangle(mb(rf["bbox"]), outline=C_GREEN, width=4)
    d.rectangle(mb(pf["bbox"]), outline=C_RED, width=4)

    # legend
    f_leg = get_font(18, True)
    leg = "绿框=参考  红框=当前预测  蓝=漏墨  橙=多墨"
    tb = d.textbbox((0, 0), leg, font=f_leg)
    lw, lh = tb[2] - tb[0], tb[3] - tb[1]
    d.rectangle([8, 8, 8 + lw + 18, 8 + lh + 14], fill=(255, 255, 255), outline=(220, 225, 235), width=2)
    d.text((17, 13), leg, fill=C_DARK, font=f_leg)

    # diff callout
    diff = miss | extra
    if diff.any():
        ys, xs = np.where(diff)
        db = [max(0, int(xs.min()) - 5), max(0, int(ys.min()) - 5),
              min(page_rgb.shape[1], int(xs.max()) + 6), min(page_rgb.shape[0], int(ys.max()) + 6)]
        mdb = mb(db)
        dashed_rect(d, mdb, C_AMBER, 3, 10, 6)
        tag = f"漏 {int(miss.sum())} px · 多 {int(extra.sum())} px"
        f_tag = get_font(18, True)
        tbb = d.textbbox((0, 0), tag, font=f_tag)
        tw, th = tbb[2] - tbb[0], tbb[3] - tbb[1]
        tx = max(8, min(Wm - tw - 16, mdb[0]))
        ty = max(8, mdb[1] - th - 12) if mdb[1] > th + 24 else min(Hm - th - 8, mdb[3] + 8)
        d.rectangle([tx, ty, tx + tw + 12, ty + th + 8], fill=C_AMBER)
        d.text((tx + 6, ty + 3), tag, fill=(255, 255, 255), font=f_tag)

    # zoom panel
    panel_h = 250
    bottom = Image.new("RGB", (Wm, panel_h), (248, 250, 252))
    bd = ImageDraw.Draw(bottom)
    bd.line([(0, 0), (Wm, 0)], fill=(226, 232, 240), width=2)
    if diff.any():
        ys, xs = np.where(diff)
        zx0 = max(0, int(xs.min()) - 60)
        zy0 = max(0, int(ys.min()) - 55)
        zx1 = min(page_rgb.shape[1], int(xs.max()) + 61)
        zy1 = min(page_rgb.shape[0], int(ys.max()) + 56)
        zcrop = page_rgb[zy0:zy1, zx0:zx1]
        zh, zw = zcrop.shape[:2]
        zscale = max(2.0, min(4.0, 215.0 / max(1, zh)))
        if zw * zscale > 400:
            zscale = 400.0 / zw
        zimg = Image.fromarray(zcrop).resize((int(round(zw * zscale)), int(round(zh * zscale))), Image.LANCZOS)
        zW, zH = zimg.size
        zarr = np.array(zimg).astype(np.float32)

        def zmask(m):
            sub = (m[zy0:zy1, zx0:zx1] * 255).astype(np.uint8)
            return np.array(Image.fromarray(sub).resize((zW, zH), Image.NEAREST)) > 0

        tint_np(zarr, zmask(miss), C_MISS)
        tint_np(zarr, zmask(extra), C_EXTRA)
        zimg = Image.fromarray(np.clip(zarr, 0, 255).astype(np.uint8))
        zd = ImageDraw.Draw(zimg)

        def zmb(b):
            return [int(round((b[0] - zx0) * zscale)), int(round((b[1] - zy0) * zscale)),
                    int(round((b[2] - zx0) * zscale)), int(round((b[3] - zy0) * zscale))]

        zd.rectangle(zmb(rf["bbox"]), outline=C_GREEN, width=3)
        zd.rectangle(zmb(pf["bbox"]), outline=C_RED, width=3)
        bottom.paste(zimg, (14, 17))
        tx = min(Wm - 20, zW + 36)
        f_h = get_font(22, True)
        f_b = get_font(17, False)
        bd.text((tx, 22), "差异放大", fill=C_DARK, font=f_h)
        bd.text((tx, 62), f"漏墨 {int(miss.sum())} px  ·  多墨 {int(extra.sum())} px", fill=C_AMBER, font=get_font(19, True))
        if miss.any():
            ys2, xs2 = np.where(miss)
            bd.text((tx, 98), f"漏墨 bbox：[{int(xs2.min())}, {int(ys2.min())}, {int(xs2.max()) + 1}, {int(ys2.max()) + 1}]", fill=(71, 85, 105), font=f_b)
        if extra.any():
            ys2, xs2 = np.where(extra)
            bd.text((tx, 126), f"多墨 bbox：[{int(xs2.min())}, {int(ys2.min())}, {int(xs2.max()) + 1}, {int(ys2.max()) + 1}]", fill=(71, 85, 105), font=f_b)
        if note:
            bd.text((tx, 162), note, fill=(71, 85, 105), font=f_b)
    else:
        bd.text((20, 30), "无差异", fill=C_DARK, font=get_font(22, True))

    out = Image.new("RGB", (Wm, Hm + panel_h), (255, 255, 255))
    out.paste(main, (0, 0))
    out.paste(bottom, (0, Hm))
    return out


def label_textbox(draw, text, font):
    tb = draw.textbbox((0, 0), text, font=font)
    return tb[2] - tb[0] + 10, tb[3] - tb[1] + 6


def overlap(a, b):
    return not (a[2] <= b[0] or a[0] >= b[2] or a[3] <= b[1] or a[1] >= b[3])


def put_label_safe(draw, canvas_size, box, text, color, occupied, font):
    W, H = canvas_size
    x0, y0, x1, y1 = box
    tw, th = label_textbox(draw, text, font)
    cands = [
        (x0, y0 - th - 3), (x1 - tw, y0 - th - 3),
        (x0, y1 + 3), (x1 - tw, y1 + 3),
        (x1 + 6, (y0 + y1 - th) // 2), (x0 - tw - 6, (y0 + y1 - th) // 2),
        (x0 + 2, y0 + 2),
    ]
    chosen = None
    for cx, cy in cands:
        cx = max(4, min(W - tw - 4, cx))
        cy = max(4, min(H - th - 4, cy))
        r = (cx, cy, cx + tw, cy + th)
        if not any(overlap(r, o) for o in occupied):
            chosen = (cx, cy, r)
            break
    if chosen is None:
        cx = max(4, min(W - tw - 4, x0 + 2))
        cy = max(4, min(H - th - 4, y0 + 2))
        chosen = (cx, cy, (cx, cy, cx + tw, cy + th))
    cx, cy, r = chosen
    occupied.append(r)
    # leader line if label is outside the block
    if not (r[0] >= x0 and r[1] >= y0 and r[2] <= x1 and r[3] <= y1):
        lx = min(max((x0 + x1) // 2, r[0]), r[2])
        ly = min(max((y0 + y1) // 2, r[1]), r[3])
        draw.line([(lx, ly), ((x0 + x1) // 2, (y0 + y1) // 2)], fill=color, width=2)
    draw.rectangle(r, fill=color)
    draw.text((cx + 5, cy + 2), text, fill=(255, 255, 255), font=font)


def make_block_map(page_rgb, blocks, owner, target_q, roi, highlight_ids, scale=None):
    x0, y0, x1, y1 = [int(v) for v in roi]
    if scale is None:
        scale = min(2.0, 1120.0 / max(1, x1 - x0))
    crop = page_rgb[y0:y1, x0:x1]
    base = Image.fromarray(crop).resize((int(round((x1 - x0) * scale)), int(round((y1 - y0) * scale))), Image.LANCZOS).convert("RGBA")
    Wc, Hc = base.size
    sel = [b for b in blocks if b["page"] == 1 and not (b["x1"] <= roi[0] or b["x0"] >= roi[2] or b["y1"] <= roi[1] or b["y0"] >= roi[3])]

    def mb(b):
        return [int(round((b["x0"] - x0) * scale)), int(round((b["y0"] - y0) * scale)),
                int(round((b["x1"] - x0) * scale)), int(round((b["y1"] - y0) * scale))]

    ov = Image.new("RGBA", base.size, (0, 0, 0, 0))
    od = ImageDraw.Draw(ov)
    for b in sel:
        ow = owner.get(b["id"], "IGN")
        col = C_GRAY if ow == "IGN" else (C_BLUE if b.get("kind") == "text" else C_FIG)
        alpha = 42 if ow == target_q else 16
        od.rectangle(mb(b), fill=col + (alpha,))
    base = Image.alpha_composite(base, ov).convert("RGB")
    d = ImageDraw.Draw(base)

    # highlight bracket blocks with callout union
    hl = [b for b in sel if b["id"] in highlight_ids]
    if hl:
        ub = [min(b["x0"] for b in hl), min(b["y0"] for b in hl), max(b["x1"] for b in hl), max(b["y1"] for b in hl)]
        ub2 = [ub[0] - 4, ub[1] - 4, ub[2] + 4, ub[3] + 4]
        mapped = [int(round((ub2[0] - x0) * scale)), int(round((ub2[1] - y0) * scale)),
                  int(round((ub2[2] - x0) * scale)), int(round((ub2[3] - y0) * scale))]
        dashed_rect(d, mapped, C_RED, 4, 12, 6)

    occupied = []
    f_lab = get_font(22, True)
    for b in sorted(sel, key=lambda z: (z["y0"], z["x0"], int(z["id"][1:]))):
        ow = owner.get(b["id"], "IGN")
        col = C_GRAY if ow == "IGN" else (C_BLUE if b.get("kind") == "text" else C_FIG)
        box = mb(b)
        d.rectangle(box, outline=col, width=5 if ow == target_q else 3)
    for b in sorted(sel, key=lambda z: int(z["id"][1:])):
        ow = owner.get(b["id"], "IGN")
        col = C_GRAY if ow == "IGN" else (C_BLUE if b.get("kind") == "text" else C_FIG)
        box = mb(b)
        put_label_safe(d, (Wc, Hc), box, f"{b['id']}→{ow}", col, occupied, f_lab)

    # legend bottom
    f_leg = get_font(16, True)
    leg = "蓝=文字块  紫=图示块  灰=IGN  标签=Bxx→VLM归属（只画候选块自身框）"
    tb = d.textbbox((0, 0), leg, font=f_leg)
    lw, lh = tb[2] - tb[0], tb[3] - tb[1]
    d.rectangle([8, Hc - lh - 20, 8 + lw + 16, Hc - 8], fill=(255, 255, 255), outline=(220, 225, 235), width=1)
    d.text((16, Hc - lh - 16), leg, fill=C_DARK, font=f_leg)
    return base


def judge_for(path):
    d = read_json(path)
    r = d.get("rec", d)
    return dict(verdict=r.get("verdict"), category=r.get("category"), confidence=r.get("confidence"), reason=r.get("reason"))


def clean_question(clean_pred_path, tid, qnum):
    p = Path(clean_pred_path)
    if not p.is_absolute():
        p = P / p
    d = read_json(p)
    t = next(x for x in d["tasks"] if x["task"] == tid)
    return next(q for q in t["questions"] if str(q["number"]) == str(qnum))


# ---------------- cases ----------------
CASES = [
    dict(
        key="task81-q2", raw_task=81, local_label="A1-64/test_new20 · local T2", tid=2, qnum="2",
        ref_tid=2, clean_pred_path="data/A1-64/test_new20/clean/predictions.json",
        crop_path="data/A1-68/run5/test_new20_T2/crops/predicted/t2-multi-02.png",
        before_crop_path="data/A1-64/test_new20/clean/crops/predicted/t2-multi-02.png",
        candidate_path="data/A1-61/base_new20/candidates/t2/blocks.json", candidate_filtered=True,
        grouping_path="data/A1-64/test_new20/group_think/predictions.json",
        judge_path="data/A1-64/test_new20/judge/T2-Q2-0.json",
        status="business", status_pill="业务仍未解决 · 缺右括号", status_class="bad",
        target_q="Q2", block_roi=[40, 385, 840, 595],
        highlight_ids=["B9", "B10"],
        block_notes={
            "B9": "右括号小块，VLM 分组为 IGN，未进入 Q2 block_ids",
            "B10": "左括号小块，VLM 分组为 IGN，未进入 Q2 block_ids",
            "B8": "Q2 题干文字块",
        },
        root_title="分组把右括号两个小块判成 IGN，扩框后仍未覆盖；A1-68 只去重，不补框外内容",
        root_desc=(
            "Q2 的右括号由两个窄小 figure 块 B9/B10 组成（x=779–813，y=436–457）。"
            "VLM 分组阶段把它们放入了 <code>ignored_blocks</code>，因此 Q2 的 <code>block_ids</code> 只有 "
            "B8/B11–B14，最终预测框右边只到 x1=747，整个括号都在框外。"
            "A1-68 在 A1-64 的 Clean 结果上清掉了底部邻题公式（extra 152→0），但不能补回框外的括号：miss 56 仍保留。"
        ),
        judge_note="旧 judge v2（A1-68 前）判 fail：理由是“底部混入下一题公式且右侧括号被裁掉”。A1-68 已清掉底部公式，但未重跑 judge；右括号缺失仍在。",
        detail_note="A1-68 v2 在本题实际置白 231 px（深色重复 152 + 浅灰/抗锯齿 79），只动了底部邻题公式；题号/选项/bbox/片数均未改。",
    ),
    dict(
        key="task95-q4", raw_task=95, local_label="A1-64/test_new20 · local T16", tid=16, qnum="4",
        ref_tid=16, clean_pred_path="data/A1-64/test_new20/clean/predictions.json",
        crop_path="data/A1-64/test_new20/clean/crops/predicted/t16-multi-04.png",
        before_crop_path="data/A1-64/test_new20/clean/crops/predicted/t16-multi-04.png",
        candidate_path="data/A1-61/base_new20/candidates/t16/blocks.json", candidate_filtered=True,
        grouping_path="data/A1-64/test_new20/group_think/predictions.json",
        judge_path="data/A1-64/test_new20/judge/T16-Q4-0.json",
        status="business", status_pill="业务仍未解决 · 右括号截断", status_class="bad",
        target_q="Q4", block_roi=[50, 1100, 840, 1310],
        highlight_ids=["B78"],
        block_notes={
            "B78": "右括号小块，VLM 分组为 IGN；位于预测框右缘之外（漏 31 px）",
            "B28": "左括号小块，IGN；因落在扩框内被 Clean 保留",
            "B27": "Q4 题干文字块",
        },
        root_title="右括号 B78 被分组为 IGN，最终框右边只到 x1=789，切掉右侧括号",
        root_desc=(
            "Q4 右括号小块 B78 位于 x=808–813；VLM 分组把它放进 <code>ignored_blocks</code>。"
            "Q4 归属块 union + PAD/扩框后，预测框右边只到 x1=789；左侧 B28 落在框内被保留，右侧 B78 在框外。"
            "A1-68 本轮没有跑 test_new20 T16，Q4 仍是 A1-64 的原结果；这是缺墨/截断，不是重复墨迹。"
        ),
        judge_note="judge v2：fail · truncation · high — “预测裁图右侧截断题干末尾括号，只剩左括号，右括号缺失”.",
        detail_note="A1-68 的 5 个 Task 不包含本 Task；本页 P 值为 A1-64 strict0 原始结果，未改任何像素。",
    ),
    dict(
        key="task95-q5", raw_task=95, local_label="A1-64/test_new20 · local T16", tid=16, qnum="5",
        ref_tid=16, clean_pred_path="data/A1-64/test_new20/clean/predictions.json",
        crop_path="data/A1-64/test_new20/clean/crops/predicted/t16-multi-05.png",
        before_crop_path="data/A1-64/test_new20/clean/crops/predicted/t16-multi-05.png",
        candidate_path="data/A1-61/base_new20/candidates/t16/blocks.json", candidate_filtered=True,
        grouping_path="data/A1-64/test_new20/group_think/predictions.json",
        judge_path="data/A1-64/test_new20/judge/T16-Q5-0.json",
        status="business", status_pill="业务仍未解决 · 右括号截断", status_class="bad",
        target_q="Q5", block_roi=[50, 1230, 840, 1650],
        highlight_ids=["B36", "B86"],
        block_notes={
            "B86": "右括号小块，VLM 分组为 IGN；在预测框外（漏墨）",
            "B36": "左括号小块，IGN；预测框 x1=783 只切到其右边缘",
            "B35": "Q5 题干文字块",
            "B39": "Q5 选项 (A) 配图",
            "B40": "Q5 选项 (B) 配图",
        },
        root_title="右括号 B86 被分组为 IGN，片段 1 右边只到 x1=783，切掉右侧括号",
        root_desc=(
            "Q5 有 2 个片段：片段 1 在左栏（x0=91..783，y=1252..1629），片段 2 在右栏（x0=866..1533，y=82..388）。"
            "缺失只发生在片段 1：左括号 B36 被切掉右缘 1 px，右括号 B86 整个落在框外，共漏 34 px。"
            "B36/B86 都被 VLM 分组为 <code>ignored_blocks</code>；A1-68 本轮未跑 test_new20 T16，仍未修复。"
        ),
        judge_note="judge v2：fail · truncation · high — “预测裁图右侧截断题干末尾括号，只剩左括号，右括号缺失”.",
        detail_note="Q5 片段 2（右栏）strict 结果为 miss=0 / extra=0；本页叠加图、分块图聚焦片段 1（缺口所在）。A1-68 未改动本 Task。",
    ),
    dict(
        key="task87-q1", raw_task=87, local_label="A1-67/t8_direct · local T8", tid=8, qnum="1",
        ref_tid=8, clean_pred_path="data/A1-67/t8_direct/clean/predictions.json",
        crop_path="data/A1-68/run5/A1-67_T8/crops/predicted/t8-multi-01.png",
        before_crop_path="data/A1-67/t8_direct/clean/crops/predicted/t8-multi-01.png",
        candidate_path="data/A1-67/candidates/t8/blocks.json", candidate_filtered=False,
        grouping_path="data/A1-67/t8_direct/group_think/predictions.json",
        judge_path="data/A1-67/t8_direct/judge/T8-Q1-0.json",
        status="strict", status_pill="strict 残留 · judge v2 pass", status_class="warn",
        target_q="Q1", block_roi=[40, 240, 840, 440],
        highlight_ids=["B12"],
        block_notes={
            "B12": "题型标题“一、选择题”，IGN，Clean 阶段整块移除",
            "B14": "Q1 题干文字块",
            "B15": "Q1 右括号小块，归属 Q1",
            "B16": "Q1 左括号小块，归属 Q1",
        },
        root_title="参考框上沿与题型标题重叠，Clean 删标题后留下 strict 边界差；题目正文完整",
        root_desc=(
            "参考框 y0=295 切进了题型标题 B12（y=273–297）的底部 2 行；Clean 按语义正确移除了 B12，"
            "于是参考框内这 2 行墨迹（60 px）被记为 miss。预测框上沿 y0=260 又保留了一点标题残墨（13 px，"
            "位置 x=110–115, y=289–294），记为 extra。Q1 题干、括号和四个选项都完整，judge v2 判 pass。"
        ),
        judge_note="judge v2：pass · extra_margin_or_noise · high — “预测图题干与四个选项完整，仅顶部多出少量邻题残墨，未截断本题笔画，不影响做题。”",
        detail_note="A1-68 在 Task87 只改动了 Q16 的 51 px 重复墨迹；Q1 的像素与 A1-67 一致，strict 60/13 保持。",
    ),
    dict(
        key="task87-q11", raw_task=87, local_label="A1-67/t8_direct · local T8", tid=8, qnum="11",
        ref_tid=8, clean_pred_path="data/A1-67/t8_direct/clean/predictions.json",
        crop_path="data/A1-68/run5/A1-67_T8/crops/predicted/t8-multi-11.png",
        before_crop_path="data/A1-67/t8_direct/clean/crops/predicted/t8-multi-11.png",
        candidate_path="data/A1-67/candidates/t8/blocks.json", candidate_filtered=False,
        grouping_path="data/A1-67/t8_direct/group_think/predictions.json",
        judge_path="data/A1-67/t8_direct/judge/T8-Q11-0.json",
        status="strict", status_pill="strict 残留 · judge v2 pass", status_class="warn",
        target_q="Q11", block_roi=[830, 520, 1590, 665],
        highlight_ids=["B44"],
        block_notes={
            "B44": "上一题 Q10 选项 (D)，IGN，Clean 阶段已移除；底边 y=586 残留 1 px",
            "B51": "Q11 题干文字块",
            "B53": "Q11 左括号小块，归属 Q11",
            "B54": "Q11 右括号小块，归属 Q11",
        },
        root_title="上一题选项 D 被 Clean 移除后，底边留下 1 px 抗锯齿残点；题目正文完整",
        root_desc=(
            "Q11 预测框上沿 y0=560，覆盖了上一题 Q10 选项 (D) B44 的底边。B44 已被 Clean 判为其他题并移除，"
            "但 [1457, 586] 留下 1 个抗锯齿像素，落进 Q11 预测框内，形成 extra=1。"
            "Q11 题干、括号、选项都完整，judge v2 判 pass；这不是跨题重复块，A1-68 不会处理。"
        ),
        judge_note="judge v2：pass · extra_margin_or_noise · high — “预测裁图题干、选项完整，仅顶部多出少量空白与一个噪点，不影响做题。”",
        detail_note="A1-68 在 Task87 只改动了 Q16；Q11 strict extra=1 保持，judge v2 pass 也保持。",
    ),
]


def build_case(c):
    tid = c["tid"]
    images, pages_rgb, pages_gray = task_maps(tid)
    gray = pages_gray[0]
    page_rgb = pages_rgb[0]
    ref_frags = reference_frags(c["ref_tid"], c["qnum"])
    clean_q = clean_question(c["clean_pred_path"], tid, c["qnum"])
    pred_frags = clean_q["fragments"]
    miss, extra, per = compute_metrics(gray, ref_frags, pred_frags, P / c["crop_path"])
    before_miss = before_extra = None
    if c.get("before_crop_path"):
        bmiss, bextra, _ = compute_metrics(gray, ref_frags, pred_frags, P / c["before_crop_path"])
        before_miss, before_extra = int(bmiss.sum()), int(bextra.sum())

    owner, ignored, g = grouping_owner(P / c["grouping_path"], tid)
    blocks = load_blocks(P / c["candidate_path"], images, c["candidate_filtered"])
    block_map = make_block_map(page_rgb, blocks, owner, c["target_q"], c["block_roi"], c["highlight_ids"])

    ref_img = compose_crop(pages_rgb, ref_frags, pad=12, gap=12)
    cur_img = Image.open(P / c["crop_path"]).convert("RGB")
    overlay = make_overlay(page_rgb, ref_frags, pred_frags, miss, extra, frag_idx=0, note=c.get("detail_note", ""))

    judge = judge_for(P / c["judge_path"])
    removed = set(clean_q.get("removed", []))
    # blocks intersecting block ROI, for the table
    roi = c["block_roi"]
    sel = [b for b in blocks if b["page"] == 1 and not (b["x1"] <= roi[0] or b["x0"] >= roi[2] or b["y1"] <= roi[1] or b["y0"] >= roi[3])]
    sel.sort(key=lambda b: int(b["id"][1:]))
    rows = []
    for b in sel:
        bid = b["id"]
        ow = owner.get(bid, "IGN")
        col = C_GRAY if ow == "IGN" else (C_BLUE if b.get("kind") == "text" else C_FIG)
        note = c["block_notes"].get(bid, "本题块" if ow == c["target_q"] else "相邻题块")
        if bid in removed and "Clean" not in note:
            note = note + "；Clean 已移除"
        if bid in c["highlight_ids"]:
            note = "★ " + note
        cls = "hl" if bid in c["highlight_ids"] else ("target" if ow == c["target_q"] else "")
        txt = b.get("text", "")
        if len(txt) > 180:
            txt_show = esc(txt[:180]) + "…"
        else:
            txt_show = esc(txt)
        rows.append(
            f'<tr class="{cls}"><td><b>{esc(bid)}</b></td><td>{esc(b.get("kind", ""))}</td>'
            f'<td><code>[{b["x0"]},{b["y0"]},{b["x1"]},{b["y1"]}]</code></td>'
            f'<td class="txtcell" title="{esc(txt)}">{txt_show}</td>'
            f'<td><span class="owner {"ign" if ow == "IGN" else ""}">{esc(ow)}</span></td>'
            f'<td class="notecell">{esc(note)}</td></tr>'
        )
    table_html = f"""
    <details open><summary>展开 {len(sel)} 个候选块的 bbox / OCR 文本 / VLM 归属</summary>
      <div class="tablewrap"><table>
        <thead><tr><th>块 ID</th><th>类型</th><th>bbox（原页）</th><th>OCR 文本 / 原始 blocks</th><th>VLM 归属</th><th>说明</th></tr></thead>
        <tbody>{''.join(rows)}</tbody>
      </table></div>
    </details>"""

    status_txt = f"{c['status_pill']}"
    judge_txt = f"{judge['verdict']} · {judge['category']} · {judge['confidence']}"
    before_part = ""
    if before_miss is not None and (before_miss != int(miss.sum()) or before_extra != int(extra.sum())):
        before_part = f'<span class="chip">A1-68 前：miss {before_miss} / extra {before_extra}</span>'
    frag_note = ""
    if len(pred_frags) > 1:
        frag_note = '<span class="chip">2 个片段：片段 2 右栏 0 漏 0 多；图聚焦片段 1</span>'

    return f"""
<section class="case" id="case-{c['key']}">
  <div class="head">
    <span class="badge">raw Task {c['raw_task']}</span>
    <h2>Task{c['raw_task']} · Q{c['qnum']}</h2>
    <span class="pill {c['status_class']}">{esc(status_txt)}</span>
    <span class="chip">本地：{esc(c['local_label'])}</span>
  </div>
  <div class="body">
    <div class="chips">
      <span class="chip">当前 miss <b>{int(miss.sum())}</b> px · extra <b>{int(extra.sum())}</b> px</span>
      {before_part}
      <span class="chip">judge：{esc(judge_txt)}</span>
      {frag_note}
    </div>
    <div class="rootbox">
      <div class="root-title">{esc(c['root_title'])}</div>
      <p>{c['root_desc']}</p>
      <p class="judge-reason"><b>judge 原判理由：</b>{esc(judge['reason'])}</p>
      <p class="small">{esc(c.get('detail_note', ''))}</p>
    </div>
    <div class="grid4">
      <div class="imgbox"><div class="cap">① 标准参考裁图（参考片段重拼）</div><img class="zoomable" src="{b64_jpeg(ref_img)}"></div>
      <div class="imgbox"><div class="cap">② 当前交付裁图（A1-68 / A1-67 当前结果）</div><img class="zoomable" src="{b64_jpeg(cur_img)}"></div>
      <div class="imgbox"><div class="cap">③ 原页 ROI 差异叠加（绿=参考 / 红=当前预测 / 蓝=漏墨 / 橙=多墨）</div><img class="zoomable" src="{b64_jpeg(overlay)}"></div>
      <div class="imgbox"><div class="cap">④ 墨迹分块与 VLM 归属（候选块自身框；蓝=text / 紫=figure / 灰=IGN）</div><img class="zoomable" src="{b64_jpeg(block_map)}"></div>
    </div>
    <p class="small" style="margin-top:8px">注：分块图只画候选块自身框，不叠加参考/预测框；块表来自原始 blocks.json，归属来自 group_think/predictions.json。Q{c['qnum']} 的当前 miss/extra 与 flag 对齐。</p>
    {table_html}
  </div>
</section>"""


CSS = """
:root{--bg:#f4f6fa;--card:#fff;--ink:#172033;--muted:#667085;--line:#e3e8f0;--green:#0f9d58;--red:#d92d20;--blue:#175cd3;--amber:#b54708}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font-family:-apple-system,BlinkMacSystemFont,"Segoe UI","PingFang SC","Microsoft YaHei",sans-serif;line-height:1.55}
.wrap{max-width:1280px;margin:0 auto;padding:32px 24px 70px}
h1{font-size:27px;margin:0 0 6px;letter-spacing:-.3px}
.sub{color:var(--muted);font-size:13px;margin-bottom:18px}
.cards{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin:16px 0 20px}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:14px 15px}
.card .n{font-size:25px;font-weight:800;line-height:1.15}.card .l{font-size:12px;color:var(--muted);margin-top:4px}
.card.red .n{color:var(--red)}.card.amber .n{color:var(--amber)}.card.blue .n{color:var(--blue)}.card.ok .n{color:var(--green)}
.panel{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:16px 19px;margin:12px 0 18px}
.panel h2{font-size:17px;margin:0 0 9px}.panel h3{font-size:14px;margin:12px 0 7px}
p{margin:7px 0;font-size:13.5px}.small{font-size:12px;color:var(--muted)}
table{width:100%;border-collapse:collapse;font-size:12.3px}th,td{padding:7px 8px;border-bottom:1px solid var(--line);text-align:left;vertical-align:top}
th{background:#f8fafc;color:#475467;font-weight:700;white-space:nowrap}
td.num,th.num{text-align:right;white-space:nowrap}
.good{color:var(--green);font-weight:700}.bad{color:var(--red);font-weight:700}.mut{color:var(--muted)}
.pill{display:inline-block;padding:2px 8px;border-radius:99px;font-size:11.5px;font-weight:700;white-space:nowrap;background:#f2f4f7;color:#475467}
.pill.bad{background:#fee4e2;color:#b42318}.pill.warn{background:#fef3c7;color:#92400e}.pill.ok{background:#e8f7ee;color:#087443}
.badge{display:inline-block;background:#eef4ff;color:#175cd3;border-radius:6px;padding:2px 7px;font-size:11px;font-weight:800;margin-right:4px}
.case{border:1px solid var(--line);border-radius:14px;background:#fff;margin:20px 0;overflow:hidden}
.case .head{padding:14px 18px 11px;display:flex;flex-wrap:wrap;align-items:center;gap:8px;border-bottom:1px solid var(--line)}
.case .head h2{margin:0;font-size:17px}.case .body{padding:13px 18px 18px}
.chips{display:flex;flex-wrap:wrap;gap:7px;margin:2px 0 9px}
.chip{font-size:11.5px;padding:3px 9px;border-radius:7px;background:#f8fafc;border:1px solid var(--line);color:#344054}
.rootbox{background:#fbfcfe;border:1px solid var(--line);border-left:4px solid #175cd3;border-radius:9px;padding:10px 13px;margin:8px 0 12px}
.root-title{font-weight:800;font-size:13.5px}.judge-reason{background:#f8fafc;border:1px dashed var(--line);border-radius:7px;padding:6px 9px}
.grid4{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px;margin-top:10px}
.flow{display:flex;flex-wrap:wrap;gap:5px 9px;font-size:12px;color:#344054;line-height:1.8}.flow .step{background:#f8fafc;border:1px solid var(--line);border-radius:6px;padding:1px 8px}.flow .arr{color:#98a2b3;font-weight:700}
.imgbox{border:1px solid var(--line);border-radius:10px;overflow:hidden;background:#fff}
.imgbox .cap{font-size:11.5px;font-weight:700;padding:7px 9px;background:#f8fafc;border-bottom:1px solid var(--line);color:#344054}
.imgbox img{display:block;width:100%;height:auto;background:#fff;cursor:zoom-in}
details{margin-top:11px;border-top:1px dashed var(--line);padding-top:9px}summary{cursor:pointer;font-size:12.5px;color:var(--blue);font-weight:700}
.tablewrap{overflow-x:auto;margin-top:8px}
.txtcell{max-width:360px;word-break:break-word}.notecell{max-width:230px}
tr.hl{background:#fff1f0}tr.hl td{border-bottom-color:#fecdca}tr.target{background:#f7fff9}
.owner{display:inline-block;padding:1px 6px;border-radius:5px;background:#ecfdf3;color:#067647;font-weight:700;font-size:11px}.owner.ign{background:#f2f4f7;color:#475467}
code{background:#f2f4f7;padding:1px 5px;border-radius:4px;font-size:11.5px}
footer{margin-top:24px;color:var(--muted);font-size:11.5px}
.modal{position:fixed;inset:0;background:rgba(15,23,42,.86);display:none;align-items:center;justify-content:center;padding:22px;z-index:99}
.modal.show{display:flex}.modal img{max-width:96vw;max-height:92vh;background:#fff;border-radius:8px;box-shadow:0 10px 40px rgba(0,0,0,.4)}
.modal .close{position:fixed;top:12px;right:18px;background:#fff;border:0;border-radius:8px;padding:8px 12px;font-size:14px;font-weight:800;cursor:pointer}
@media(max-width:900px){.cards{grid-template-columns:repeat(2,1fr)}.grid4{grid-template-columns:1fr}}
"""


def main():
    cases_html = []
    summary_rows = []
    for c in CASES:
        assert (P / c["grouping_path"]).exists(), c["grouping_path"]
        assert (P / c["judge_path"]).exists(), c["judge_path"]
        section = build_case(c)
        cases_html.append(section)
        tid = c["tid"]; images, pages_rgb, pages_gray = task_maps(tid); gray = pages_gray[0]
        ref_frags = reference_frags(c["ref_tid"], c["qnum"])
        cq = clean_question(c["clean_pred_path"], tid, c["qnum"])
        miss, extra, _ = compute_metrics(gray, ref_frags, cq["fragments"], P / c["crop_path"])
        judge = judge_for(P / c["judge_path"])
        if c["status"] == "business":
            jt = f"fail · {judge['category']}（旧判/未重判）" if c["key"] == "task81-q2" else f"fail · {judge['category']}"
            jcls = "bad"
        else:
            jt = f"pass · {judge['category']}"
            jcls = "good"
        summary_rows.append(
            f'<tr><td><a href="#case-{c["key"]}"><b>Task{c["raw_task"]}-Q{c["qnum"]}</b></a></td>'
            f'<td>{esc(c["local_label"])}</td>'
            f'<td><span class="pill {c["status_class"]}">{esc(c["status_pill"])}</span></td>'
            f'<td class="num">{int(miss.sum())}</td><td class="num">{int(extra.sum())}</td>'
            f'<td><span class="{jcls}">{esc(jt)}</span></td>'
            f'<td>{esc(c["root_title"])}</td></tr>'
        )

    doc = f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>A1-68 后仍未解决的 Bad Case</title><style>{CSS}</style></head><body><div class="wrap">
<h1>A1-68 后仍未解决的 Bad Case · HTML 可视化</h1>
<div class="sub">只读汇总 A1-64 / A1-67 / A1-68 已有产物 · 0 模型调用 · 未全量重跑 · Task 编号统一采用 raw_data 口径</div>

<div class="cards">
  <div class="card red"><div class="n">5</div><div class="l">仍未解决的案例<br>Task81-Q2 / Task95-Q4 / Task95-Q5 / Task87-Q1 / Task87-Q11</div></div>
  <div class="card red"><div class="n">3</div><div class="l">业务仍未解决（缺右括号）<br>Task81-Q2、Task95-Q4、Task95-Q5</div></div>
  <div class="card amber"><div class="n">2</div><div class="l">仅 strict 口径残留<br>Task87-Q1（60+13）、Task87-Q11（extra 1）；judge v2 均 pass</div></div>
  <div class="card blue"><div class="n">0</div><div class="l">A1-68 新增 miss / 模型调用<br>当前未解决项不是 A1-68 造成的</div></div>
</div>

<div class="panel">
  <h2>一句话结论</h2>
  <p><b>A1-68 只解决“跨题重复/多余墨迹”这一类，剩下 5 个都不是它当前能处理的内容：</b>3 个是右括号小块被 VLM 分组判为 <code>IGN</code>，扩框没覆盖到，导致右侧括号缺失（Task81-Q2、Task95-Q4、Task95-Q5）；2 个是 Clean 去标题/上一题选项后留下的 strict 边界残差或 1 px 抗锯齿噪点（Task87-Q1、Q11），judge v2 已判 pass。</p>
  <p class="small">已解决的 4 个重点题（Task11-Q6、Task16-Q4、Task51-Q11、Task87-Q16）不在此重复展示；A1-68 的 5 个 Task 复跑见 <code>results/A1-68/run5_report/index_single.html</code>。</p>
</div>

<div class="panel">
  <h2>未解决清单</h2>
  <div class="tablewrap"><table>
    <thead><tr><th>案例</th><th>本地定位</th><th>状态</th><th class="num">当前 miss</th><th class="num">当前 extra</th><th>judge v2</th><th>未解决原因（一句话）</th></tr></thead>
    <tbody>{''.join(summary_rows)}</tbody>
  </table></div>
  <p class="small" style="margin-top:9px">“当前 miss/extra”按 strict0 口径在当前交付裁图上重算，数值与 A1-64/A1-67 flags 对齐；A1-68 对 Task81-Q2 只清理 extra，未补 miss；Task95 两个案例不在 A1-68 的 5 个 Task 中，保持原样；Task87 只改动了 Q16，Q1/Q11 保持原样。</p>
</div>

<div class="panel">
  <h2>如何看每个案例的四张图</h2>
  <div class="flow">
    <span class="step">① 标准参考裁图</span><span class="arr">·</span>
    <span class="step">② 当前交付裁图</span><span class="arr">·</span>
    <span class="step">③ 原页 ROI 差异叠加：绿=参考框 / 红=预测框 / 蓝=漏墨 / 橙=多墨，底部附差异放大</span><span class="arr">·</span>
    <span class="step">④ 墨迹分块 + VLM 归属：蓝=text / 紫=figure / 灰=IGN，标签 Bxx→Qn 或 Bxx→IGN，不叠加参考/预测框</span>
  </div>
  <p class="small" style="margin-top:8px">所有图只读已有产物生成；点击任意图片可放大。分块图只画候选块自身框；完整块表在每个案例下方，红行 = 造成未解决的关键块。</p>
</div>

{''.join(cases_html)}

<div class="panel">
  <h2>附：A1-68 本轮保护 / 未擦除项（不是上面 5 个业务未解决案例）</h2>
  <table>
    <thead><tr><th>Task（raw）</th><th>位置</th><th class="num">连通域数</th><th>处理</th><th>原因</th></tr></thead>
    <tbody>
      <tr><td>Task51</td><td>Q13–Q16 多题链</td><td class="num">31</td><td>review（未擦）</td><td>多题重复链（连通分量 &gt;2 题）保守保护，不自动擦除</td></tr>
      <tr><td>Task51</td><td>Q17 多片段</td><td class="num">7</td><td>keep（未擦）</td><td>副本题为多片段，保守保护不自动擦除</td></tr>
      <tr><td>Task81</td><td>目标题附近共享域</td><td class="num">1</td><td>keep</td><td>4 px 共享域无唯一 owner，保守保留</td></tr>
      <tr><td>Task87</td><td>目标题附近共享域</td><td class="num">1</td><td>keep</td><td>1 px 共享域无唯一 owner，保守保留</td></tr>
    </tbody>
  </table>
  <p class="small" style="margin-top:9px">范围说明：A1-68 只离线跑了用户点名的 5 个 Task（raw Task11、16、51、81、87），没有对 A1-64 全部 99 个 Task 做全量回归；因此不能外推“所有历史坏例都已覆盖”。本报告只回答“当前已发现的未解决项长什么样、为什么没解决”。</p>
</div>

<div class="panel">
  <h2>复现路径</h2>
  <p class="small">脚本：<code>scripts/A1-68/build_unresolved_report.py</code>；产物：<code>results/A1-68/unresolved_report/index_single.html</code>。数据：<code>data/A1-68/run5/</code>、<code>data/A1-64/test_new20/</code>、<code>data/A1-67/t8_direct/</code>、<code>data/A1-61/base_new20/</code>。所有图片 base64 内嵌，单文件自包含。</p>
</div>

<footer>本报告不调用任何 OCR/VLM/Judge 模型；A1-68 结果复用现有缓存。Task81 的 judge 原判发生在 A1-68 之前，本报告未重判。</footer>
</div>
<div class="modal" id="modal" role="dialog" aria-modal="true"><button class="close" id="modalClose" type="button">关闭</button><img id="modalImg" src="data:image/gif;base64,R0lGODlhAQABAIAAAAAAAP///yH5BAEAAAAALAAAAAABAAEAAAIBRAA7" alt="放大预览"></div>
<script>
(function(){{
  var modal=document.getElementById('modal'), img=document.getElementById('modalImg');
  document.addEventListener('click',function(e){{
    var t=e.target;
    if(t && t.classList && t.classList.contains('zoomable')){{ img.src=t.src; modal.classList.add('show'); }}
    if(t===modal || t.id==='modalClose'){{ modal.classList.remove('show'); }}
  }});
  document.addEventListener('keydown',function(e){{ if(e.key==='Escape') modal.classList.remove('show'); }});
}})();
</script>
</body></html>"""

    out = OUT / "index_single.html"
    out.write_text(doc, encoding="utf8")
    print("WROTE", out, out.stat().st_size, "bytes")


if __name__ == "__main__":
    main()