"""A1-26 HTML report: CC-rule candidates (no OCR) + VLM grouping + business judge v2.

Format follows AGENTS.md §6 with the A1-26 additions requested by the user (2026-12-20):
each case reports 分析结果 + 规则结果 + VLM 结果 + 标准标注结果; ref|pred combined compare
image; candidate-block ownership view (Bxx -> Qn/IGN) with block table; no overview/zoom;
base64 embedded.
"""
import base64
import html
import importlib.util
import io
import json
from collections import Counter
from pathlib import Path

from PIL import Image, ImageDraw
import numpy as np

HERE = Path(__file__).resolve().parent
PROJ = HERE.parents[1]
W = PROJ / "data/A1-27"
TAG = "group_prompt_v3_post_multi_expand"
W25 = PROJ / "data/A1-25"
D24 = PROJ / "data/A1-24"
INPUT = D24 / "input"
OUT = PROJ / "results/A1-27/ocr_expand_report.html"
TASK_IDS = [8, 12, 13, 16, 17]
BAD13 = ["T8-Q1-0", "T8-Q3-0", "T8-Q4-0", "T8-Q13-0", "T12-Q1-0", "T12-Q3-0",
         "T13-Q1-0", "T13-Q3-0", "T13-Q5-0", "T16-Q13-0", "T16-Q14-0",
         "T17-Q6-0", "T17-Q14-0"]

spec = importlib.util.spec_from_file_location("br25", PROJ / "scripts/A1-25/build_report.py")
br = importlib.util.module_from_spec(spec)
spec.loader.exec_module(br)
cspec = importlib.util.spec_from_file_location("cc25r", PROJ / "scripts/A1-25/crop_compose.py")
cc = importlib.util.module_from_spec(cspec)
cspec.loader.exec_module(cc)

COL_REF = br.COL_REF
COL_PRED = br.COL_PRED
KIND_COL = br.KIND_COL
COL_IGN = br.COL_IGN


def load(p):
    return json.loads(Path(p).read_text(encoding="utf8"))


def esc(s):
    return html.escape(str(s), quote=True)


def b64(im, q=72, max_w=1050):
    if im.width > max_w:
        im = im.resize((max_w, max(1, int(round(im.height * max_w / im.width)))), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=q, optimize=True)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def main():
    comp = load(W / TAG / "comparison.json")
    flags_doc = load(W / "flags.json")
    flags = flags_doc["flags"]
    judge_doc = load(W / "judge/predictions.json")
    judge = {r["case_id"]: r for r in judge_doc["rows"]}
    pred_doc = load(W / TAG / "predictions.json")
    ref_doc = load(W / "reference_source.json")
    grp_doc = load(W / "group_prompt_v3/predictions.json")
    gpnt = load(W / "group_prompt_v3/timing.json")
    tasks_map = load(W / "tasks.json")
    cand_ov = load(W / "candidates/overview.json")
    freeze = load(W / "freeze.json")

    pred_ttasks = {t["task"]: t for t in pred_doc["tasks"]}
    ref_tasks = {t["task"]: t for t in ref_doc["tasks"]}
    grp_tasks = {t["task"]: t for t in grp_doc["tasks"]}
    pred_q = {}
    for ti, t in pred_ttasks.items():
        d = {}
        for q in t["questions"]:
            d.setdefault(str(q["number"]), q)
        pred_q[ti] = d
    ref_q = {}
    for ti, t in ref_tasks.items():
        d = {}
        for q in t["questions"]:
            d.setdefault(str(q["number"]), q)
        ref_q[ti] = d

    # A1-25 rev2 baseline status
    f25 = {f"T{f['task']}-Q{f['key'][0]}-{f['key'][1]}": f for f in load(W25 / "flags.json")["flags"]}
    j25 = {r["case_id"]: r for r in load(W25 / "judge/predictions.json")["rows"]}

    def status25(cid):
        if cid not in f25:
            return "规则通过"
        v = j25.get(cid, {}).get("verdict")
        return f"judge {v}" if v else "flag"

    def status26(cid):
        fl = fl_by_id.get(cid)
        if fl is None:
            return ("pass_rule", "规则 0 容差通过")
        r = judge.get(cid, {})
        if r.get("verdict") == "pass":
            return ("pass_judge", "judge(v2) pass")
        return ("fail", f"judge(v2) fail · {r.get('category')}")

    fl_by_id = {f"T{f['task']}-Q{f['key'][0]}-{f['key'][1]}": f for f in flags}
    case_by_id = {c["case_id"]: c for c in comp["cases"]}
    all_cids = []
    for ti in TASK_IDS:
        for num in sorted(ref_q[ti], key=lambda x: int(x)):
            cid = f"T{ti}-Q{num}-0"
            all_cids.append(cid)

    # ---------- aggregate
    rows_t = []
    for ti in TASK_IDS:
        cf = [f for f in flags if f["task"] == ti]
        jp = sum(1 for f in cf if judge.get(f"T{ti}-Q{f['key'][0]}-{f['key'][1]}", {}).get("verdict") == "pass")
        jf = sum(1 for f in cf if judge.get(f"T{ti}-Q{f['key'][0]}-{f['key'][1]}", {}).get("verdict") == "fail")
        jn = sum(1 for f in cf if judge.get(f"T{ti}-Q{f['key'][0]}-{f['key'][1]}", {}).get("verdict") is None)
        pq = len(pred_q[ti]); rq = len(ref_q[ti])
        rows_t.append(dict(task=ti, rq=rq, pq=pq, missing=max(0, rq - pq), rule=rq - len(cf), flag=len(cf),
                           jp=jp, jf=jf, jn=jn, ok=rq - len(cf) + jp))
    A = dict(rq=sum(r["rq"] for r in rows_t), pq=sum(r["pq"] for r in rows_t), rule=sum(r["rule"] for r in rows_t),
             flag=sum(r["flag"] for r in rows_t), jp=sum(r["jp"] for r in rows_t), jf=sum(r["jf"] for r in rows_t),
             jn=sum(r["jn"] for r in rows_t), ok=sum(r["ok"] for r in rows_t))
    A25 = load(W25 / "group_prompt_v3_post_multi/comparison.json")
    A25f = load(W25 / "flags.json")
    A25j = {r["case_id"]: r for r in load(W25 / "judge/predictions.json")["rows"]}
    ok25 = 0
    for ti in TASK_IDS:
        cf25 = [f for f in A25f["flags"] if f["task"] == ti]
        jp25 = sum(1 for f in cf25 if A25j.get(f"T{ti}-Q{f['key'][0]}-{f['key'][1]}", {}).get("verdict") == "pass")
        ok25 += 19 if ti != 17 else 22
        ok25 -= 0
    ok25 = 0
    for t in A25["tasks"]:
        if t["task"] in TASK_IDS:
            ti = t["task"]
            cf25 = [f for f in A25f["flags"] if f["task"] == ti]
            jp25 = sum(1 for f in cf25 if A25j.get(f"T{ti}-Q{f['key'][0]}-{f['key'][1]}", {}).get("verdict") == "pass")
            ok25 += t["reference_questions"] - len(cf25) + jp25
    ok25_tasks = sum(1 for t in A25["tasks"] if t["task"] in TASK_IDS and
                     (t["reference_questions"] - len([f for f in A25f["flags"] if f["task"] == t["task"]])
                      + sum(1 for f in A25f["flags"] if f["task"] == t["task"] and A25j.get(f"T{t['task']}-Q{f['key'][0]}-{f['key'][1]}", {}).get("verdict") == "pass")) == t["reference_questions"])

    cat_fail = Counter()
    for f in flags:
        cid = f"T{f['task']}-Q{f['key'][0]}-{f['key'][1]}"
        r = judge.get(cid, {})
        if r.get("verdict") != "pass":
            cat_fail[r.get("category") or "invalid_output"] += 1
    missing_cids = [c for c in all_cids if c.split("-")[1][1:] not in pred_q[int(c.split("-")[0][1:])]]
    non_flag_fail = [c for c in all_cids if c not in fl_by_id and status26(c)[0] == "fail"]

    # ---------- badge stats tables
    trows = []
    for r in rows_t:
        ok = r["ok"] == r["rq"]
        trows.append(
            f'<tr class="{"hl" if not ok else ""}"><td>T{r["task"]:02d}</td><td>{r["rq"]}</td><td>{r["pq"]}</td>'
            f'<td>{r["missing"]}</td><td>{r["rule"]}</td><td>{r["flag"]}</td><td>{r["jp"]} / {r["jf"]} / {r["jn"]}</td>'
            f'<td><span class="{"ok" if ok else "bad"}">{"通过" if ok else "未通过"} {r["ok"]}/{r["rq"]}</span></td></tr>')

    bad_rows = []
    for cid in BAD13:
        st, stxt = status26(cid)
        fl = fl_by_id.get(cid)
        if fl:
            r = judge.get(cid, {})
            rule_s = f'flag（{esc(", ".join(fl.get("reasons", [])))}）'
            j_s = f'{r.get("verdict")} · {esc(r.get("category"))} · {esc(r.get("confidence"))}<br><span class="meta2">{esc(r.get("reason"))}</span>'
        else:
            rule_s = "通过（0 容差）"
            j_s = "—（未进 judge）"
        bad_rows.append(
            f'<tr class="{"hl" if st == "fail" else ""}"><td>{cid}</td><td>{esc(status25(cid))}</td>'
            f'<td>{rule_s}</td><td>{j_s}</td><td>{esc(stxt)}</td><td><a href="#{cid}">对比 + 分块 + 归属 ↓</a></td></tr>')

    frows = []
    for f in flags:
        cid = f"T{f['task']}-Q{f['key'][0]}-{f['key'][1]}"
        r = judge.get(cid, {})
        fr = max(f.get("fragments", []) or [{"miss_px": 0, "extra_px": 0}], key=lambda x: x.get("miss_px", 0) + x.get("extra_px", 0))
        mi, ex = fr.get("miss_px"), fr.get("extra_px")
        vcls = "ok" if r.get("verdict") == "pass" else "bad"
        tag = ' <span class="tag">bad13</span>' if cid in BAD13 else ""
        frows.append(
            f"<tr><td>{cid}{tag}</td><td>{esc(', '.join(f.get('reasons', [])))}</td><td>{mi} / {ex}</td>"
            f"<td><span class='{vcls}'>{esc(r.get('verdict'))}</span>"
            f"{' <span class=\"tag new\">输出非法</span>' if r.get('parse_error') else ''}</td>"
            f"<td>{esc(r.get('category'))}</td><td>{esc(r.get('confidence'))}</td><td>{esc(r.get('reason'))}</td>"
            f"<td><a href='#{cid}'>证据 ↓</a></td></tr>")

    # ---------- block stats table
    bstats_rows = []
    cleanup = load(W / "candidates/cleanup_stats.json")
    for ov in cand_ov:
        bstats_rows.append(
            f"<tr><td>T{ov['task']:02d}</td><td>{ov['pages']}</td><td>{ov['blocks']}</td>"
            f"<td>{ov['text']}</td><td>{ov['figure']}</td><td>{ov.get('snapped', 0)}</td>"
            f"<td>{ov['blocks'] / max(1, ov['pages']):.1f}</td></tr>")

    # ---------- evidence images/cards
    page_cache = {}
    blocks_cache = {}
    def page_img(ti, pno):
        k = (ti, pno)
        if k not in page_cache:
            page_cache[k] = Image.open(INPUT / tasks_map[str(ti)][pno - 1]).convert("RGB")
        return page_cache[k]

    def qfrags(ti, num):
        r = ref_q[ti].get(str(num))
        p = pred_q[ti].get(str(num))
        return (r["fragments"] if r else []), (p["fragments"] if p else None)

    def make_ref_crop(ti, num):
        rf, _ = qfrags(ti, num)
        pages = [page_img(ti, p) for p in range(1, len(tasks_map[str(ti)]) + 1)]
        return cc.compose_fragments(pages, [dict(page=f["page"], bbox=[int(round(v)) for v in f["bbox"]]) for f in rf])

    def make_pred_crop(ti, num):
        p = pred_q[ti].get(str(num))
        if not p:
            return None
        return Image.open(W / TAG / p["full_image"]).convert("RGB")

    def compare_img(ref_im, pred_im, header=32, gap=14):
        a = ref_im
        if pred_im is None:
            b = Image.new("RGB", (420, a.height), (255, 255, 255))
            d0 = ImageDraw.Draw(b)
            d0.text((14, a.height // 2 - 8), "VLM grouping did not output this question", fill=(160, 30, 30), font=br.load_font(16))
        else:
            b = pred_im
        H = max(a.height, b.height)
        def fit(im):
            if im.height == H:
                return im
            return im.resize((max(1, round(im.width * H / im.height)), H), Image.LANCZOS)
        a, b = fit(a), fit(b)
        w = a.width + gap + b.width
        out = Image.new("RGB", (w, H + header), (255, 255, 255))
        dr = ImageDraw.Draw(out)
        f = br.load_font(18)
        dr.rectangle([0, 0, a.width, header], fill=COL_REF)
        dr.text((10, 6), "标准标注结果（参考）", font=f, fill=(255, 255, 255))
        dr.rectangle([a.width + gap, 0, w, header], fill=COL_PRED)
        dr.text((a.width + gap + 10, 6), "VLM 结果（预测交付）", font=f, fill=(255, 255, 255))
        out.paste(a, (0, header))
        out.paste(b, (a.width + gap, header))
        dr.rectangle([a.width, header, a.width + gap, H + header], fill=(205, 210, 220))
        return out

    def add_header(im, line1, line2, color):
        hh = 52 if line2 else 30
        out = Image.new("RGB", (im.width, im.height + hh), (255, 255, 255))
        dr = ImageDraw.Draw(out)
        dr.rectangle([0, 0, im.width, hh], fill=color)
        f = br.load_font(17)
        dr.text((10, 6), line1, font=f, fill=(255, 255, 255))
        if line2:
            dr.text((10, 28), line2, font=br.load_font(14), fill=(255, 255, 255))
        out.paste(im, (0, hh))
        dr.rectangle([0, hh, im.width - 1, im.height + hh - 1], outline=color, width=3)
        return out

    def std_panel(ref_im):
        im = ref_im.copy()
        dr = ImageDraw.Draw(im)
        dr.rectangle([0, 0, im.width - 1, im.height - 1], outline=COL_REF, width=4)
        return add_header(im, "标准标注结果（参考裁图，绿框=本题参考片段）", None, COL_REF)

    def pred_panel(pred_im):
        if pred_im is None:
            im = Image.new("RGB", (460, 220), (255, 255, 255))
            dr = ImageDraw.Draw(im)
            dr.text((20, 96), "VLM 分组未输出该题号（漏题）", font=br.load_font(18), fill=(160, 30, 30))
            return add_header(im, "VLM 结果：无预测", None, COL_PRED)
        im = pred_im.copy()
        dr = ImageDraw.Draw(im)
        dr.rectangle([0, 0, im.width - 1, im.height - 1], outline=COL_PRED, width=4)
        return add_header(im, "VLM 结果（预测交付裁图，红框=本题预测片段）", None, COL_PRED)

    def rule_panel(ti, num, rf, pf, fl):
        # per-pair ink diff masks using the same ink rule as evaluate.py (gray<170)
        pairstats = []
        if fl:
            for fr in fl.get("fragments", []):
                pairstats.append(dict(page=fr.get("page"), ref_bbox=fr.get("ref_bbox"),
                                      pred_bbox=fr.get("pred_bbox"),
                                      miss_px=fr.get("miss_px", 0), extra_px=fr.get("extra_px", 0)))
        pages = sorted({f["page"] for f in (rf or [])} | ({f["page"] for f in pf} if pf else set())) or [1]
        panels = []
        for pno in pages:
            box = page_img(ti, pno)
            Wp, Hp = box.size
            gray = np.array(box.convert("L"))
            m = gray < 170
            rbs = [f["bbox"] for f in (rf or []) if f["page"] == pno]
            pbs = [f["bbox"] for f in (pf or []) if f["page"] == pno]
            allb = rbs + pbs
            if not allb:
                continue
            mx = 45
            x0 = max(0, int(min(b[0] for b in allb) - mx)); y0 = max(0, int(min(b[1] for b in allb) - mx))
            x1 = min(Wp, int(max(b[2] for b in allb) + mx)); y1 = min(Hp, int(max(b[3] for b in allb) + mx))
            # native ROI image + diff mask in ROI coords
            roi = box.crop((x0, y0, x1, y1)).convert("RGB")
            ra = np.array(roi)
            Rw, Rh = x1 - x0, y1 - y0
            miss_m = np.zeros((Rh, Rw), bool); extra_m = np.zeros((Rh, Rw), bool)
            for ps in pairstats:
                if ps.get("page") != pno or not ps.get("ref_bbox") or not ps.get("pred_bbox"):
                    continue
                rb = [int(round(v)) for v in ps["ref_bbox"]]; pb = [int(round(v)) for v in ps["pred_bbox"]]
                rx0, ry0, rx1, ry1 = max(0, rb[0]), max(0, rb[1]), min(Wp, rb[2]), min(Hp, rb[3])
                px0, py0, px1, py1 = max(0, pb[0]), max(0, pb[1]), min(Wp, pb[2]), min(Hp, pb[3])
                if rx1 <= rx0 or ry1 <= ry0 or px1 <= px0 or py1 <= py0:
                    continue
                # pixel masks in absolute page coords (as evaluate.ink_metrics)
                oy, ox = min(ry0, py0), min(rx0, px0)
                Hc, Wc = max(ry1, py1) - oy, max(rx1, px1) - ox
                R = np.zeros((Hc, Wc), bool); P = np.zeros_like(R)
                R[ry0 - oy:ry1 - oy, rx0 - ox:rx1 - ox] = m[ry0:ry1, rx0:rx1]
                P[py0 - oy:py1 - oy, px0 - ox:px1 - ox] = m[py0:py1, px0:px1]
                miss = R & ~P; extra = P & ~R
                # paste into ROI mask (clip)
                def paste_mask(dst, src):
                    sy0, sx0 = oy - y0, ox - x0
                    ty0, tx0 = max(0, sy0), max(0, sx0)
                    ty1 = min(Rh, sy0 + Hc); tx1 = min(Rw, sx0 + Wc)
                    if ty1 > ty0 and tx1 > tx0:
                        dst[ty0:ty1, tx0:tx1] |= src[ty0 - sy0:ty1 - sy0, tx0 - sx0:tx1 - sx0]
                paste_mask(miss_m, miss); paste_mask(extra_m, extra)
            # dilate 1px for visibility
            def dil(a):
                out = a.copy()
                out[1:, :] |= a[:-1, :]; out[:-1, :] |= a[1:, :]
                out[:, 1:] |= a[:, :-1]; out[:, :-1] |= a[:, 1:]
                out[1:, 1:] |= a[:-1, :-1]; out[:-1, :-1] |= a[1:, 1:]
                out[1:, :-1] |= a[:-1, 1:]; out[:-1, 1:] |= a[1:, :-1]
                return out
            miss_m = dil(miss_m); extra_m = dil(extra_m)
            ra2 = (ra.astype(np.float32) * 0.45 + 255 * 0.55).astype(np.uint8)
            ra2[miss_m] = (30, 80, 255)     # 漏墨（参考有墨、预测没有）蓝
            ra2[extra_m] = (255, 140, 0)    # 多墨（预测有墨、参考没有）橙
            crop = Image.fromarray(ra2)
            # scale to fit width 950
            sc = min(2.0, 950 / crop.width)
            if abs(sc - 1.0) > 0.01:
                crop = crop.resize((max(1, round(crop.width * sc)), max(1, round(crop.height * sc))), Image.LANCZOS)
            dr = ImageDraw.Draw(crop)
            tx = lambda v: (v - x0) * sc; ty = lambda v: (v - y0) * sc
            for rb in rbs:
                dr.rectangle([tx(rb[0]), ty(rb[1]), tx(rb[2]), ty(rb[3])], outline=COL_REF, width=3)
            for pb in pbs:
                dr.rectangle([tx(pb[0]), ty(pb[1]), tx(pb[2]), ty(pb[3])], outline=COL_PRED, width=3)
            if len(pages) > 1:
                dr.rectangle([4, 4, 150, 28], fill=(255, 255, 255))
                dr.text((8, 6), f"第 {pno} 页", font=br.load_font(15), fill=(30, 40, 60))
            panels.append(crop)
        if not panels:
            panels = [Image.new("RGB", (460, 160), (255, 255, 255))]
        gap = 10
        w = max(p.width for p in panels)
        h = sum(p.height for p in panels) + gap * (len(panels) - 1)
        strip = Image.new("RGB", (w, h), (255, 255, 255))
        yy = 0
        for p in panels:
            strip.paste(p, (0, yy)); yy += p.height + gap
        if fl:
            miss_tot = sum(int(x.get("miss_px") or 0) for x in pairstats)
            extra_tot = sum(int(x.get("extra_px") or 0) for x in pairstats)
            rtxt = "+".join(fl.get("reasons", []))
            l1 = f"规则结果：flag {rtxt} · miss {miss_tot}px · extra {extra_tot}px"
        else:
            l1 = "规则结果：通过（0 容差）"
        l2 = "绿框=参考片段 红框=预测片段 蓝=漏墨像素（参考有/预测无） 橙=多墨像素（预测有/参考无）"
        if pf is None:
            l2 = "预测无该题（VLM 分组未输出题号），仅显示参考片段"
        return add_header(strip, l1, l2, (72, 86, 120))

    ocr_cache = {}
    def analysis_panel(ti, num, owner, bdoc, rf, pf, grp):
        pages = sorted({x["page"] for x in (rf or [])} | ({x["page"] for x in pf} if pf else set())) or [1]
        raw_panels, blk_panels = [], []
        for pno in pages:
            key = (ti, pno)
            if key not in ocr_cache:
                ocr_cache[key] = load(W / f"ocr_qwen35/t{ti}_p{pno}_loc.json")["lines"]
            raw_ov, _roi = br.raw_ocr_overlay(page_img(ti, pno), ocr_cache[key], rf or [], pf or [], pno, margin=60, max_w=1050)
            ov, roi = br.block_overlay(page_img(ti, pno), bdoc, owner, rf or [], pf or [], pno, margin=60, max_w=1050)
            for im in (raw_ov, ov):
                if len(pages) > 1:
                    dr = ImageDraw.Draw(im)
                    dr.rectangle([4, 4, 150, 28], fill=(255, 255, 255))
                    dr.text((8, 6), f"第 {pno} 页", font=br.load_font(15), fill=(30, 40, 60))
            raw_panels.append(raw_ov.copy()); blk_panels.append(ov.copy())
        def stack(ps):
            gap = 10
            w = max(p.width for p in ps); h = sum(p.height for p in ps) + gap * (len(ps) - 1)
            st = Image.new("RGB", (w, h), (255, 255, 255)); yy = 0
            for p in ps:
                st.paste(p, (0, yy)); yy += p.height + gap
            return st
        raw_strip = add_header(stack(raw_panels),
            "分块视图① 原始 OCR 行（qwen3.5-ocr 模型直接返回，未做任何后处理）", None, (0, 132, 118))
        n_own = len([b for q in grp["questions"] if str(q["number"]) == str(num) for b in q["block_ids"]])
        blk_strip = add_header(stack(blk_panels),
            f"分块视图② 后处理候选块 + VLM 归属（归属本题 {n_own} 块）",
            "只画候选块自身框：蓝=文字块 紫=图示/残墨块 灰=IGN；标签 Bxx→Qn/IGN；不叠加参考/预测框", (40, 110, 100))
        return raw_strip, blk_strip


    def build_card(cid):
        ti = int(cid.split("-")[0][1:]); num = cid.split("-")[1][1:]; occ = int(cid.split("-")[2])
        fl = fl_by_id.get(cid)
        jr = judge.get(cid, {})
        rf, pf = qfrags(ti, num)
        ref_im = make_ref_crop(ti, num)
        pred_im = make_pred_crop(ti, num)
        grp = grp_tasks[ti]["grouping"]
        owner = {}
        for q in grp["questions"]:
            for bid in q["block_ids"]:
                owner[bid] = "Q" + str(q["number"])
        for bid in (grp.get("ignored_blocks") or []):
            owner[bid] = "IGN"
        if ti not in blocks_cache:
            blocks_cache[ti] = load(W / f"candidates/t{ti}/blocks.json")
        bdoc = blocks_cache[ti]
        raw_strip, blk_strip = analysis_panel(ti, num, owner, bdoc, rf, pf, grp)
        imgs = [std_panel(ref_im), rule_panel(ti, num, rf, pf, fl), pred_panel(pred_im), raw_strip, blk_strip]
        uris = [b64(x, q=70, max_w=900) for x in imgs]
        if fl is None:
            badge = '<span class="ok">规则通过</span>'
        else:
            vcls = "ok" if jr.get("verdict") == "pass" else "bad"
            badge = f'<span class="bad">规则 flag</span> ｜ judge(v2) <span class="{vcls}">{esc(jr.get("verdict"))}</span> · {esc(jr.get("category"))} · {esc(jr.get("confidence"))}'
            if jr.get("parse_error"):
                badge += f' <span class="tag new">judge 输出非法：{esc(jr.get("parse_error"))}</span>'
        jline = f'<div class="meta2" style="margin-top:3px">judge(v2) reason：{esc(jr.get("reason"))}</div>' if jr else ""
        return (f'<section class="case" id="{cid}"><div class="title">{cid} <span class="titlebadge">{badge}</span></div>{jline}'
                f'<div class="grid4">'
                f'<div class="cell"><img src="{uris[0]}"></div>'
                f'<div class="cell"><img src="{uris[1]}"></div>'
                f'<div class="cell"><img src="{uris[2]}"></div>'
                f'<div class="cell"><img src="{uris[3]}"><img src="{uris[4]}" style="margin-top:8px"></div>'
                f'</div></section>')

    def grp_q_blocks(grp, num):
        return [b for q in grp["questions"] if str(q["number"]) == str(num) for b in q["block_ids"]]

    # cards for all flags (61)
    cards = []
    for f in flags:
        cid = f"T{f['task']}-Q{f['key'][0]}-{f['key'][1]}"
        cards.append(build_card(cid))

    # extra summary numbers
    def _fr(f):
        frs = f.get("fragments") or [{}]
        return max(frs, key=lambda x: (x.get("miss_px") or 0) + (x.get("extra_px") or 0))
    miss0 = sum(1 for f in flags if (_fr(f).get("miss_px") or 0) == 0)
    miss_pos = [(f"T{f['task']}-Q{f['key'][0]}-{f['key'][1]}", _fr(f).get("miss_px"), _fr(f).get("extra_px")) for f in flags if (_fr(f).get("miss_px") or 0) > 0]
    extra_vals = sorted([(_fr(f).get("extra_px") or 0) for f in flags])
    extra_med = extra_vals[len(extra_vals)//2] if extra_vals else 0
    extra_max = extra_vals[-1] if extra_vals else 0
    rule25 = 98 - len(A25f["flags"])
    jp25 = sum(1 for r in A25j.values() if r.get("verdict") == "pass")
    jf25 = sum(1 for r in A25j.values() if r.get("verdict") == "fail")
    cat27 = Counter((r.get("verdict"), r.get("category")) for r in judge_doc["rows"])
    post_sec = pred_doc["total"]["seconds"]
    title = "A1-27 · OCR + VLM 主线 + 扩框策略（允许少量冗余）报告"
    body = f"""<h1>{title}</h1>
<div class="top">方案：<b>回归 A1-25 rev2 的 OCR + VLM 方案</b>（qwen3.5-ocr 行块、无 <code>line_merge</code>、残余墨迹独立成 figure 小块交 VLM 归属、无规则吸附、多片段紧贴纵向拼接）→ 新增<b>扩框策略</b>（<code>scripts/A1-27/postprocess_expand.py</code>）：每个题目片段的 bbox 由 VLM 归属块并集 + <code>PAD=(4,3,5,4)</code> 后，再按页中位文字行高向外扩 <code>EX=max(10, round(0.45*font))</code>、<code>EY=max(14, round(1.5*font))</code>（T8/T12/T13/T16/T17 实际 EX/EY≈18/59、12/41、12/41、13/44、11/36 px），把 OCR 没框到的公式/上标墨迹纳入交付框；涂白非法墨迹时，若残余 figure 块（如 T17-Q14 的 B78/B85 花括号公式碎片）的墨迹连通域<b>完全落在扩框后的片段 bbox 内</b>则保留不涂白，邻题文字块仍涂白。judge 采用<b>业务口径 v2</b>（<code>prompt_judge_v2.txt</code>：允许少量多余内容/噪点，不影响做题即 pass；截断、缺必要内容、大量多余或直接多出整图/整题才 fail）。<br>
说明：扩框只改后处理；<b>未重新 OCR、未重新跑 VLM 分组</b>，直接复用 A1-25 rev2 的 candidates 与 group_prompt_v3 预测；工作目录 data/A1-27/（冻结哈希见 freeze.json）。<br>
汇报格式（AGENTS.md §6 + 用户 2026-12-20 新要求）：每个 flag 案例的四项结果全部用图给（2×2 网格，图中自带标题条）——<b>标准标注结果</b>（参考裁图+绿框）｜<b>规则结果</b>（原页 ROI：绿框=参考、红框=预测、蓝=漏墨像素、橙=多墨像素，标 miss/extra px）｜<b>VLM 结果</b>（预测交付裁图+红框）｜<b>分析结果</b>（分块视图①原始 OCR 行 + 分块视图②后处理候选块与 VLM 归属，均只画自身框、不叠加参考/预测框）；无 overview/zoom；图片 base64 内嵌。</div>
<div class="stats">
  <div class="stat"><b>{A['ok']} / {A['rq']}</b>合计通过（规则 {A['rule']} + judge(v2) pass {A['jp']}）：{A['ok']/A['rq']*100:.2f}% ｜ A1-25 rev2：{ok25}/{A['rq']}（规则 {rule25} + judge {jp25}，{ok25/A['rq']*100:.2f}%）</div>
  <div class="stat"><b>{A['rule']} / {A['rq']}</b>strict0 规则通过｜ flag {A['flag']}（扩框使 bbox 矩形覆盖邻行墨迹，strict0 急剧升高）</div>
  <div class="stat"><b>{A['jp']} pass / {A['jf']} fail / {A['jn']} 非法</b>judge（业务口径 v2；含 2 条解析失败已同 prompt 重试）</div>
  <div class="stat"><b>{A['pq']} / {A['rq']}</b>预测题数（漏 {A['rq']-A['pq']} 题：{esc('、'.join(missing_cids) or '无')}）</div>
  <div class="stat"><b>{sum(1 for r in rows_t if r['ok']==r['rq'])} / 5</b>Task 全题通过 ｜ A1-25 rev2：{ok25_tasks}/5</div>
  <div class="stat"><b>miss=0 的 flag：{miss0} / {len(flags)}</b>（扩框后只有 {len(miss_pos)} 题仍有非零 miss；extra 中位 {extra_med}、最大 {extra_max} px）</div>
</div>

<section class="case">
  <div class="title">逐 Task 结果</div>
  <table><thead><tr><th>Task</th><th>参考题</th><th>VLM 预测题</th><th>漏题</th><th>规则通过</th><th>flag</th><th>judge pass/fail/非法</th><th>合计（规则+judge v2）</th></tr></thead>
  <tbody>{''.join(trows)}</tbody></table>
  <div class="sub">口径：规则 strict0（原图墨迹，miss&gt;0 或 extra&gt;0 或片数/页序不一致即 flag）→ judge v2 业务口径（允许少量多余/噪点不影响做题即 pass；截断/缺必要内容/大量多余/多出整图整题 fail）。合计 = 规则通过 + judge pass。对比 A1-25 rev2（同一 OCR 分组预测，无扩框）：规则 {rule25}/98 + judge {jp25} pass = {ok25}/98，{ok25_tasks}/5 Task。</div>
</section>

<section class="case">
  <div class="title">13 个 bad case 对照（A1-25 rev2 → A1-27）</div>
  <table><thead><tr><th>Case</th><th>A1-25 rev2</th><th>A1-27 规则结果</th><th>A1-27 VLM 结果（judge v2）</th><th>A1-27 结论</th><th>证据</th></tr></thead>
  <tbody>{''.join(bad_rows)}</tbody></table>
</section>

<section class="case">
  <div class="title">候选块（复用 A1-25 rev2：OCR 行块 + 残余墨迹 figure 块，均无规则归属）统计</div>
  <table><thead><tr><th>Task</th><th>页数</th><th>候选块</th><th>文字块</th><th>图示/残墨块</th><th>snap 扩框的块数</th><th>每页块数</th></tr></thead>
  <tbody>{''.join(bstats_rows)}</tbody></table>
  <div class="sub">A1-25 rev2 候选块规则：qwen3.5-ocr 每行独立成文字块（无 line_merge）；残余墨迹（≥12px 连通域）独立成 figure 小块，<b>不做规则吸附、归属交 VLM</b>；A1-23 <code>snap_blocks_to_ink</code> 只对“多数像素落在 OCR 行框内”的墨迹连通域做逐块扩框（cap=0.75*font）；家具/页码清理 16 处。A1-27 不变，只改后处理阶段的题目片段扩框。</div>
</section>

<section class="case">
  <div class="title">结果分析</div>
  <div class="sub">
  <b>① 总体：</b>合计通过 {A['ok']}/{A['rq']}（{A['ok']/A['rq']*100:.2f}%），A1-25 rev2 为 {ok25}/{A['rq']}（{ok25/A['rq']*100:.2f}%）。A1-27 规则 strict0 通过 {A['rule']}/{A['rq']}、flag {A['flag']}（judge v2：{A['jp']} pass / {A['jf']} fail / {A['jn']} 非法 → 业务合计 {A['rule']+A['jp']}/{A['rq']}，{sum(1 for r in rows_t if r['ok']==r['rq'])}/5 Task 全通过）。<br>
  <b>② 为什么规则分从 {rule25}/98 掉到 {A['rule']}/98：</b>strict0 的 ink 指标是在<b>原页墨迹图上按 bbox 矩形区域</b>比对（ref 矩形 vs pred 矩形），不是比对交付裁图内容；扩框把 bbox 向外扩 EX/EY 后，矩形框进了上下邻题、大题标题、装订线等墨迹，extra_px 普遍变成几千 px（中位 {extra_med}，最大 {extra_max}），所以 {A['flag']} 题全部进 flag。这是“允许少量冗余”的必然代价，不代表交付裁图混入了大量文字——涂白流程仍会把非本题文字块墨迹涂白，裁图只多出空白边/极淡抗锯齿残影。<br>
  <b>③ 扩框效果（关键）：</b>flag 题中 <b>miss=0 的有 {miss0}/{len(flags)} 题</b>，扩框前 A1-25 rev2 的 2 个 fail 已消除：T8-Q5（y² 指数上沿 3×6/3×9px 小墨点不在 OCR 行框内，扩框后 y0 1451→1393 纳入该墨迹，miss 0，judge pass）与 T17-Q14（多行不等式花括号残墨 B78/B85 被 VLM 判 ignored，扩框后 bbox y0 970→934、两图块连通域完全落在扩框内被保留，公式完整，miss 0，judge pass）。<br>
  <b>④ 仍有非零 miss 的题：</b>{esc('；'.join(f'{c} miss={m} extra={e}' for c, m, e in miss_pos) or '无')}。judge v2 均判 pass（逐案看图：T8-Q16 是跨栏两片段配对按片序号比导致的参考矩形错位；T17-Q2/Q3/Q4/Q9 的 miss 58~60px 在参考框右缘空白/装订线处，裁图内容完整）。<br>
  <b>⑤ judge v2 业务结论分布：</b>{esc('，'.join(f'{k[0]}/{k[1]}：{v}' for k, v in cat27.most_common()))}。<br>
  <b>⑥ 结论与注意：</b>扩框 + 允许少量冗余把业务口径从 {ok25}/98 提到 {A['ok']}/98，且未重跑 OCR/分组；但 strict0 规则分大幅下降是 bbox 矩形口径造成的，报告同时保留两套口径。后续若做全量回归，建议把 strict0 规则口径改为“对交付裁图渲染结果做墨迹比对”（或先用扩框前 bbox 算 strict0），避免扩框把所有题都打成 flag、judge 成本从 {jp25+jf25} 次涨到 {len(flags)} 次。
  </div>
</section>

<section class="case" id="flagtable">
  <div class="title">A1-27 规则 flag → judge(v2) 明细（{A['flag']} 项：{A['jp']} pass / {A['jf']} fail / {A['jn']} 非法）</div>
  <table><thead><tr><th>Case</th><th>规则 flag</th><th>miss / extra</th><th>judge v2</th><th>category</th><th>conf</th><th>reason</th><th>证据</th></tr></thead>
  <tbody>{''.join(frows)}</tbody></table>
</section>

<section class="case">
  <div class="title">逐案证据卡（{len(cards)} 个 flag：标准标注结果 ｜ 规则结果 ｜ VLM 结果 ｜ 分析结果）</div>
  <div class="sub">2×2 网格依次为：左上 标准标注结果（参考裁图+绿框）｜右上 规则结果（参考/预测框 + 漏墨/多墨像素）｜左下 VLM 结果（预测交付裁图+红框）｜右下 分析结果（上：分块视图① 原始 OCR 行；下：分块视图② 后处理候选块 + VLM 归属；均只画自身框，不叠加参考/预测框）。judge 的 verdict/category/confidence/reason 原样保留在卡片标题下。</div>
</section>
{''.join(cards)}

<section class="case">
  <div class="title">运行记录</div>
  <table><thead><tr><th>阶段</th><th>配置</th><th>耗时 / 调用</th><th>结果</th></tr></thead><tbody>
  <tr><td>候选块 / VLM 分组</td><td>复用 A1-25 rev2（qwen3.5-ocr 行块、无 line_merge、无残余吸附；deepseek-flash prompt_v3）</td><td>未重跑（0 次调用）</td><td>{sum(o['blocks'] for o in cand_ov)} 块（文字 {sum(o['text'] for o in cand_ov)}，图示/残墨 {sum(o['figure'] for o in cand_ov)}）；{gpnt['total']['predicted_questions']} 题 / {gpnt['total']['predicted_fragments']} 片</td></tr>
  <tr><td>后处理（扩框）</td><td>A1-27/postprocess_expand.py：EX=max(10,0.45f)、EY=max(14,1.5f)；完全落扩框内的残余 figure 连通域不涂白；紧贴拼接</td><td>{post_sec:.1f}s</td><td>交付 {A['pq']} 题 / {pred_doc['total']['predicted_fragments']} 片</td></tr>
  <tr><td>规则评测</td><td>A1-27/build_flags_evidence.py（A1-24 v2 包装）+ A1-23/evaluate.py（strict0，INK_PX_TOL=30）</td><td>—</td><td>evaluate ok {comp['total']['ok_questions']}/98；strict0 flag {A['flag']}，规则通过 {A['rule']}/98</td></tr>
  <tr><td>VLM judge</td><td>deepseek-flash，A1-27/prompt_judge_v2.txt（业务口径 v2）；A1-27/run_judge_v2.py + 2 条解析失败重试</td><td>{judge_doc['total']['calls']} 次调用，{judge_doc['total']['seconds']:.1f}s；tokens {judge_doc['total']['usage'].get('total_tokens',0):,}</td><td>{judge_doc['total']['pass_']} pass / {judge_doc['total']['fail_']} fail / parse_errors {judge_doc['total']['parse_errors']}</td></tr>
  <tr><td>冻结</td><td>scripts/A1-27/frozen/ + data/A1-27/freeze.json</td><td>{len(freeze.get('files', {}))} 个文件 sha256</td><td>{esc(freeze.get('created_at'))}</td></tr>
  </tbody></table>
</section>
"""
    css = """*{box-sizing:border-box} body{margin:0;background:#f3f5f8;color:#1c2430;font-family:"Segoe UI","Microsoft YaHei",system-ui,sans-serif}
.wrap{max-width:1280px;margin:0 auto;padding:28px 20px 60px} h1{font-size:22px;margin:0 0 6px} .top{color:#5a6678;font-size:14px;line-height:1.7;margin-bottom:16px}
.case{background:#fff;border:1px solid #dfe4ec;border-radius:14px;padding:16px 18px 18px;margin:16px 0 22px;box-shadow:0 1px 3px rgba(20,30,50,.06)}
.title{font-size:18px;font-weight:700} .sub{font-size:13.5px;color:#4a5668;margin-top:5px;line-height:1.65}
.meta2{font-size:12px;color:#5a6678}
.stats{display:flex;flex-wrap:wrap;gap:10px;margin:12px 0}
.stat{background:#fff;border:1px solid #dfe4ec;border-radius:10px;padding:8px 14px;font-size:12.5px;color:#5a6678} .stat b{display:block;font-size:17px;color:#1c2430}
table{width:100%;border-collapse:collapse;margin-top:10px;font-size:12.5px} th,td{border:1px solid #e2e7ee;padding:6px 8px;text-align:left;vertical-align:top} th{background:#f3f6fb;color:#33415c;font-weight:600}
tr.hl td{background:#fff1f1;color:#a01d1d;font-weight:700}
tr.own td{background:#eef8f1} tr.ign td{background:#f2f4f7;color:#5a6678}
.tag{display:inline-block;font-size:11px;padding:0 5px;border-radius:4px;background:#dbe7f7;color:#1f4e9c;font-weight:600}
.tag.new{background:#fde8cf;color:#8a4b00}
.plabel{font-size:12px;font-weight:600;margin-bottom:6px;color:#33415c} .plabel.ocr{color:#1f4e9c}
.cmp,.ocrrow{margin-top:12px}
.grid4{display:grid;grid-template-columns:1fr 1fr;gap:10px;margin-top:10px} .cell img{display:block;width:100%;height:auto;border:1px solid #eef1f5;border-radius:6px} .titlebadge{font-size:13px;font-weight:600;margin-left:8px}
.cmp img,.ocrrow img{display:block;width:100%;height:auto;border:1px solid #eef1f5;border-radius:6px}
.ok{color:#0b6b3a;font-weight:700} .bad{color:#a01d1d;font-weight:700} a{color:#1f4e9c}
code{background:#f1f4f8;padding:0 3px;border-radius:3px}"""
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(f'<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">\n<title>A1-26 CC+规则+VLM 试验报告</title>\n<style>\n{css}\n</style></head><body><div class="wrap">\n{body}</div></body></html>', encoding="utf8")
    print("wrote", OUT, round(OUT.stat().st_size / 1024, 1), "KB")
    print("agg", A, "ok25", ok25)


if __name__ == "__main__":
    main()