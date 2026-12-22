"""A1-28 full 39-Task report (OCR + VLM + expand + business judge v2), following AGENTS.md §6.

Reads only existing artifacts in data/A1-28 (no re-prediction).
Each flag card = 2x2 grid: 标准标注结果 | 规则结果 | VLM 结果 | 分析结果(原始OCR行 + 后处理候选块),
ref|pred compare image, no overview/zoom, base64 embedded.
"""
import base64
import html
import importlib.util
import io
import json
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
PROJ = HERE.parents[1]
W = PROJ / "data/A1-28"
TAG = "group_prompt_v3_post_multi_expand"
INPUT = W / "input"
OUT = PROJ / "results/A1-28/full39_report.html"
TASK_IDS = list(range(1, 40))


def load_mod(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


br = load_mod("br25a28", PROJ / "scripts/A1-25/build_report.py")
cc = load_mod("cc28a28", HERE / "crop_compose.py")
COL_REF, COL_PRED = br.COL_REF, br.COL_PRED


def load(p):
    return json.loads(Path(p).read_text(encoding="utf8"))


def esc(s):
    return html.escape(str(s), quote=True)


def b64(im, q=58, max_w=760):
    if im.width > max_w:
        im = im.resize((max_w, max(1, int(round(im.height * max_w / im.width)))), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=q, optimize=True)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def occ_qs(qs):
    out, cnt = {}, {}
    for q in qs:
        n = str(q["number"])
        c = cnt.get(n, 0)
        cnt[n] = c + 1
        out[(n, c)] = q
    return out


DS_LABEL = {"val_v1": "验证集 electronic_v1 (val_v1)", "val_v2": "验证集 electronic_v2 (val_v2)",
            "test_v3": "测试集 electronic_v3 (test_v3)"}


def main():
    comp = load(W / TAG / "comparison.json")
    flags_raw = load(W / "flags.json")["flags"]
    judge_doc = load(W / "judge/predictions.json")
    judge = {r["case_id"]: r for r in judge_doc["rows"]}
    pred_doc = load(W / TAG / "predictions.json")
    ref_doc = load(W / "reference_source.json")
    grp_doc = load(W / "group_prompt_v3/predictions.json")
    gpnt = load(W / "group_prompt_v3/timing.json")
    tasks_map = load(W / "tasks.json")
    tmap = {t["task"]: t for t in load(W / "task_map.json")}
    cand_ov = load(W / "candidates/overview.json")
    freeze = load(W / "freeze.json")

    pred_t = {t["task"]: t for t in pred_doc["tasks"]}
    ref_t = {t["task"]: t for t in ref_doc["tasks"]}
    grp_t = {t["task"]: t for t in grp_doc["tasks"]}
    comp_t = {t["task"]: t for t in comp["tasks"]}

    ref_q = {ti: occ_qs(ref_t[ti]["questions"]) for ti in TASK_IDS}
    pred_q = {ti: occ_qs(pred_t[ti]["questions"]) for ti in TASK_IDS}

    # T3 alias: ref 加试k(occ0) <-> pred number k occurrence 1
    T3_ALIAS = {f"加试{k}": (str(k), 1) for k in range(1, 5)}

    def get_pred(ti, key):
        p = pred_q[ti].get(key)
        if p is None and ti == 3 and key[1] == 0 and key[0] in T3_ALIAS:
            p = pred_q[3].get(T3_ALIAS[key[0]])
        return p

    def q_frags(q):
        if not q:
            return []
        return q.get("fragments") or []

    # flags normalised to reference-question keys (drop T3 extra alias rows Q1-1..Q4-1)
    fl_by_id = {}
    for f in flags_raw:
        ti = f["task"]
        key = (str(f["key"][0]), f["key"][1])
        if key not in ref_q[ti]:
            continue  # T3 4 extra alias rows (same delivered crops as 加试1-4)
        fl_by_id[f"T{ti}-Q{key[0]}-{key[1]}"] = f

    ref_cids = []
    for ti in TASK_IDS:
        for key in ref_q[ti]:
            ref_cids.append(f"T{ti}-Q{key[0]}-{key[1]}")

    # ---- aggregates
    rows_t = []
    agg = dict(rq=0, flags=0, rule=0, jp=0, jf=0, jn=0, ok=0, allpass=0)
    ds_agg = {d: dict(tasks=0, rq=0, flags=0, rule=0, jp=0, jf=0, ok=0, allpass=0)
              for d in ("val_v1", "val_v2", "test_v3")}
    for ti in TASK_IDS:
        ct = comp_t[ti]
        rq = len(ref_q[ti])
        cflags = [c for c in ref_cids if c.startswith(f"T{ti}-Q") and c in fl_by_id]
        jp = sum(1 for c in cflags if judge.get(c, {}).get("verdict") == "pass")
        jf = sum(1 for c in cflags if judge.get(c, {}).get("verdict") == "fail")
        jn = len(cflags) - jp - jf
        rule = rq - len(cflags)
        ok = rule + jp
        r = dict(task=ti, name=tmap[ti]["name"], ds=tmap[ti]["dataset"], rq=rq,
                 pq=ct["predicted_questions"], rf=ct["reference_fragments"], pf=ct["predicted_fragments"],
                 missing=ct["missing"], extra=ct["extra"], flag=len(cflags), rule=rule,
                 jp=jp, jf=jf, jn=jn, ok=ok, allpass=(ok == rq))
        rows_t.append(r)
        for k in ("rq", "flags", "rule", "jp", "jf", "jn", "ok"):
            agg[k] += r["flag"] if k == "flags" else r[k]
        agg["allpass"] += int(r["allpass"])
        da = ds_agg[r["ds"]]
        da["tasks"] += 1; da["rq"] += rq; da["flags"] += r["flag"]; da["rule"] += rule
        da["jp"] += jp; da["jf"] += jf; da["ok"] += ok; da["allpass"] += int(r["allpass"])

    trows = []
    for r in rows_t:
        cls = "" if r["allpass"] else "hl"
        trows.append(
            f'<tr class="{cls}"><td>T{r["task"]:02d} <span class="meta2">{esc(r["name"])}</span></td>'
            f'<td>{esc(r["ds"])}</td><td>{r["rq"]}</td><td>{r["pq"]}</td><td>{r["rf"]}</td><td>{r["pf"]}</td>'
            f'<td>{r["rule"]}</td><td>{r["flag"]}</td><td>{r["jp"]} / {r["jf"]} / {r["jn"]}</td>'
            f'<td><span class="{"ok" if r["allpass"] else "bad"}">{"通过" if r["allpass"] else "未通过"} {r["ok"]}/{r["rq"]}</span></td></tr>')

    dsrows = []
    for ds in ("val_v1", "val_v2", "test_v3"):
        da = ds_agg[ds]
        dsrows.append(
            f'<tr><td>{esc(DS_LABEL[ds])}</td><td>{da["tasks"]}</td><td>{da["rq"]}</td><td>{da["rule"]}</td>'
            f'<td>{da["flags"]}</td><td>{da["jp"]} / {da["jf"]}</td><td>{da["ok"]}/{da["rq"]}（{da["ok"]/max(1,da["rq"])*100:.2f}%）</td>'
            f'<td>{da["allpass"]}/{da["tasks"]}</td></tr>')
    dsrows.append(
        f'<tr class="hl"><td>合计（39 Task / 794 题）</td><td>{agg["allpass"] if False else 39}</td><td>{agg["rq"]}</td><td>{agg["rule"]}</td>'
        f'<td>{agg["flags"]}</td><td>{agg["jp"]} / {agg["jf"]}</td><td>{agg["ok"]}/{agg["rq"]}（{agg["ok"]/agg["rq"]*100:.2f}%）</td>'
        f'<td>{agg["allpass"]}/39</td></tr>')

    # flag stats
    def _fr(f):
        frs = f.get("fragments") or [{}]
        return max(frs, key=lambda x: (x.get("miss_px") or 0) + (x.get("extra_px") or 0))

    fl_ref = list(fl_by_id.values())
    miss0 = sum(1 for f in fl_ref if (_fr(f).get("miss_px") or 0) == 0)
    miss_pos = [(cid, _fr(f).get("miss_px"), _fr(f).get("extra_px")) for cid, f in fl_by_id.items()
                if (_fr(f).get("miss_px") or 0) > 0]
    extra_vals = sorted([(_fr(f).get("extra_px") or 0) for f in fl_ref])
    extra_med = extra_vals[len(extra_vals) // 2] if extra_vals else 0
    extra_max = extra_vals[-1] if extra_vals else 0

    cat_all = Counter((r.get("verdict"), r.get("category")) for r in judge_doc["rows"])
    fails = [r for r in judge_doc["rows"] if r.get("verdict") != "pass"]

    def is_bad(cid):
        return judge.get(cid, {}).get("verdict") == "fail"

    ordered_cids = sorted(ref_cids, key=lambda c: (0 if is_bad(c) else 1, ref_cids.index(c)))

    # flag detail table (bad cases first)
    frows = []
    for cid in ordered_cids:
        f = fl_by_id.get(cid)
        if not f:
            continue
        ti = int(cid.split("-")[0][1:])
        r = judge.get(cid, {})
        fr = _fr(f)
        if ti == 3 and "加试" in cid:
            rr = r.get("rule") or {}
            mi, ex = rr.get("miss_px"), rr.get("extra_px")
            reasons = "missing_or_extra_question(加试编号别名对齐)"
        else:
            mi, ex = fr.get("miss_px"), fr.get("extra_px")
            reasons = ", ".join(f.get("reasons", []))
        vcls = "ok" if r.get("verdict") == "pass" else "bad"
        note = ' <span class="tag new">confidence缺失</span>' if r.get("parse_note") else ""
        frows.append(
            f"<tr><td>{cid}</td><td>T{ti:02d} {esc(tmap[ti]['name'])}</td><td>{esc(reasons)}</td><td>{mi} / {ex}</td>"
            f"<td><span class='{vcls}'>{esc(r.get('verdict'))}</span>{note}</td>"
            f"<td>{esc(r.get('category'))}</td><td>{esc(r.get('confidence') or '—')}</td><td>{esc(r.get('reason'))}</td>"
            f"<td>{'<span class=bad>bad</span> ' if is_bad(cid) else ''}<a href='#{cid}'>证据 ↓</a></td></tr>")

    # ---- evidence rendering
    page_cache = {}
    blocks_cache = {}
    ocr_cache = {}

    def page_img(ti, pno):
        k = (ti, pno)
        if k not in page_cache:
            page_cache[k] = Image.open(INPUT / tasks_map[str(ti)][pno - 1]).convert("RGB")
        return page_cache[k]

    def make_ref_crop(ti, rf):
        if not rf:
            im = Image.new("RGB", (460, 160), (255, 255, 255))
            dr = ImageDraw.Draw(im)
            dr.text((20, 66), "参考中无该题号", font=br.load_font(18), fill=(160, 30, 30))
            return im
        pages = [page_img(ti, p) for p in range(1, len(tasks_map[str(ti)]) + 1)]
        return cc.compose_fragments(pages, [dict(page=f["page"], bbox=[int(round(v)) for v in f["bbox"]]) for f in rf])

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

    def ink_pairstats(ti, rf, pf):
        ps_list = []
        n = min(len(rf), len(pf))
        for i in range(n):
            a, b = rf[i], pf[i]
            if a.get("page") != b.get("page"):
                continue
            pg = a["page"]
            rgb = page_img(ti, pg)
            m = np.array(rgb.convert("L")) < 170
            H, Wp = m.shape
            rb = [int(round(v)) for v in a["bbox"]]
            pb = [int(round(v)) for v in b["bbox"]]
            R = np.zeros_like(m); P = np.zeros_like(m)
            R[max(0, rb[1]):min(H, rb[3]), max(0, rb[0]):min(Wp, rb[2])] = m[max(0, rb[1]):min(H, rb[3]), max(0, rb[0]):min(Wp, rb[2])]
            P[max(0, pb[1]):min(H, pb[3]), max(0, pb[0]):min(Wp, pb[2])] = m[max(0, pb[1]):min(H, pb[3]), max(0, pb[0]):min(Wp, pb[2])]
            ps_list.append(dict(page=pg, ref_bbox=rb, pred_bbox=pb,
                                miss_px=int((R & ~P).sum()), extra_px=int((P & ~R).sum())))
        return ps_list

    def rule_panel(ti, rf, pf, fl, alias_rule=None):
        if alias_rule and alias_rule.get("ref_bbox") and alias_rule.get("pred_bbox"):
            pairstats = [dict(page=3, ref_bbox=alias_rule["ref_bbox"], pred_bbox=alias_rule["pred_bbox"],
                              miss_px=alias_rule.get("miss_px") or 0, extra_px=alias_rule.get("extra_px") or 0)]
        elif fl and fl.get("fragments"):
            pairstats = [dict(page=fr.get("page"), ref_bbox=fr.get("ref_bbox"), pred_bbox=fr.get("pred_bbox"),
                              miss_px=fr.get("miss_px", 0), extra_px=fr.get("extra_px", 0)) for fr in fl["fragments"]]
        else:
            pairstats = ink_pairstats(ti, rf, pf or [])
        pages = sorted({f["page"] for f in rf} | ({f["page"] for f in pf} if pf else set())) or [1]
        panels = []
        for pno in pages:
            box = page_img(ti, pno)
            Wp, Hp = box.size
            m = np.array(box.convert("L")) < 170
            rbs = [f["bbox"] for f in rf if f["page"] == pno]
            pbs = [f["bbox"] for f in (pf or []) if f["page"] == pno]
            allb = rbs + pbs
            if not allb:
                continue
            mx = 45
            x0 = max(0, int(min(b[0] for b in allb) - mx)); y0 = max(0, int(min(b[1] for b in allb) - mx))
            x1 = min(Wp, int(max(b[2] for b in allb) + mx)); y1 = min(Hp, int(max(b[3] for b in allb) + mx))
            roi = box.crop((x0, y0, x1, y1)).convert("RGB")
            ra = np.array(roi); Rw, Rh = x1 - x0, y1 - y0
            miss_m = np.zeros((Rh, Rw), bool); extra_m = np.zeros((Rh, Rw), bool)
            for ps in pairstats:
                if ps.get("page") != pno or not ps.get("ref_bbox") or not ps.get("pred_bbox"):
                    continue
                rb = [int(round(v)) for v in ps["ref_bbox"]]; pb = [int(round(v)) for v in ps["pred_bbox"]]
                rx0, ry0, rx1, ry1 = max(0, rb[0]), max(0, rb[1]), min(Wp, rb[2]), min(Hp, rb[3])
                px0, py0, px1, py1 = max(0, pb[0]), max(0, pb[1]), min(Wp, pb[2]), min(Hp, pb[3])
                if rx1 <= rx0 or ry1 <= ry0 or px1 <= px0 or py1 <= py0:
                    continue
                oy, ox = min(ry0, py0), min(rx0, px0)
                Hc, Wc = max(ry1, py1) - oy, max(rx1, px1) - ox
                R = np.zeros((Hc, Wc), bool); P = np.zeros_like(R)
                R[ry0 - oy:ry1 - oy, rx0 - ox:rx1 - ox] = m[ry0:ry1, rx0:rx1]
                P[py0 - oy:py1 - oy, px0 - ox:px1 - ox] = m[py0:py1, px0:px1]
                miss = R & ~P; extra = P & ~R

                def paste_mask(dst, src):
                    sy0, sx0 = oy - y0, ox - x0
                    ty0, tx0 = max(0, sy0), max(0, sx0)
                    ty1 = min(Rh, sy0 + Hc); tx1 = min(Rw, sx0 + Wc)
                    if ty1 > ty0 and tx1 > tx0:
                        dst[ty0:ty1, tx0:tx1] |= src[ty0 - sy0:ty1 - sy0, tx0 - sx0:tx1 - sx0]
                paste_mask(miss_m, miss); paste_mask(extra_m, extra)

            def dil(a):
                out = a.copy()
                out[1:, :] |= a[:-1, :]; out[:-1, :] |= a[1:, :]
                out[:, 1:] |= a[:, :-1]; out[:, :-1] |= a[:, 1:]
                out[1:, 1:] |= a[:-1, :-1]; out[:-1, :-1] |= a[1:, 1:]
                out[1:, :-1] |= a[:-1, 1:]; out[:-1, 1:] |= a[1:, :-1]
                return out
            miss_m = dil(miss_m); extra_m = dil(extra_m)
            ra2 = (ra.astype(np.float32) * 0.45 + 255 * 0.55).astype(np.uint8)
            ra2[miss_m] = (30, 80, 255)
            ra2[extra_m] = (255, 140, 0)
            crop = Image.fromarray(ra2)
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

    def analysis_panel(ti, rf, pf, grp, num, occ):
        pages = sorted({x["page"] for x in rf} | ({x["page"] for x in pf} if pf else set())) or [1]
        raw_panels, blk_panels = [], []
        owner = {}
        gq_blocks = []
        for q in grp["questions"]:
            qn = str(q["number"])
            if qn == str(num):
                gq_blocks.extend(q["block_ids"])
            for bid in q["block_ids"]:
                base = "Q" + qn
                owner[bid] = base if owner.get(bid) is None else owner[bid]
        for bid in (grp.get("ignored_blocks") or []):
            owner.setdefault(bid, "IGN")
        if ti not in blocks_cache:
            blocks_cache[ti] = load(W / f"candidates/t{ti}/blocks.json")
        bdoc = blocks_cache[ti]
        for pno in pages:
            key = (ti, pno)
            if key not in ocr_cache:
                ocr_cache[key] = load(W / f"ocr_qwen35/t{ti}_p{pno}_loc.json")["lines"]
            raw_ov, _ = br.raw_ocr_overlay(page_img(ti, pno), ocr_cache[key], rf, pf or [], pno, margin=60, max_w=1050)
            ov, _ = br.block_overlay(page_img(ti, pno), bdoc, owner, rf, pf or [], pno, margin=60, max_w=1050)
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
        blk_strip = add_header(stack(blk_panels),
                               f"分块视图② 后处理候选块 + VLM 归属（归属本题 {len(gq_blocks)} 块）",
                               "只画候选块自身框：蓝=文字块 紫=图示/残墨块 灰=IGN；标签 Bxx→Qn/IGN；不叠加参考/预测框", (40, 110, 100))
        return raw_strip, blk_strip

    def build_card(cid):
        ti = int(cid.split("-")[0][1:]); num = cid.split("-")[1][1:]; occ = int(cid.split("-")[2])
        rq = ref_q[ti].get((num, occ))
        pq = get_pred(ti, (num, occ))
        rf = q_frags(rq); pf = q_frags(pq) if pq else None
        fl = fl_by_id.get(cid)
        jr = judge.get(cid, {})
        ref_im = make_ref_crop(ti, rf)
        pred_im = Image.open(W / TAG / pq["full_image"]).convert("RGB") if pq else None
        grp = grp_t[ti]["grouping"]
        alias_rule = jr.get("rule") if (ti == 3 and "加试" in cid) else None
        raw_strip, blk_strip = analysis_panel(ti, rf, pf, grp, num, occ)
        panels = [std_panel(ref_im), rule_panel(ti, rf, pf, fl, alias_rule), pred_panel(pred_im), raw_strip, blk_strip]
        uris = [b64(x) for x in panels]
        v = jr.get("verdict")
        vcls = "ok" if v == "pass" else "bad"
        badge = (f'<span class="bad">规则 flag</span> ｜ judge(v2) <span class="{vcls}">{esc(v)}</span> · '
                 f'{esc(jr.get("category"))} · {esc(jr.get("confidence") or "—")}')
        if jr.get("parse_note"):
            badge += ' <span class="tag new">模型漏返回 confidence，按原文采纳</span>'
        jline = f'<div class="meta2" style="margin-top:3px">judge(v2) reason：{esc(jr.get("reason"))}</div>'
        return (f'<section class="case" id="{cid}"><div class="title">{cid} <span class="meta2">{esc(tmap[ti]["name"])}</span> '
                f'<span class="titlebadge">{badge}</span></div>{jline}'
                f'<div class="grid4">'
                f'<div class="cell"><img src="{uris[0]}"></div>'
                f'<div class="cell"><img src="{uris[1]}"></div>'
                f'<div class="cell"><img src="{uris[2]}"></div>'
                f'<div class="cell"><img src="{uris[3]}"><img src="{uris[4]}" style="margin-top:8px"></div>'
                f'</div></section>')

    cards = [build_card(cid) for cid in ordered_cids if cid in fl_by_id]

    # failure attribution text
    fail_rows = []
    for r in fails:
        cid = r["case_id"]; ti = r["task"]
        fail_rows.append(
            f'<tr class="hl"><td><a href="#{cid}">{cid}</a></td><td>T{ti:02d} {esc(tmap[ti]["name"])}</td>'
            f'<td>{esc(r.get("category"))}</td><td>{esc(r.get("confidence"))}</td><td>{esc(r.get("reason"))}</td></tr>')

    # block stats summary
    n_blocks = sum(o["blocks"] for o in cand_ov)
    n_text = sum(o["text"] for o in cand_ov)
    n_fig = sum(o["figure"] for o in cand_ov)
    n_pages = sum(o["pages"] for o in cand_ov)
    post_sec = pred_doc["total"]["seconds"]
    jtotal = judge_doc["total"]
    gtot = gpnt["total"]

    title = "A1-28 · 全 39 Task 回归报告（OCR + VLM 主线 + 扩框策略 + 业务 judge v2）"
    links = (f'<a href="../../data/A1-28/group_prompt_v3_post_multi_expand/predictions.json">predictions.json</a> · '
             f'<a href="../../data/A1-28/group_prompt_v3_post_multi_expand/comparison.json">comparison.json</a> · '
             f'<a href="../../data/A1-28/flags.json">flags.json</a> · '
             f'<a href="../../data/A1-28/judge/predictions.json">judge/predictions.json</a> · '
             f'<a href="../../data/A1-28/reference_source.json">reference_source.json</a> · '
             f'<a href="../../data/A1-28/task_map.json">task_map.json</a> · '
             f'<a href="../../data/A1-28_log_group.txt">group log</a> · '
             f'<a href="../../data/A1-28_log_eval.txt">eval log</a> · '
             f'<a href="../../data/A1-28_log_judge.txt">judge log</a>')

    body = f"""<h1>{title}</h1>
<div class="top">方案：回归 A1-25 rev2 的 <b>OCR + VLM 主线</b>（qwen3.5-ocr 每行独立成文字块、无 <code>line_merge</code>、残余墨迹独立成 figure 小块交 VLM 归属、无规则吸附、多片段紧贴纵向拼接）→ <b>扩框策略</b>（<code>scripts/A1-28/postprocess_expand.py</code>：每片段 bbox 由 VLM 归属块并集 + PAD=(4,3,5,4) 后，按页中位文字行高外扩 EX=max(10, round(0.45*font))、EY=max(14, round(1.5*font))；涂白非法墨迹时，残余 figure 块墨迹连通域<b>完全落在扩框 bbox 内</b>则保留，邻题文字块仍涂白）→ <b>judge 业务口径 v2</b>（<code>prompt_judge_v2.txt</code>：允许少量多余内容/噪点，不影响做题即 pass；截断、缺必要内容、大量多余或直接多出整图/整题才 fail）。<br>
数据：全 39 Task（验证集 val_v1 9 + val_v2 10，测试集 test_v3 20）= 794 题 / 115 页；本报告读取 <code>data/A1-28</code> 现有产物（<b>未重新预测</b>）。任务映射见 task_map.json。<br>
资源：{links}<br>
汇报格式按 <b>AGENTS.md §6</b>：每个 flag 案例 2×2 网格四图——标准标注结果（参考裁图+绿框）｜规则结果（原页 ROI：绿框=参考、红框=预测、蓝=漏墨像素、橙=多墨像素，标 miss/extra px）｜VLM 结果（预测交付裁图+红框）｜分析结果（分块视图①原始 OCR 行 + 分块视图②后处理候选块与 VLM 归属，均只画自身框、不叠加参考/预测框）；无 overview/zoom；图片 base64 内嵌。</div>
<div class="stats">
  <div class="stat"><b>{agg['ok']} / {agg['rq']}（{agg['ok']/agg['rq']*100:.2f}%）</b>合计通过（规则 {agg['rule']} + judge(v2) pass {agg['jp']}）</div>
  <div class="stat"><b>{agg['allpass']} / 39</b>Task 全题通过（未通过：T12 / T16）</div>
  <div class="stat"><b>{agg['rule']} / {agg['rq']}</b>strict0 规则通过 ｜ flag {agg['flags']}（扩框使 bbox 矩形覆盖邻行墨迹，strict0 偏高）</div>
  <div class="stat"><b>{agg['jp']} pass / {agg['jf']} fail / {agg['jn']} 非法</b>judge（业务口径 v2；最终 625 条参考题 flag 行）</div>
  <div class="stat"><b>predictions {agg['rq']} / {agg['rq']}</b>题号匹配（T3 加试1-4 与 VLM 重复编号 1-4 按坐标/顺序别名对齐后；原始 key 口径 missing 4 / extra 4）</div>
  <div class="stat"><b>miss=0 的 flag：{miss0} / {agg['flags']}</b>（扩框后仅 {len(miss_pos)} 题仍有非零 miss；extra 中位 {extra_med}、最大 {extra_max} px）</div>
</div>

<section class="case">
  <div class="title">跨批次合计</div>
  <table><thead><tr><th>数据集</th><th>Task</th><th>参考题</th><th>规则通过</th><th>flag</th><th>judge pass / fail</th><th>合计（规则+judge v2）</th><th>Task 全通过</th></tr></thead>
  <tbody>{''.join(dsrows)}</tbody></table>
  <div class="sub">合计口径：规则 strict0 自动通过 + judge v2 pass；judge fail 才计未通过。T3 4 道加试（参考 加试1-4，VLM 输出重复编号 1-4）已按页 3 坐标/顺序别名对齐并补跑 judge（4/4 pass），原始 4 条 extra 行 T3-Q1-1..Q4-1 不再重复计数。</div>
</section>

<section class="case">
  <div class="title">逐 Task 结果（39 Task）</div>
  <table><thead><tr><th>Task</th><th>数据集</th><th>参考题</th><th>VLM 预测题</th><th>参考片</th><th>预测片</th><th>规则通过</th><th>flag</th><th>judge pass/fail/非法</th><th>合计（规则+judge v2）</th></tr></thead>
  <tbody>{''.join(trows)}</tbody></table>
  <div class="sub">口径：规则 strict0（原图墨迹，miss&gt;0 或 extra&gt;0 或片数/页序/题号不一致即 flag；T3 题号别名对齐后按参考题统计）→ judge v2 业务口径（允许少量多余/噪点不影响做题即 pass；截断/缺必要内容/大量多余/多出整图整题 fail）。合计 = 规则通过 + judge pass。</div>
</section>

<section class="case">
  <div class="title">未通过项归因（judge v2 fail：{len(fails)} 题）</div>
  <table><thead><tr><th>Case</th><th>Task</th><th>category</th><th>conf</th><th>judge reason</th></tr></thead><tbody>{''.join(fail_rows)}</tbody></table>
  <div class="sub">
  <b>① T12-Q8-0（val_v2-T03）· 扩框保留规则误保留邻题残墨 figure 分量</b>：交付裁图顶部多出上一题（Q7）公式“2|AB||CD|”整行（judge 判 foreign_content）。代码证据：Q8 交付片段扩框后 bbox=<code>[191,641,1372,841]</code>（原 VLM 归属块 B68–B72 仅覆盖 y698–783）；该公式墨迹是残余 figure 块 <b>B63</b>（bbox [386,221,894,678]）的连通域（组件 bbox x≈554–723, y≈644–678），完全落在扩框后的 bbox 内。后处理 <code>postprocess_expand.py</code> 中 <code>KEEP_FIGURE_IN_EXPANDED</code> 分支对“owner 为非本题 figure 且组件 bbox 完全在扩框内”的连通域执行 <code>bad_ids.discard(cid)</code> 不涂白，于是邻题 Q7 的公式残墨被保留下来。属于<b>扩框保留策略副作用</b>（并非 OCR 行框错误或规则吸附）。<br>
  <b>② T16-Q4-0（val_v2-T07）· VLM 分组把 Q5 的不等式组残墨 figure 块 B7 归给 Q4</b>：交付裁图下方多出“x+y−2≥0,”（judge 判 foreign_content）。代码证据：<code>group_prompt_v3/predictions.json</code> 中 task16 Q4 的 block_ids 为 <code>['B6','B7']</code>；<code>candidates/t16/blocks.json</code> 里 B7 是 figure 小块 bbox=<code>[307,496,446,529]</code>，内容实际是下一题（Q5）不等式组第一行公式（OCR 原始行 B8 只覆盖 Q5 题干行 [106,532,778,559]，未框住该公式行）。因为 B7 被 VLM 归为本题 kept 块，后处理不会涂白它；不是扩框保留、也不是规则吸附造成。属于<b>VLM 归属错误 + OCR 公式行缺失</b>。<br>
  <b>③ judge 处理说明</b>：首轮 629 条 flag 中 615 pass / 10 fail / 12 parse_errors；其中 8 条为 T3 加试题号别名问题（4 条 extra 去重 + 4 条 加试1-4 别名补跑 judge 全 pass），4 条 keys_mismatch 经同 prompt 重试 2 条通过、剩余 2 条（T11-Q13-0、T21-Q2-0）返回答复为合法 JSON 但缺 confidence 字段，已按原文 verdict/category/reason 采纳（confidence 标“—”）。最终 625 条参考题 flag：<b>623 pass / 2 fail / 0 非法</b>。<br>
  <b>④ judge v2 业务结论分布</b>：{esc('，'.join(f'{k[0]}/{k[1]}：{v}' for k, v in cat_all.most_common()))}。<br>
  <b>⑤ 待人工终裁（0 容差口径可疑但 judge v2 pass）</b>：judge v2 pass 中绝大部分为 extra_margin_or_noise（621）与 antialias（1）/other（1）；strict0 flag {agg['flags']} 中 miss=0 有 {miss0} 题；若需 0 容差严格复核可看逐案证据卡的规则结果面板（蓝/橙像素与 miss/extra 数值）。
  </div>
</section>

<section class="case">
  <div class="title">候选块统计（复用 A1-25 rev2：OCR 行块 + 残余墨迹 figure 块，均无规则归属）</div>
  <table><thead><tr><th>Task</th><th>名称</th><th>页数</th><th>候选块</th><th>文字块</th><th>图示/残墨块</th><th>snap 扩框块数</th><th>每页块数</th></tr></thead><tbody>
  {''.join(f"<tr><td>T{o['task']:02d}</td><td>{esc(tmap[o['task']]['name'])}</td><td>{o['pages']}</td><td>{o['blocks']}</td><td>{o['text']}</td><td>{o['figure']}</td><td>{o.get('snapped', 0)}</td><td>{o['blocks']/max(1,o['pages']):.1f}</td></tr>" for o in sorted(cand_ov, key=lambda x: x['task']))}
  </tbody></table>
  <div class="sub">全量：{n_pages} 页 / {n_blocks} 候选块（文字 {n_text}，图示/残墨 {n_fig}）。候选块规则：qwen3.5-ocr 每行独立成文字块（无 line_merge）；残余墨迹（≥12px 连通域）独立成 figure 小块，<b>不做规则吸附、归属交 VLM</b>；<code>snap_blocks_to_ink</code> 只对“多数像素落在 OCR 行框内”的墨迹连通域做逐块扩框（cap=0.75*font）；家具/页码清理见 candidates/cleanup_stats.json。</div>
</section>

<section class="case" id="flagtable">
  <div class="title">规则 flag → judge(v2) 明细（{agg['flags']} 项：{agg['jp']} pass / {agg['jf']} fail / {agg['jn']} 非法）</div>
  <table><thead><tr><th>Case</th><th>Task</th><th>规则 flag</th><th>miss / extra</th><th>judge v2</th><th>category</th><th>conf</th><th>reason</th><th>证据</th></tr></thead>
  <tbody>{''.join(frows)}</tbody></table>
</section>

<section class="case">
  <div class="title">逐案证据卡（{len(cards)} 个 flag，<span class="bad">bad case 优先</span>：标准标注结果 ｜ 规则结果 ｜ VLM 结果 ｜ 分析结果）</div>
  <div class="sub">2×2 网格依次为：左上 标准标注结果（参考裁图+绿框）｜右上 规则结果（参考/预测框 + 漏墨/多墨像素）｜左下 VLM 结果（预测交付裁图+红框）｜右下 分析结果（上：分块视图① 原始 OCR 行；下：分块视图② 后处理候选块 + VLM 归属；均只画自身框，不叠加参考/预测框）。judge 的 verdict/category/confidence/reason 原样保留在卡片标题下。</div>
</section>
{''.join(cards)}

<section class="case">
  <div class="title">运行记录</div>
  <table><thead><tr><th>阶段</th><th>配置</th><th>耗时 / 调用</th><th>结果</th></tr></thead><tbody>
  <tr><td>输入与候选块</td><td>39 Task 合并数据（data/A1-28/input 115 页），A1-25 rev2 候选块生成脚本</td><td>—</td><td>{n_pages} 页 / {n_blocks} 块（文字 {n_text}，图示/残墨 {n_fig}）</td></tr>
  <tr><td>VLM 分组</td><td>deepseek-flash prompt_v3（group_prompt_v3）</td><td>{gtot['calls']} 次调用，{gtot['seconds']:.1f}s；tokens {gtot['usage']['total_tokens']:,}</td><td>{gtot['predicted_questions']} 题 / {gtot['predicted_fragments']} 片（39/39 Task attempts=1，missing=0）</td></tr>
  <tr><td>后处理（扩框）</td><td>A1-28/postprocess_expand.py：EX=max(10,0.45f)、EY=max(14,1.5f)；完全落扩框内的残余 figure 连通域不涂白；紧贴拼接</td><td>{post_sec:.1f}s</td><td>交付 {agg['rq']} 题 / {pred_doc['total']['predicted_fragments']} 片</td></tr>
  <tr><td>规则评测</td><td>A1-28/build_flags_evidence.py（bfv2.py，occurrence 配对）+ A1-23/evaluate.py（strict0，INK_PX_TOL=30）</td><td>—</td><td>evaluate ok {comp['total']['ok_questions']}/{comp['total']['rows_total']}（missing {comp['total']['missing']} / extra {comp['total']['extra']}，为 T3 加试题号别名）；参考题 strict0 flag {agg['flags']}，规则通过 {agg['rule']}/794</td></tr>
  <tr><td>VLM judge</td><td>deepseek-flash，prompt_judge_v2.txt（业务口径 v2）；run_judge_v2.py 6 并发 + retry_judge_errors.py + judge_t3_alias.py</td><td>首轮 {jtotal['calls']} 次调用 {jtotal['seconds']:.1f}s，tokens {jtotal['usage'].get('total_tokens',0):,}；另重试 4 次 + T3 别名补跑 4 次</td><td>最终 {agg['jp']} pass / {agg['jf']} fail / {agg['jn']} 非法（625 参考题 flag）</td></tr>
  <tr><td>冻结</td><td>scripts/A1-28/frozen/ + data/A1-28/freeze.json</td><td>{len(freeze.get('files', {}))} 个文件 sha256</td><td>{esc(freeze.get('created_at'))}</td></tr>
  </tbody></table>
</section>
"""
    css = """*{box-sizing:border-box} body{margin:0;background:#f3f5f8;color:#1c2430;font-family:"Segoe UI","Microsoft YaHei",system-ui,sans-serif}
.wrap{max-width:1280px;margin:0 auto;padding:28px 20px 60px} h1{font-size:22px;margin:0 0 6px} .top{color:#5a6678;font-size:14px;line-height:1.7;margin-bottom:16px}
.case{background:#fff;border:1px solid #dfe4ec;border-radius:14px;padding:16px 18px 18px;margin:16px 0 22px;box-shadow:0 1px 3px rgba(20,30,50,.06)}
.title{font-size:18px;font-weight:700} .sub{font-size:13.5px;color:#4a5668;margin-top:5px;line-height:1.65}
.meta2{font-size:12px;color:#5a6678;font-weight:400}
.stats{display:flex;flex-wrap:wrap;gap:10px;margin:12px 0}
.stat{background:#fff;border:1px solid #dfe4ec;border-radius:10px;padding:8px 14px;font-size:12.5px;color:#5a6678} .stat b{display:block;font-size:17px;color:#1c2430}
table{width:100%;border-collapse:collapse;margin-top:10px;font-size:12.5px} th,td{border:1px solid #e2e7ee;padding:6px 8px;text-align:left;vertical-align:top} th{background:#f3f6fb;color:#33415c;font-weight:600}
tr.hl td{background:#fff1f1;color:#a01d1d;font-weight:700}
tr.own td{background:#eef8f1} tr.ign td{background:#f2f4f7;color:#5a6678}
.tag{display:inline-block;font-size:11px;padding:0 5px;border-radius:4px;background:#dbe7f7;color:#1f4e9c;font-weight:600}
.tag.new{background:#fde8cf;color:#8a4b00}
.grid4{display:grid;grid-template-columns:1fr 1fr;gap:10px;margin-top:10px} .cell img{display:block;width:100%;height:auto;border:1px solid #eef1f5;border-radius:6px} .titlebadge{font-size:13px;font-weight:600;margin-left:8px}
.ok{color:#0b6b3a;font-weight:700} .bad{color:#a01d1d;font-weight:700} a{color:#1f4e9c}
code{background:#f1f4f8;padding:0 3px;border-radius:3px}"""
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(f'<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">\n<title>A1-28 全 39 Task 回归报告</title>\n<style>\n{css}\n</style></head><body><div class="wrap">\n{body}</div></body></html>', encoding="utf8")
    print("wrote", OUT, round(OUT.stat().st_size / 1024 / 1024, 1), "MB")
    print("agg", agg, "ds", {k: v for k, v in ds_agg.items()})
    print("fails", [(r["case_id"], r["category"]) for r in fails])
    print("miss_pos", len(miss_pos), "extra med/max", extra_med, extra_max)


if __name__ == "__main__":
    main()