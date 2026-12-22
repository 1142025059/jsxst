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
W = PROJ / "data/A1-31"
TAG = "group_prompt_v3_2_post_multi_expand"
INPUT = W / "input"
OUT = PROJ / "results/A1-31/full49_regression_report.html"
TASK_IDS = list(range(1, 50))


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
            "test_v3": "验证集 electronic_v3 (test_v3)", "test_v4": "回归集 electronic_v4 (原独立测试集，降级)"}


def main():
    comp = load(W / TAG / "comparison.json")
    flags_raw = load(W / "flags.json")["flags"]
    judge_doc = load(W / "judge/predictions.json")
    judge = {r["case_id"]: r for r in judge_doc["rows"]}
    pred_doc = load(W / TAG / "predictions.json")
    ref_doc = load(W / "reference_source.json")
    grp_doc = load(W / "group_prompt_v3_2/predictions.json")
    gpnt = load(W / "group_prompt_v3_2/timing.json")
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
              for d in ("val_v1", "val_v2", "test_v3", "test_v4")}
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
    for ds in ("val_v1", "val_v2", "test_v3", "test_v4"):
        da = ds_agg[ds]
        dsrows.append(
            f'<tr><td>{esc(DS_LABEL[ds])}</td><td>{da["tasks"]}</td><td>{da["rq"]}</td><td>{da["rule"]}</td>'
            f'<td>{da["flags"]}</td><td>{da["jp"]} / {da["jf"]}</td><td>{da["ok"]}/{da["rq"]}（{da["ok"]/max(1,da["rq"])*100:.2f}%）</td>'
            f'<td>{da["allpass"]}/{da["tasks"]}</td></tr>')
    dsrows.append(
        f'<tr class="hl"><td>合计（49 Task / 998 题）</td><td>49</td><td>{agg["rq"]}</td><td>{agg["rule"]}</td>'
        f'<td>{agg["flags"]}</td><td>{agg["jp"]} / {agg["jf"]}</td><td>{agg["ok"]}/{agg["rq"]}（{agg["ok"]/agg["rq"]*100:.2f}%）</td>'
        f'<td>{agg["allpass"]}/49</td></tr>')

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

    PRIORITY = ["T45-Q18-0"]

    def is_bad(cid):
        return judge.get(cid, {}).get("verdict") == "fail"

    ordered_cids = sorted(ref_cids, key=lambda c: (0 if is_bad(c) else (1 if c in PRIORITY else 2), PRIORITY.index(c) if c in PRIORITY else ref_cids.index(c)))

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

    pe = load_mod("pe29br", HERE / "postprocess_expand.py")
    task_pages_cache = {}
    blanked_page_cache = {}

    def delivered_page(ti, num, occ, pno):
        """涂白后的最终交付页（与 bfv2 strict0 口径一致）。"""
        key = (ti, str(num), int(occ), int(pno))
        if key in blanked_page_cache:
            return blanked_page_cache[key]
        if ti not in task_pages_cache:
            bdoc = load(W / f"candidates/t{ti}/blocks.json")
            pages, pn_ids, _base = pe.prepare_task_pages(
                tasks_map[str(ti)], bdoc["blocks"], bdoc.get("furniture", []), INPUT)
            grp_qs = grp_t[ti]["grouping"]["questions"]
            by_id = {b["id"]: b for b in bdoc["blocks"]}
            block_qowner = {}
            for qi, g in enumerate(grp_qs, 1):
                for bid in g["block_ids"]:
                    block_qowner.setdefault(bid, qi)
            cnt, qinfo = {}, {}
            for qi, g in enumerate(grp_qs, 1):
                n = str(g["number"]); c = cnt.get(n, 0); cnt[n] = c + 1
                qinfo[(n, c)] = (qi, g)
            task_pages_cache[ti] = dict(pages=pages, pn_ids=pn_ids, by_id=by_id,
                                        block_qowner=block_qowner, qinfo=qinfo)
        tc = task_pages_cache[ti]
        qi_g = tc["qinfo"].get((str(num), int(occ)))
        if qi_g is None:
            rgb = page_img(ti, pno).copy()
        else:
            qi, g = qi_g
            pq = pred_q[ti].get((str(num), int(occ))) or get_pred(ti, (str(num), int(occ)))
            fbs = [[int(round(v)) for v in f["bbox"]] for f in (pq or {}).get("fragments", []) if f["page"] == pno]
            kept = {bid for bid in g["block_ids"] if bid not in tc["pn_ids"]}
            img = pe.blank_question_page(tc["pages"][pno], tc["by_id"], tc["block_qowner"], qi, kept, fbs)
            rgb = Image.fromarray(img).convert("RGB")
        blanked_page_cache[key] = rgb
        return rgb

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

    def rule_panel(ti, rf, pf, fl, alias_rule=None, num=None, occ=None):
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
            box = delivered_page(ti, num, occ, pno) if num is not None else page_img(ti, pno)
            Wp, Hp = box.size
            m_orig = np.array(page_img(ti, pno).convert("L")) < 170
            m_del = np.array(box.convert("L")) < 170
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
                R[ry0 - oy:ry1 - oy, rx0 - ox:rx1 - ox] = m_orig[ry0:ry1, rx0:rx1]
                P[py0 - oy:py1 - oy, px0 - ox:px1 - ox] = m_del[py0:py1, px0:px1]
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
        panels = [std_panel(ref_im), rule_panel(ti, rf, pf, fl, alias_rule, num, occ), pred_panel(pred_im), raw_strip, blk_strip]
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

    title = "A1-31 · 49 Task 回归报告（39 dev + electronic_v4 降级回归；prompt_v3_2）"
    links = (f'<a href="../../data/A1-31/group_prompt_v3_2_post_multi_expand/predictions.json">predictions.json</a> · '
             f'<a href="../../data/A1-31/group_prompt_v3_2_post_multi_expand/comparison.json">comparison.json</a> · '
             f'<a href="../../data/A1-31/flags.json">flags.json</a> · '
             f'<a href="../../data/A1-31/judge/predictions.json">judge/predictions.json</a> · '
             f'<a href="../../data/A1-31/reference_source.json">reference_source.json</a> · '
             f'<a href="../../data/A1-31/task_map.json">task_map.json</a> · '
             f'<a href="../../data/A1-31/freeze.json">freeze.json</a> · '
             f'<a href="../../data/A1-31_log_group.txt">group log</a> · '
             f'<a href="../../data/A1-31_log_stages1.txt">post/eval/flags log</a> · '
             f'<a href="../../data/A1-31_log_judge.txt">judge log</a> · '
             f'<a href="../../data/A1-31_log_alias.txt">T3 alias log</a> · '
             f'<a href="../../data/A1-31_log_retry.txt">retry log</a>')

    body = f"""<h1>{title}</h1>
<div class="top">方案：<b>OCR + VLM 主线</b>（qwen3.5-ocr 每行独立成文字块、无 <code>line_merge</code>；残余墨迹独立成 figure 小块、无规则吸附，归属统一交 VLM 分组；后处理按页中位文字行高外扩并涂白非法墨迹；strict0 基于涂白交付图比较；judge v2 业务口径）。<br>
本批为 <b>49 Task 回归</b>：原 39 Task（<code>val_v1</code> 9 + <code>val_v2</code> 10 + <code>test_v3</code> 20）作为 dev/验证回归集；<code>electronic_v4</code> 首测暴露 BC-26（T6 = 本表 T45：Q18 的独立分式块 B135 被 VLM 分组误放 ignored_blocks，后处理涂白导致缺 1/11）后，本轮已<b>降级为回归集</b>（<code>test_v4</code>），合计 49 Task / 141 页 / 998 题 / 1065 参考片。<br>
本轮变更：仅优化分组提示词为 <code>prompt_v3_2.txt</code>（在规则 6 明确保护题内独立数字/分数/根式/上下标/公式小块，只有题外页眉页脚/页码/大题标题/污渍才 ignored；无法确定归属时归入同一阅读行/纵向重叠最连续的题目，不得丢 ignored），未改 OCR、候选块规则、后处理扩框、strict0 或 judge prompt。OCR 与候选块复用 A1-29 / A1-30 已冻结产物；测试/回归前已把流程复制到 <code>scripts/A1-31/frozen/</code> 并写入 <code>data/A1-31/freeze.json</code>。<br>
资源：{links}<br>
汇报格式按 <b>AGENTS.md §6</b>：每个 flag 案例 2×2 网格四图——标准标注结果（参考裁图+绿框）｜规则结果（涂白交付页 ROI：绿框=参考、红框=预测、蓝=漏墨像素、橙=多墨像素，标 miss/extra px）｜VLM 结果（预测交付裁图+红框）｜分析结果（分块视图①原始 OCR 行 + 分块视图②后处理候选块与 VLM 归属，均只画自身框、不叠加参考/预测框）；无 overview/zoom；图片 base64 内嵌。</div>
<div class="stats">
  <div class="stat"><b>{agg['ok']} / {agg['rq']}（{agg['ok']/agg['rq']*100:.2f}%）</b>合计通过（规则 {agg['rule']} + judge(v2) pass {agg['jp']}）</div>
  <div class="stat"><b>{agg['allpass']} / 49</b>Task 全题通过（未通过 Task：{', '.join('T%02d' % r['task'] for r in rows_t if not r['allpass']) or '无'}）</div>
  <div class="stat"><b>{agg['rule']} / {agg['rq']}</b>涂白交付图 strict0 规则通过 ｜ 参考题 flag {agg['flags']} 条（原始含 T3 重复行共 {len(flags_raw)} 条）</div>
  <div class="stat"><b>{agg['jp']} pass / {agg['jf']} fail / {agg['jn']} 非法</b>judge（业务口径 v2；{agg['flags']} 条参考题 flag 行）</div>
  <div class="stat"><b>998 / 998</b>题号匹配（T3 加试1-4 与 VLM 重复编号 1-4 按坐标/顺序别名对齐；原始口径 missing 4 / extra 4）</div>
  <div class="stat"><b>miss=0 的 flag：{miss0} / {agg['flags']}</b>（非零 miss {len(miss_pos)} 题；extra 中位 {extra_med}、最大 {extra_max} px）</div>
</div>

<section class="case">
  <div class="title">上一轮唯一失败修复验证：T45-Q18-0（原 electronic_v4 T06-Q18-0 / BC-26）</div>
  <div class="sub"><b>首测失败回顾</b>：上一轮 T6-Q18-0 的分数 <code>1/11</code> 被 OCR 正常识别为独立文字块 B135（bbox [614,348,638,396]），但 VLM prompt_v3_1 把 B135 放入 ignored_blocks；后处理按非本题块涂白，交付裁图空白，judge v2 判 fail / missing_element。<br>
  <b>本轮修复结果</b>：prompt_v3_2 分组后，T45（原 T6）Q18 的 block_ids 已包含 <code>B135</code>（Q18 = B127–B141 共 15 块），T45 ignored_blocks 仅为 B1/B2（试卷/大题标题）、B97/B113（大题标题）、B108/B159（页码），不再包含题内数字块；T45-Q18-0 从 strict0 flag 列表消失，judge v2 业务口径通过。逐图证据见 <a href="../../data/A1-31/judge/evidence/T45-Q18-0/2_pred.jpg">T45-Q18-0 交付裁图</a>（本轮不再列为 flag，故下方证据卡无该案例）。<br>
  <b>回归影响</b>：相对上一轮 39 Task 的 A1-29（参考题 flag 83）与本轮降级前 electronic_v4 的 14 条 flag 合并，本轮共 94 条参考题 flag；修复/消除 7 题（含 T45-Q18-0、T9-Q1-0、T9-Q5-0、T36-Q2/Q3/Q4/Q9-0），新出现严格口径 flag 4 题（T4-Q13-0、T20-Q15-0、T24-Q15-0、T30-Q10-0），均经 judge v2 复核为 pass（额外空白/噪点，不影响做题）。</div>
</section>

<section class="case">
  <div class="title">未通过项与规则 flag 说明（judge v2 fail：{len(fails)} 题）</div>
  <table><thead><tr><th>Case</th><th>Task</th><th>category</th><th>conf</th><th>judge reason</th></tr></thead><tbody>{''.join(fail_rows) if fail_rows else '<tr><td colspan="5">本轮 49 Task 回归无 judge fail 项（998 / 998 通过）</td></tr>'}</tbody></table>
  <div class="sub">
  <b>① 业务口径结论</b>：49 / 49 Task 全题通过，998 / 998 题通过；94 条参考题 strict0 flag 全部 judge v2 pass（{esc('，'.join(f'{str(k[0])}/{str(k[1])}：{v}' for k, v in cat_all.most_common()))}）。<br>
  <b>② 新增的 4 条严格口径 flag</b>（均 judge v2 pass，供人工复核）：T4-Q13-0、T20-Q15-0、T24-Q15-0、T30-Q10-0，详见下方规则 flag 明细与证据卡规则结果面板；并非业务 fail。<br>
  <b>③ T3 加试别名与 judge 说明</b>：T3 4 道加试仍按页 3 坐标/顺序与 VLM 重复编号 1-4 对齐，4 条重复行 T3-Q1-1..Q4-1 不计入参考题；别名 judge 中 T3-Q加试2-0 首次因旧版 overview/zoom 带入框外下一题标题被误判 foreign_content，改用干净交付裁图作概览/放大后复核为 pass / antialias；T32-Q15-0 模型返回合法 JSON 仅漏 <code>confidence</code>，按原文 verdict/category/reason 采纳（confidence 置 —）。原始 judge verdict/category/confidence/reason 均原样保留。<br>
  <b>④ 测试集纪律</b>：electronic_v4 已从独立测试集降级为回归集 <code>test_v4</code>；本轮 prompt_v3_2 使用了该批暴露的问题进行优化，之后该批不再作为未见测试集报告；后续需另备全新未参与调参的测试集。
  </div>
</section>

<section class="case">
  <div class="title">跨批次合计（49 Task / 998 题）</div>
  <table><thead><tr><th>数据集</th><th>Task</th><th>参考题</th><th>规则通过</th><th>flag</th><th>judge pass / fail</th><th>合计（规则+judge v2）</th><th>Task 全通过</th></tr></thead>
  <tbody>{''.join(dsrows)}</tbody></table>
  <div class="sub">合计口径：规则 strict0（涂白交付图）+ judge v2 pass；flag 数按参考题归一（T3 4 条重复编号 extra 行 T3-Q1-1..Q4-1 已剔除；原始 flags.json 共 {len(flags_raw)} 条）。</div>
</section>

<section class="case">
  <div class="title">逐 Task 结果（49 Task）</div>
  <table><thead><tr><th>Task</th><th>数据集</th><th>参考题</th><th>VLM 预测题</th><th>参考片</th><th>预测片</th><th>规则通过</th><th>flag</th><th>judge pass/fail/非法</th><th>合计（规则+judge v2）</th></tr></thead>
  <tbody>{''.join(trows)}</tbody></table>
  <div class="sub">口径：规则 strict0（<b>涂白交付图</b>：miss&gt;0 或 extra&gt;0 或片数/页序/题号不一致即 flag；T3 题号别名对齐后按参考题统计）→ judge v2 业务口径（允许少量多余/噪点不影响做题即 pass；截断/缺必要内容/大量多余/多出整图整题 fail）。合计 = 规则通过 + judge pass。</div>
</section>

<section class="case">
  <div class="title">候选块统计（复用 A1-25 rev2 冻结产物：OCR 行块 + 残余墨迹 figure 块，无规则归属）</div>
  <table><thead><tr><th>Task</th><th>名称</th><th>页数</th><th>候选块</th><th>文字块</th><th>图示/残墨块</th><th>snap 扩框块数</th><th>每页块数</th></tr></thead><tbody>
  {''.join(f"<tr><td>T{o['task']:02d}</td><td>{esc(tmap[o['task']]['name'])}</td><td>{o['pages']}</td><td>{o['blocks']}</td><td>{o['text']}</td><td>{o['figure']}</td><td>{o.get('snapped', 0)}</td><td>{o['blocks']/max(1,o['pages']):.1f}</td></tr>" for o in sorted(cand_ov, key=lambda x: x['task']))}
  </tbody></table>
  <div class="sub">合计：{n_pages} 页 / {n_blocks} 候选块（文字 {n_text}，图示/残墨 {n_fig}）。候选块规则：qwen3.5-ocr 每行独立成文字块（无 line_merge）；残余墨迹（≥12px 连通域）独立成 figure 小块，<b>不做规则吸附、归属交 VLM</b>；<code>snap_blocks_to_ink</code> 只对“多数像素落在 OCR 行框内”的墨迹连通域做逐块扩框（cap=0.75*font）；家具/页码清理见 candidates/cleanup_stats.json。</div>
</section>

<section class="case" id="flagtable">
  <div class="title">规则 flag → judge(v2) 明细（{agg['flags']} 项：{agg['jp']} pass / {agg['jf']} fail / {agg['jn']} 非法）</div>
  <table><thead><tr><th>Case</th><th>Task</th><th>规则 flag</th><th>miss / extra</th><th>judge v2</th><th>category</th><th>conf</th><th>reason</th><th>证据</th></tr></thead>
  <tbody>{''.join(frows)}</tbody></table>
</section>

<section class="case">
  <div class="title">逐案证据卡（{len(cards)} 个 flag，<span class="bad">关注项优先</span>：标准标注结果 ｜ 规则结果 ｜ VLM 结果 ｜ 分析结果）</div>
  <div class="sub">2×2 网格依次为：左上 标准标注结果（参考裁图+绿框）｜右上 规则结果（参考/预测框 + 漏墨/多墨像素）｜左下 VLM 结果（预测交付裁图+红框）｜右下 分析结果（上：分块视图① 原始 OCR 行；下：分块视图② 后处理候选块 + VLM 归属；均只画自身框，不叠加参考/预测框）。judge 的 verdict/category/confidence/reason 原样保留在卡片标题下。</div>
</section>
{''.join(cards)}

<section class="case">
  <div class="title">运行记录</div>
  <table><thead><tr><th>阶段</th><th>配置</th><th>耗时 / 调用</th><th>结果</th></tr></thead><tbody>
  <tr><td>输入与候选块</td><td>49 Task / 141 页（A1-31 汇总；OCR/候选块复用 A1-29 39 Task + A1-30 10 Task 冻结产物）</td><td>—</td><td>{n_pages} 页 / {n_blocks} 块（文字 {n_text}，图示/残墨 {n_fig}）</td></tr>
  <tr><td>VLM 分组</td><td>deepseek-flash prompt_v3_2（group_prompt_v3_2，冻结）；仅修改规则 6 保护题内独立数字/公式小块</td><td>{gtot['calls']} 次调用，{gtot['seconds']:.1f}s；tokens {gtot['usage']['total_tokens']:,}</td><td>{gtot['predicted_questions']} 题 / {gtot['predicted_fragments']} 片（49/49 Task attempts=1，missing=0）</td></tr>
  <tr><td>后处理（扩框）</td><td>A1-31/postprocess_expand.py（冻结副本同 A1-29 修复版）：EX=max(10,0.45f)、EY=max(14,1.5f)；完全落扩框内的残余 figure 连通域不涂白，外题 figure 块已被 VLM 明确归属其他题时不保留；紧贴拼接</td><td>{post_sec:.1f}s</td><td>交付 {agg['rq']} 题 / {pred_doc['total']['predicted_fragments']} 片</td></tr>
  <tr><td>规则评测</td><td>A1-31/bfv2.py（涂白交付图 strict0，occurrence 配对）+ A1-23/evaluate.py（INK_PX_TOL=30）</td><td>—</td><td>evaluate raw ok {comp['total']['ok_questions']}/{comp['total']['rows_total']}（missing {comp['total']['missing']} / extra {comp['total']['extra']}，为 T3 加试题号别名）；参考题归一后 strict0 flag {agg['flags']}，规则通过 {agg['rule']}/998</td></tr>
  <tr><td>VLM judge</td><td>deepseek-flash，prompt_judge_v2.txt（业务口径 v2）；run_judge_v2.py 并发执行（{len(flags_raw)} 条原始 flag 行）</td><td>{jtotal['calls']} 次调用，{jtotal['seconds']:.1f}s；tokens {jtotal['usage'].get('total_tokens',0):,}</td><td>最终 {agg['jp']} pass / {agg['jf']} fail / {agg['jn']} 非法（{agg['flags']} 条参考题 flag；含 T3 别名对齐与 T32 confidence 缺失采纳）</td></tr>
  <tr><td>冻结</td><td>scripts/A1-31/frozen/ + data/A1-31/freeze.json（prompt_v3_2 / 后处理 / 评测 / judge prompt / schema sha256）</td><td>{len(freeze.get('files', {}))} 个文件</td><td>{esc(freeze.get('created_at'))}</td></tr>
  <tr><td>数据集状态</td><td>electronic_v4 由独立测试集降级为回归集 test_v4；49 Task = 原 39 dev/val/test_v3 + 10 v4</td><td>—</td><td>本轮作为回归集使用；后续最终盲测需另建未参与调参的独立测试集</td></tr>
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
    OUT.write_text(f'<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">\n<title>A1-31 49 Task 回归报告（prompt_v3_2）</title>\n<style>\n{css}\n</style></head><body><div class="wrap">\n{body}</div></body></html>', encoding="utf8")
    print("wrote", OUT, round(OUT.stat().st_size / 1024 / 1024, 1), "MB")
    print("agg", agg, "ds", {k: v for k, v in ds_agg.items()})
    print("fails", [(r["case_id"], r["category"]) for r in fails])
    print("miss_pos", len(miss_pos), "extra med/max", extra_med, extra_max)


if __name__ == "__main__":
    main()
