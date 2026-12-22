"""A1-25: HTML quick-verification report for the 13 bad cases (format: AGENTS.md §6).

Rev2 (2026-12-20, user request): residual-ink small blocks are no longer rule-attached to
the nearest OCR line; they become independent figure blocks and the VLM grouping decides
their ownership. Reports the rev2 pipeline results (data/A1-25).
Covers the 5 tasks T8 / T12 / T13 / T16 / T17 (the 13 judge-fail cases of A1-24 live there).
Reads existing A1-25 artifacts only (predictions / comparison / flags / judge / candidates
/ grouping); for the bad cases that now pass the rule and therefore have no judge evidence
folder, it composes the reference crop and reuses the delivered crop from predictions.json
(no re-prediction).
"""
import base64
import html
import io
import json
import sys
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
PROJ = HERE.parents[1]
W = PROJ / "data/A1-25"
W24 = PROJ / "data/A1-24/test_t06_t20"
D24 = PROJ / "data/A1-24"
INPUT = D24 / "input"
OUT = PROJ / "results/A1-25/quick_bad13_report.html"
TASK_IDS = [8, 12, 13, 16, 17]
BAD13 = ["T8-Q1-0", "T8-Q3-0", "T8-Q4-0", "T8-Q13-0", "T12-Q1-0", "T12-Q3-0",
         "T13-Q1-0", "T13-Q3-0", "T13-Q5-0", "T16-Q13-0", "T16-Q14-0",
         "T17-Q6-0", "T17-Q14-0"]
# cause of each bad case in A1-24 (from the A1-24 T06-T20 report attribution)
CAUSE_OLD = {
    "T8-Q3-0": "A. line_merge 级联合并（Q3 块吞入 Q4 首行）",
    "T8-Q4-0": "A. line_merge 级联合并（Q4 首行被并入 Q3 块）",
    "T12-Q1-0": "A. line_merge 级联合并（装订线“考生号/订”并入题干块）",
    "T12-Q3-0": "A. line_merge 级联合并（“姓名/装”并入题干块）",
    "T13-Q1-0": "A. line_merge 级联合并（竖排“考生号”并入选项块）",
    "T13-Q3-0": "A. line_merge 级联合并（竖排“姓名”并入题干块）",
    "T13-Q5-0": "A. line_merge 级联合并（页边“县(市、区)”与上一题选项行并入本题块）",
    "T17-Q6-0": "A. line_merge 级联合并（邻栏第 14 题题干并入 Q6 行）",
    "T17-Q14-0": "A. line_merge 级联合并（Q14 题干并入 Q6 的行）",
    "T8-Q13-0": "B. 候选块残余墨迹吸附：Q12 答题横线+▲ 小块 [212,1187,409,1224] 被并入 Q13 首行块（y0 1228.8→1187）；rev2 已去掉该吸附规则",
    "T16-Q13-0": "C. VLM 分组把 4×4 方格配图挂到 Q13",
    "T16-Q14-0": "C. VLM 分组把 4×4 方格配图挂到 Q13，Q14 缺配图",
    "T8-Q1-0": "D. 页边残字“答”被并入 Q1 行（line_merge 后无法涂白）",
}
NEW_CAUSE = {
    "T16-Q7-0": "rev1 曾新出现（竖分隔线 figure 块被 VLM 分进 Q7）；rev2 VLM 把它放回 ignored，本轮规则通过。",
    "T17-Q2-0": "新出现（相对 A1-24）：页右侧约 5×21px 的细碎 figure 块（x=779–813）本轮被 VLM 放进 ignored → 少 59px 墨（正文公式完整，judge pass）。",
    "T17-Q3-0": "新出现（相对 A1-24）：细碎 figure 块被 VLM 放进 ignored → 少 58px 墨（judge pass）。",
    "T17-Q4-0": "新出现（相对 A1-24）：细碎 figure 块被 VLM 放进 ignored → 少 59px 墨（judge pass）。",
    "T17-Q9-0": "新出现（相对 A1-24）：细碎 figure 块被 VLM 放进 ignored → 少 102px 墨（judge pass）。",
    "T8-Q5-0": "口径变化：A1-24 判 pass（关注左侧残字），A1-25 残字已消失，但同一预测框 y0=1451 切到 y² 指数 2 的上沿（miss 9px）→ judge 判 fail truncation（待人工终裁）。",
}
FAIL_NOTE = {
    "T17-Q14-0": ("rev2 回归：Q14 约束条件大括号下的两行不等式（x−y≥−1、3x−y≤3）OCR 未单独成行，"
                  "去掉残余墨迹吸附后成为独立 figure 块 B78 [1141,935,1261,971]、B85 [1141,999,1255,1037]；"
                  "本轮 VLM 分组把 B78/B85 放进 ignored（rev1 的吸附/合并版本 VLM 是分给 Q14 的）→ 预测框 "
                  "[841,970,1570,1065] 缺上方两行（miss 303），judge fail missing_element。属 VLM 归类失误，非候选块几何错误。"),
}

KIND_COL = {"text": (30, 90, 200), "figure": (150, 70, 190)}
COL_REF = (11, 107, 58)
COL_PRED = (200, 30, 30)
COL_IGN = (125, 133, 145)

sys.path.insert(0, str(HERE))
from crop_compose import compose_fragments


def furl(p):
    return "file:///" + str(p).replace("\\", "/")


def load(p):
    return json.loads(Path(p).read_text(encoding="utf8"))


def load_font(size):
    for p in ("C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/msyhbd.ttc", "C:/Windows/Fonts/arial.ttf"):
        if Path(p).exists():
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                pass
    return ImageFont.load_default()


def b64(im, q=80, max_w=1200):
    if im.width > max_w:
        im = im.resize((max_w, max(1, int(round(im.height * max_w / im.width)))), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=q, optimize=True)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def compose_compare(ref_path, pred_path, header=34, gap=16):
    a = Image.open(ref_path).convert("RGB")
    b = Image.open(pred_path).convert("RGB")
    H = max(a.height, b.height)

    def fit(im):
        if im.height == H:
            return im
        return im.resize((max(1, round(im.width * H / im.height)), H), Image.LANCZOS)

    a, b = fit(a), fit(b)
    w = a.width + gap + b.width
    out = Image.new("RGB", (w, H + header), (255, 255, 255))
    dr = ImageDraw.Draw(out)
    f = load_font(19)
    dr.rectangle([0, 0, a.width, header], fill=COL_REF)
    dr.text((10, 6), "参考（标准）", font=f, fill=(255, 255, 255))
    dr.rectangle([a.width + gap, 0, w, header], fill=COL_PRED)
    dr.text((a.width + gap + 10, 6), "预测（交付）", font=f, fill=(255, 255, 255))
    out.paste(a, (0, header))
    out.paste(b, (a.width + gap, header))
    dr.rectangle([a.width, header, a.width + gap, H + header], fill=(205, 210, 220))
    return out


def block_overlay(page_img, bdoc, owner, ref_frags, pred_frags, page_no, margin=60, max_w=1150):
    """OCR 分块 view: only candidate blocks over the ROI of one page (no ref/pred boxes)."""
    boxes = [f["bbox"] for f in ref_frags + pred_frags if f["page"] == page_no]
    x0 = max(0, int(min(b[0] for b in boxes) - margin))
    y0 = max(0, int(min(b[1] for b in boxes) - margin))
    x1 = min(page_img.width, int(max(b[2] for b in boxes) + margin))
    y1 = min(page_img.height, int(max(b[3] for b in boxes) + margin))
    crop = page_img.crop((x0, y0, x1, y1))
    scale = min(2.0, max_w / crop.width)
    if abs(scale - 1.0) > 0.01:
        crop = crop.resize((max(1, round(crop.width * scale)), max(1, round(crop.height * scale))), Image.LANCZOS)
    dr = ImageDraw.Draw(crop)
    f15 = load_font(15)
    tx = lambda bx: (bx - x0) * scale
    ty = lambda by: (by - y0) * scale

    def in_roi(b):
        return b["page"] == page_no and not (b["x1"] < x0 or b["x0"] > x1 or b["y1"] < y0 or b["y0"] > y1)

    for b in bdoc["blocks"]:
        if not in_roi(b):
            continue
        ow = owner.get(b["id"], "")
        col = COL_IGN if ow == "IGN" else KIND_COL.get(b.get("kind", "text"), (0, 130, 130))
        r = [tx(b["x0"]), ty(b["y0"]), tx(b["x1"]), ty(b["y1"])]
        dr.rectangle(r, outline=col, width=2)
        lab = b["id"] + (("→" + ow) if ow else "")
        tw = dr.textlength(lab, font=f15)
        ly = max(0, r[1] - 17)
        dr.rectangle([r[0], ly, r[0] + tw + 4, ly + 17], fill=(255, 255, 255))
        dr.text((r[0] + 2, ly), lab, fill=col, font=f15)
    return crop, [x0, y0, x1, y1]


COL_RAW = (0, 132, 118)


def raw_ocr_overlay(page_img, lines, ref_frags, pred_frags, page_no, margin=60, max_w=1150):
    """原始 OCR view: ONLY the OCR lines returned by the model (no post-processing at all)."""
    boxes = [f["bbox"] for f in ref_frags + pred_frags if f["page"] == page_no]
    x0 = max(0, int(min(b[0] for b in boxes) - margin))
    y0 = max(0, int(min(b[1] for b in boxes) - margin))
    x1 = min(page_img.width, int(max(b[2] for b in boxes) + margin))
    y1 = min(page_img.height, int(max(b[3] for b in boxes) + margin))
    crop = page_img.crop((x0, y0, x1, y1))
    scale = min(2.0, max_w / crop.width)
    if abs(scale - 1.0) > 0.01:
        crop = crop.resize((max(1, round(crop.width * scale)), max(1, round(crop.height * scale))), Image.LANCZOS)
    dr = ImageDraw.Draw(crop)
    f15 = load_font(15)
    tx = lambda bx: (bx - x0) * scale
    ty = lambda by: (by - y0) * scale
    for i, ln in enumerate(lines, 1):
        bx0, by0, bx1, by1 = [float(v) for v in ln["bbox_px"]]
        if bx1 < x0 or bx0 > x1 or by1 < y0 or by0 > y1:
            continue
        r = [tx(bx0), ty(by0), tx(bx1), ty(by1)]
        dr.rectangle(r, outline=COL_RAW, width=2)
        lab = f"L{i}"
        tw = dr.textlength(lab, font=f15)
        ly = max(0, r[1] - 17)
        dr.rectangle([r[0], ly, r[0] + tw + 4, ly + 17], fill=(255, 255, 255))
        dr.text((r[0] + 2, ly), lab, fill=COL_RAW, font=f15)
    return crop, [x0, y0, x1, y1]


def esc(s):
    return html.escape(str(s), quote=True)


def group_qs(qs):
    out, cnt = {}, {}
    for q in qs:
        n = str(q["number"])
        out[(n, cnt.get(n, 0))] = q
        cnt[n] = cnt.get(n, 0) + 1
    return out


def summarize(comp, flags, judge, task_ids):
    rows = []
    for t in comp["tasks"]:
        ti = t["task"]
        if ti not in task_ids:
            continue
        tf = [f for f in flags["flags"] if f["task"] == ti]
        jp = sum(1 for f in tf if judge.get(f"T{ti}-Q{f['key'][0]}-{f['key'][1]}", {}).get("verdict") == "pass")
        jf = len(tf) - jp
        rows.append(dict(task=ti, refq=t["reference_questions"], predq=t["predicted_questions"],
                         reff=t["reference_fragments"], predf=t["predicted_fragments"],
                         rule=t["reference_questions"] - len(tf), flag=len(tf), jp=jp, jf=jf,
                         ok=t["reference_questions"] - len(tf) + jp))
    return rows


def agg(rows):
    return dict(refq=sum(r["refq"] for r in rows), predq=sum(r["predq"] for r in rows),
                reff=sum(r["reff"] for r in rows), predf=sum(r["predf"] for r in rows),
                rule=sum(r["rule"] for r in rows), flag=sum(r["flag"] for r in rows),
                jp=sum(r["jp"] for r in rows), jf=sum(r["jf"] for r in rows), ok=sum(r["ok"] for r in rows),
                tasks=len(rows), tpass=sum(1 for r in rows if r["ok"] == r["refq"]))


def flag_fe(fl):
    fr = max(fl.get("fragments", []) or [{}], key=lambda x: x.get("miss_px", 0) + x.get("extra_px", 0))
    return fr.get("miss_px", 0), fr.get("extra_px", 0)


def main():
    comp_new = load(W / "group_prompt_v3_post_multi/comparison.json")
    flags_new = load(W / "flags.json")
    judge_new = {r["case_id"]: r for r in load(W / "judge/predictions.json")["rows"]}
    comp_old = load(W24 / "group_prompt_v3_post_multi/comparison.json")
    flags_old = load(W24 / "flags.json")
    judge_old = {r["case_id"]: r for r in load(W24 / "judge/predictions.json")["rows"]}
    pred_new = load(W / "group_prompt_v3_post_multi/predictions.json")
    pred_tasks = {t["task"]: t for t in pred_new["tasks"]}
    ref_new = load(W / "reference_source.json")
    ref_tasks = {t["task"]: t for t in ref_new["tasks"]}
    gp_tasks = {t["task"]: t for t in load(W / "group_prompt_v3/predictions.json")["tasks"]}
    tasks_map = load(D24 / "tasks.json")

    fl_new = {f"T{f['task']}-Q{f['key'][0]}-{f['key'][1]}": f for f in flags_new["flags"]}
    fl_old = {f"T{f['task']}-Q{f['key'][0]}-{f['key'][1]}": f for f in flags_old["flags"]}
    case_new = {f"T{c['task']}-Q{c['number']}-{c['occurrence']}": c for c in comp_new["cases"]}

    rows_new = summarize(comp_new, flags_new, judge_new, TASK_IDS)
    rows_old = summarize(comp_old, flags_old, judge_old, TASK_IDS)
    a_new, a_old = agg(rows_new), agg(rows_old)
    old_by_task = {r["task"]: r for r in rows_old}

    # ---------------- 13 bad cases before / after
    def fixed_status(cid):
        if cid not in fl_new:
            return "pass_rule"
        if judge_new.get(cid, {}).get("verdict") == "pass":
            return "pass_judge"
        return "fail"

    bad_rows, n_fix_rule, n_fix_judge, n_fail = [], 0, 0, 0
    for cid in BAD13:
        st = fixed_status(cid)
        if st == "pass_rule":
            n_fix_rule += 1
        elif st == "pass_judge":
            n_fix_judge += 1
        else:
            n_fail += 1
        oro = judge_old.get(cid, {})
        nro = judge_new.get(cid)
        old_fe = flag_fe(fl_old[cid]) if cid in fl_old else (0, 0)
        if cid in fl_new:
            new_fe = flag_fe(fl_new[cid])
            rule_str = f'<span class="bad">flag</span>（miss {new_fe[0]} / extra {new_fe[1]}）'
        else:
            rule_str = '<span class="ok">通过（0 容差）</span>'
        if nro:
            jcls = "ok" if nro["verdict"] == "pass" else "bad"
            jstr = f'<span class="{jcls}">{nro["verdict"]}</span> · {esc(nro["category"])}<br><span class="meta2">{esc(nro["reason"])}</span>'
        else:
            jstr = '<span class="meta2">—（未进 judge）</span>'
        res = {"pass_rule": '<span class="ok">已修复（规则 0 容差）</span>',
               "pass_judge": '<span class="ok">已修复（judge pass）</span>',
               "fail": '<span class="bad">仍失败</span>'}[st]
        bad_rows.append(
            f'<tr class="{"hl" if st == "fail" else ""}"><td>{cid}</td><td>{esc(CAUSE_OLD.get(cid, ""))}</td>'
            f'<td><span class="bad">flag</span>（{old_fe[0]} / {old_fe[1]}）</td>'
            f'<td><span class="bad">{esc(oro.get("verdict"))}</span> · {esc(oro.get("category"))}</td>'
            f'<td>{rule_str}</td><td>{jstr}</td><td>{res}</td>'
            f'<td>{"<a href=\'#" + cid + "\'>对比 + OCR 分块 ↓</a>"}</td></tr>')

    # ---------------- per-task table
    trows = []
    for r in rows_new:
        o = old_by_task[r["task"]]
        ok = r["ok"] == r["refq"]
        cell = f'<span class="{"ok" if ok else "bad"}">{"通过" if ok else "未通过"} {r["ok"]}/{r["refq"]}</span>'
        tr = "hl" if not ok else ""
        trows.append(f'<tr class="{tr}"><td>T{r["task"]:02d}</td><td>{r["refq"]}</td><td>{r["predq"]}</td>'
                     f'<td>{r["reff"]}</td><td>{r["predf"]}</td><td>{r["rule"]}</td><td>{r["flag"]}</td>'
                     f'<td>{r["jp"]} / {r["jf"]}</td><td>{cell}</td><td>{o["ok"]}/{o["refq"]}（{o["rule"]}+{o["jp"]} judge）</td></tr>')

    # ---------------- flags -> judge detail table (17)
    frows = []
    for cid, r in judge_new.items():
        f = fl_new[cid]
        mi, ex = flag_fe(f)
        cls = "ok" if r["verdict"] == "pass" else "bad"
        tag = ' <span class="tag">bad13</span>' if cid in BAD13 else (' <span class="tag new">新</span>' if cid not in fl_old else "")
        frows.append(
            f"<tr><td>{cid}{tag}</td><td>{esc(', '.join(f['reasons']))}</td><td>{mi} / {ex}</td>"
            f"<td><span class='{cls}'>{r['verdict']}</span></td><td>{esc(r['category'])}</td>"
            f"<td>{esc(r['confidence'])}</td><td>{esc(r['reason'])}</td>"
            f"<td><a href='#{cid}'>对比 + OCR 分块 ↓</a></td></tr>")

    # ---------------- evidence images
    blocks_cache, pages_cache, ocr_cache = {}, {}, {}
    page_img_cache = {}

    def page_img(ti, pno):
        k = (ti, pno)
        if k not in page_img_cache:
            page_img_cache[k] = Image.open(INPUT / tasks_map[str(ti)][pno - 1]).convert("RGB")
        return page_img_cache[k]

    def case_evidence(cid):
        ti = int(cid.split("-")[0][1:])
        num = cid.split("-")[1][1:]
        occ = int(cid.split("-")[2])
        ev = W / "judge/evidence" / cid
        if (ev / "1_ref.jpg").exists() and (ev / "2_pred.jpg").exists():
            return ev / "1_ref.jpg", ev / "2_pred.jpg"
        # rule pass now: compose reference from reference fragments (existing label) + reuse delivered crop
        d = W / "quick_report/cases" / cid
        d.mkdir(parents=True, exist_ok=True)
        rq = group_qs(ref_tasks[ti]["questions"])[(num, occ)]
        pq = group_qs(pred_tasks[ti]["questions"])[(num, occ)]
        ref_p = d / "1_ref.jpg"; pred_p = d / "2_pred.jpg"
        if not ref_p.exists():
            pages = [page_img(ti, p) for p in range(1, len(tasks_map[str(ti)]) + 1)]
            rimg = compose_fragments(pages, [dict(page=f["page"], bbox=[int(round(v)) for v in f["bbox"]]) for f in rq["fragments"]])
            rimg.save(ref_p, quality=92)
        if not pred_p.exists():
            Image.open(W / "group_prompt_v3_post_multi" / pq["full_image"]).convert("RGB").save(pred_p, quality=92)
        return ref_p, pred_p

    def frags_of(cid):
        ti = int(cid.split("-")[0][1:]); num = cid.split("-")[1][1:]; occ = int(cid.split("-")[2])
        rq = group_qs(ref_tasks[ti]["questions"])[(num, occ)]
        pq = group_qs(pred_tasks[ti]["questions"])[(num, occ)]
        return rq["fragments"], pq["fragments"]

    def build_card(cid, head_html, sub_html):
        ti = int(cid.split("-")[0][1:])
        ref_frags, pred_frags = frags_of(cid)
        ref_p, pred_p = case_evidence(cid)
        cmp_uri = b64(compose_compare(ref_p, pred_p), q=80, max_w=1250)
        g = gp_tasks[ti]["grouping"]
        owner = {}
        for q in g["questions"]:
            for bid in q["block_ids"]:
                owner[bid] = "Q" + str(q["number"])
        for bid in (g.get("ignored_blocks") or []):
            owner[bid] = "IGN"
        if ti not in blocks_cache:
            blocks_cache[ti] = load(W / f"candidates/t{ti}/blocks.json")
        bdoc = blocks_cache[ti]
        own_q = "Q" + cid.split("-")[1][1:]
        pages = sorted({x["page"] for x in ref_frags} | {x["page"] for x in pred_frags})
        ocr_html = []
        for pno in pages:
            # ---- (a) raw OCR: model output only, no post-processing
            key = (ti, pno)
            if key not in ocr_cache:
                ocr_cache[key] = load(W / f"ocr_qwen35/t{ti}_p{pno}_loc.json")["lines"]
            raw_lines = ocr_cache[key]
            raw_ov, raw_roi = raw_ocr_overlay(page_img(ti, pno), raw_lines, ref_frags, pred_frags, pno)
            raw_uri = b64(raw_ov, q=80, max_w=1150)
            rrs = []
            for i, ln in enumerate(raw_lines, 1):
                bx0, by0, bx1, by1 = [float(v) for v in ln["bbox_px"]]
                if bx1 < raw_roi[0] or bx0 > raw_roi[2] or by1 < raw_roi[1] or by0 > raw_roi[3]:
                    continue
                txt = ln.get("text", "")
                if len(txt) > 140:
                    txt = txt[:140] + "…"
                rrs.append(f"<tr><td>L{i}</td><td>[{round(bx0)}, {round(by0)}, {round(bx1)}, {round(by1)}]</td><td>{esc(txt)}</td></tr>")
            ocr_html.append(
                f'<div class="ocrrow"><div class="plabel raw">① 原始 OCR · 第 {pno} 页（ROI {raw_roi}）：qwen3.5-ocr 模型直接返回的 OCR 行（ocr_qwen35/t{ti}_p{pno}_loc.json），<b>未做任何后处理</b>（无残余墨迹块 / 无跨栏尾合并 / 无家具清理 / 无吸附）；青绿框=OCR 行，标签 Lxx=行号</div>'
                f'<img src="{raw_uri}">'
                f'<table><thead><tr><th>行号</th><th>bbox [x0,y0,x1,y1]</th><th>OCR 文本（模型原始输出）</th></tr></thead>'
                f'<tbody>{"".join(rrs)}</tbody></table></div>')
            # ---- (b) post-processed candidate blocks
            ov, roi = block_overlay(page_img(ti, pno), bdoc, owner, ref_frags, pred_frags, pno)
            uri = b64(ov, q=80, max_w=1150)
            inroi = [b for b in bdoc["blocks"]
                     if b["page"] == pno and not (b["x1"] < roi[0] or b["x0"] > roi[2] or b["y1"] < roi[1] or b["y0"] > roi[3])]
            inroi.sort(key=lambda b: (b["y0"], b["x0"]))
            brs = []
            for b in inroi:
                ow = owner.get(b["id"], "—")
                txt = b.get("text", "")
                if len(txt) > 140:
                    txt = txt[:140] + "…"
                trc = ' class="own"' if ow == own_q else (' class="ign"' if ow == "IGN" else "")
                brs.append(f"<tr{trc}><td>{b['id']}</td><td>{esc(b.get('kind'))}</td><td>p{pno}·c{b.get('column')}</td>"
                           f"<td>[{b['x0']}, {b['y0']}, {b['x1']}, {b['y1']}]</td><td>{esc(ow)}</td><td>{esc(txt)}</td></tr>")
            ocr_html.append(
                f'<div class="ocrrow"><div class="plabel ocr">② 后处理后的候选块 · 第 {pno} 页（ROI {roi}）：A1-25 rev2 blocks.json（无 line_merge；残余墨迹小块不吸附、独立成 figure 块后交 VLM 归类；另有残余墨迹图示块 / 跨栏尾合并 / 页眉页脚清理 / snap 贴边吸附）；蓝=文字块 · 紫=图示块 · 灰=IGN；标签 Bxx→归属（Qn 或 IGN）</div>'
                f'<img src="{uri}">'
                f'<table><thead><tr><th>块 ID</th><th>类型</th><th>页·列</th><th>bbox [x0,y0,x1,y1]</th><th>归属</th><th>OCR 文本</th></tr></thead>'
                f'<tbody>{"".join(brs)}</tbody></table></div>')
        return (f'<section class="case" id="{cid}">{head_html}{sub_html}'
                f'<div class="sub">参考片段：{esc(json.dumps([{"page": f["page"], "bbox": f["bbox"]} for f in ref_frags], ensure_ascii=False))}；'
                f'预测片段：{esc(json.dumps([{"page": f["page"], "bbox": f["bbox"]} for f in pred_frags], ensure_ascii=False))}</div>'
                f'<div class="cmp"><div class="plabel">参考（标准） ｜ 预测（交付）</div><img src="{cmp_uri}"></div>'
                f'{"".join(ocr_html)}</section>')

    # --- cards A: 13 bad cases
    bad_cards = []
    for cid in BAD13:
        st = fixed_status(cid)
        ti = int(cid.split("-")[0][1:])
        if st == "pass_rule":
            status = '<span class="ok">A1-25：规则 0 容差通过（未进 judge，无需 judge）</span>'
        else:
            r = judge_new[cid]
            cls = "ok" if r["verdict"] == "pass" else "bad"
            mi, ex = flag_fe(fl_new[cid])
            status = (f'<span class="{cls}">A1-25：规则 flag（miss {mi} / extra {ex}）→ judge {r["verdict"]} · '
                      f'{esc(r["category"])} · {esc(r["confidence"])}</span>')
        head = (f'<div class="title">{cid}　{status}<span class="back"><a href="#table13">↑ 回 13 案对照表</a></span></div>')
        sub = (f'<div class="sub">原归因（A1-24）：{esc(CAUSE_OLD.get(cid, ""))}<br>'
               f'A1-24 judge：{esc(judge_old.get(cid, {}).get("verdict"))} · {esc(judge_old.get(cid, {}).get("category"))} · '
               f'{esc(judge_old.get(cid, {}).get("reason"))}')
        if cid in judge_new:
            sub += f'<br>A1-25 judge：{esc(judge_new[cid]["reason"])}'
        if cid in NEW_CAUSE:
            sub += f'<br>A1-25 说明：{esc(NEW_CAUSE[cid])}'
        sub += "</div>"
        bad_cards.append(build_card(cid, head, sub))

    # --- cards B: remaining A1-25 flags
    other_cards = []
    for cid, r in judge_new.items():
        if cid in BAD13:
            continue
        f = fl_new[cid]
        mi, ex = flag_fe(f)
        cls = "ok" if r["verdict"] == "pass" else "bad"
        isnew = cid not in fl_old
        head = (f'<div class="title">{cid}{" <span class=\'tag new\'>A1-25 新出现</span>" if isnew else ""}　'
                f'<span class="{cls}">judge {r["verdict"]}</span> <span class="meta">· {esc(r["category"])} · {esc(r["confidence"])}</span>'
                f'<span class="back"><a href="#flagtable">↑ 回明细表</a></span></div>')
        sub = (f'<div class="sub">规则 flag：{esc(", ".join(f["reasons"]))} ｜ miss / extra：{mi} / {ex}'
               f'{"（A1-24 未 flag）" if isnew else "（A1-24 已 flag：miss %d / extra %d）" % flag_fe(fl_old[cid]) if cid in fl_old else ""}<br>'
               f'judge reason：{esc(r["reason"])}')
        if cid in NEW_CAUSE:
            sub += f'<br>A1-25 说明：{esc(NEW_CAUSE[cid])}'
        sub += "</div>"
        other_cards.append(build_card(cid, head, sub))

    # ---------------- dynamic narrative pieces (rev2)
    STATUS_LABEL = {"pass_rule": '<span class="ok">规则通过</span>',
                    "pass_judge": '<span class="ok">judge pass</span>',
                    "fail": '<span class="bad">仍失败（judge fail）</span>'}
    CASE_NOTE = [
        ("T8-Q3-0", "A. line_merge 级联合并", "“准考证号/内”与 Q4 首行各自独立成块，VLM 正确归类"),
        ("T8-Q4-0", "A. line_merge 级联合并", "Q4 首行独立成块，VLM 正确归类"),
        ("T12-Q1-0", "A. line_merge 级联合并", "页边“考生号/装/订”独立成块，不再并进题干"),
        ("T12-Q3-0", "A. line_merge 级联合并", "页边“姓名/装”独立成块，不再并进题干"),
        ("T13-Q1-0", "A. line_merge 级联合并", "竖排“考生号”独立成块，不再并进选项"),
        ("T13-Q3-0", "A. line_merge 级联合并", "竖排“姓名”独立成块，不再并进题干"),
        ("T17-Q6-0", "A. line_merge 级联合并", "邻栏 Q14 题干不再与 Q6 行合并，Q6 完整"),
        ("T13-Q5-0", "A. line_merge 级联合并", "“县(市、区)”与上一题选项行不再并入；拼接收紧后题干在上、选项紧贴在下，无大空白"),
        ("T17-Q14-0", "A. line_merge 级联合并", "与 Q6 的级联合并已消除；rev2 因 VLM 把两行不等式 figure 块（B78/B85）放进 ignored 而失败，见 ②"),
        ("T8-Q13-0", "B. 残余墨迹小块吸附（rev2 取消）",
         "去掉 build_page 的“残余墨迹小块吸附到最近 OCR 行”规则后：Q12 答题横线+▲ [212,1187,409,1224] 独立成 figure 块 B121，"
         "由 VLM 归入 Q12（Q12 = B120+B121）；Q13 = B122+B123+B124；Q12、Q13 规则均 0 容差通过"),
        ("T16-Q13-0", "C. 配图归属", "4×4 方格图不再挂到 Q13"),
        ("T16-Q14-0", "C. 配图归属", "4×4 方格图正确归入 Q14；extra 是图/文 union 框内上方空白（交付已涂白），judge pass"),
        ("T8-Q1-0", "D. 页边残字", "“答”独立成块后由 VLM 归入 ignored，不再混入 Q1"),
    ]
    fix_rows = []
    for cid, grp, note in CASE_NOTE:
        fix_rows.append(
            f'<tr><td>{esc(grp)}</td><td>{cid}</td><td>{STATUS_LABEL[fixed_status(cid)]}</td>'
            f'<td>{esc(note)}</td><td><a href="#{cid}">↓</a></td></tr>')
    fail_rows = []
    for cid in BAD13:
        if fixed_status(cid) == "fail":
            r = judge_new[cid]
            fail_rows.append(
                f'<tr class="hl"><td>{cid}</td><td>miss {r["rule"]["miss_px"]} / extra {r["rule"]["extra_px"]}</td>'
                f'<td><span class="bad">fail</span> · {esc(r["category"])}</td>'
                f'<td>{esc(FAIL_NOTE.get(cid, r["reason"]))}</td><td><a href="#{cid}">↓</a></td></tr>')
    new_flags = [cid for cid in judge_new if cid not in fl_old]
    new_flag_rows = []
    for cid in new_flags:
        r = judge_new[cid]
        f = fl_new[cid]
        mi, ex = flag_fe(f)
        cls = "ok" if r["verdict"] == "pass" else "bad"
        new_flag_rows.append(
            f'<tr><td>{cid}</td><td>{mi} / {ex}</td><td><span class="{cls}">{r["verdict"]}</span></td>'
            f'<td>{esc(NEW_CAUSE.get(cid, r["reason"]))}</td><td><a href="#{cid}">↓</a></td></tr>')
    tpass_names = " / ".join(f"T{r['task']}" for r in rows_new if r["ok"] == r["refq"])
    tfail_names = "、".join(f"T{r['task']}（{r['ok']}/{r['refq']}）" for r in rows_new if r["ok"] != r["refq"])
    failed_bad_names = "、".join(c for c in BAD13 if fixed_status(c) == "fail") or "无"

    # ---------------- runtime record
    gt = load(W / "group_prompt_v3/timing.json")["total"]
    jt = load(W / "judge/predictions.json")["total"]
    fz = load(W / "freeze.json")
    cand_ov = load(W / "candidates/overview.json")
    ocr_ov = load(W / "ocr_qwen35/summary.json")["rows"]
    nb_tot = sum(x["blocks"] for x in cand_ov)
    nb_txt = sum(x["text"] for x in cand_ov)
    nb_fig = sum(x["figure"] for x in cand_ov)
    old_cand = []
    for ti in TASK_IDS:
        d = load(W24 / f"candidates/t{ti}/blocks.json")
        old_cand.append(len(d["blocks"]))
    N = nb_tot

    body = f"""<h1>A1-25（rev2）· 快速验证报告：去掉 line_merge + 多片紧贴拼接 + 去掉残余墨迹吸附（只在 13 个 bad case 所在 5 Task 重测）</h1>
<div class="top">本轮（rev2，2026-12-20）相对 rev1 的改动：<b>③ 候选块阶段去掉 A1-11 <code>build_page</code> 的“残余墨迹小块吸附到最近 OCR 行”规则</b>——残余墨迹连通域一律独立成 figure 小块（不再由规则判归属），交由 deepseek-flash VLM 分组决定归属（或 IGN）；<b>① 去掉 <code>line_merge</code></b>（每条 OCR 行直接成为候选文字块）；<b>② 多片段拼接收紧</b>（按片段阅读顺序紧贴纵向堆叠：下一片 y = 已拼高度 + 片内 y；参考裁图与预测交付裁图同步）。其余如常：残余墨迹图示块、跨栏尾部合并、页眉页脚清理、snap 贴边吸附保持不变。<br>
范围：只重测含 13 个 bad case 的 5 个 Task（T8 / T12 / T13 / T16 / T17，12 页 / {a_new['refq']} 题），<b>未做其余 15 Task 的回归</b>；OCR 复用 A1-24/test_t06_t20 的 qwen3.5-ocr 结果（未重跑 OCR）；其余阶段与 A1-24 相同（grouping prompt=prompt_v3、后处理只合并大框+涂白、strict0 规则 + deepseek-flash judge）。推理阶段只读原图与题图映射，reference 仅在评测阶段使用。工作目录：data/A1-25/（rev1 产物备份在 data/A1-25/rev1/；冻结哈希见 freeze.json）。<br>
证据约定（AGENTS.md §6）：每个案例给「参考（标准）｜预测（交付）」合并对比图 + 两份 OCR 视图与表（① 原始 OCR = 模型直接返回的 OCR 行、未做任何后处理；② 后处理后的候选块 blocks.json）；两份 OCR 图都只画自身框、不叠加参考/预测框；无 overview/zoom；图片 base64 内嵌。<br>
资源：<a href="{furl(W / 'group_prompt_v3_post_multi/predictions.json')}" target="_blank">predictions.json</a> <a href="{furl(W / 'group_prompt_v3_post_multi/comparison.json')}" target="_blank">comparison.json</a> <a href="{furl(W / 'flags.json')}" target="_blank">flags.json</a> <a href="{furl(W / 'judge/predictions.json')}" target="_blank">judge/predictions.json</a> <a href="{furl(W / 'reference_source.json')}" target="_blank">reference_source.json</a> <a href="{furl(W / 'candidates/overview.json')}" target="_blank">candidates/overview.json</a> <a href="{furl(W / 'freeze.json')}" target="_blank">freeze.json</a> ｜ 对照：<a href="{furl(PROJ / 'results/A1-24/test_t06_t20_report.html')}" target="_blank">A1-24 T06–T20 报告</a></div>
<div class="stats">
  <div class="stat"><b>{n_fix_rule + n_fix_judge} / 13</b>13 个 bad case 修复（规则通过 {n_fix_rule} + judge pass {n_fix_judge}）</div>
  <div class="stat"><b>{n_fail}</b>bad case 仍失败（{esc(failed_bad_names)}）</div>
  <div class="stat"><b>{a_new['ok']} / {a_new['refq']}</b>5 Task 合计通过（{a_new['ok']/a_new['refq']*100:.2f}%）｜A1-24 同 5 Task：{a_old['ok']}/{a_old['refq']}（{a_old['ok']/a_old['refq']*100:.2f}%）</div>
  <div class="stat"><b>{a_new['tpass']} / {a_new['tasks']}</b>Task 全题通过（{esc(tpass_names)}）｜ A1-24 同 5 Task：{a_old['tpass']}/{a_old['tasks']}</div>
  <div class="stat"><b>{a_new['rule']} / {a_new['refq']}</b>规则 0 容差通过（{a_new['rule']/a_new['refq']*100:.2f}%）｜ A1-24：{a_old['rule']}/{a_old['refq']}</div>
  <div class="stat"><b>{a_new['flag']}</b>进入 judge 的 flag（旧 {a_old['flag']}）</div>
  <div class="stat"><b>{a_new['jp']} pass / {a_new['jf']} fail</b>judge 结论</div>
</div>

<section class="case" id="table13">
  <div class="title">13 个 bad case 修复对照（A1-24 judge fail → A1-25）</div>
  <table><thead><tr><th>Case</th><th>A1-24 归因</th><th>A1-24 规则 miss/extra</th><th>A1-24 judge</th><th>A1-25 规则</th><th>A1-25 judge</th><th>结论</th><th>证据</th></tr></thead>
  <tbody>{''.join(bad_rows)}</tbody></table>
  <div class="sub">口径：规则 strict0（paired fragments，miss&gt;0 或 extra&gt;0、片数/页序不一致即 flag）→ 未过项交 deepseek-flash judge（整题参考裁图 vs 交付涂白裁图）；judge pass 记为通过。本轮 5 Task 预测题号与参考一一对应（{a_new['predq']} 题，缺失 0、多余 0）。</div>
</section>

<section class="case">
  <div class="title">逐 Task 结果（T8 / T12 / T13 / T16 / T17）</div>
  <table><thead><tr><th>Task</th><th>参考题</th><th>预测题</th><th>参考片</th><th>预测片</th><th>规则通过</th><th>flag</th><th>judge pass/fail</th><th>合计（A1-25）</th><th>A1-24 同 Task 对照</th></tr></thead>
  <tbody>{''.join(trows)}</tbody></table>
  <div class="sub">红底行 = 未全通过的 Task。本轮 5 个 Task 中 {esc(tpass_names)} 全题通过（规则+judge）；未全通过：{esc(tfail_names)}。A1-24 同 5 Task 合计 {a_old['ok']}/{a_old['refq']}（规则 {a_old['rule']} + judge pass {a_old['jp']}），Task {a_old['tpass']}/5。</div>
</section>

<section class="case" id="flagtable">
  <div class="title">A1-25 规则 flag → judge 明细（{a_new['flag']} 项：{a_new['jp']} pass / {a_new['jf']} fail；<span class="tag">bad13</span>=原 13 个 bad case，<span class="tag new">新</span>=A1-24 未 flag 的新出现项）</div>
  <table><thead><tr><th>Case</th><th>规则 flag</th><th>miss / extra</th><th>judge</th><th>category</th><th>conf</th><th>reason</th><th>证据</th></tr></thead>
  <tbody>{''.join(frows)}</tbody></table>
</section>

<section class="case">
  <div class="title">归因与结论（rev2）</div>
  <h3 class="h3">① 13 个 bad case 逐项结果</h3>
  <table><thead><tr><th>原归因（A1-24）</th><th>Case</th><th>rev2 结果</th><th>说明</th><th>证据</th></tr></thead><tbody>
  {''.join(fix_rows)}
  </tbody></table>
  <h3 class="h3">② bad case 仍失败（{n_fail} 项）</h3>
  <table><thead><tr><th>Case</th><th>规则 miss / extra</th><th>judge</th><th>原因（代码/分组证据）</th><th>证据</th></tr></thead><tbody>
  {''.join(fail_rows) if fail_rows else '<tr><td colspan="5">无</td></tr>'}
  </tbody></table>
  <div class="sub"><b>B（残余墨迹吸附）已按用户要求取消</b>：A1-25 rev2 的 <code>build_candidates_nomerge.py</code> 新增 <code>build_page_no_attach</code>（复制自 A1-11 <code>build_page</code>，删除“小残余块吸附到最近 OCR 行”分支），所有残余墨迹连通域（≥12px）成为 figure 块。实测 T8 p2：Q12 答题横线+▲ [212,1187,409,1224] 独立为 B121，VLM 把它分给 Q12（Q12 = B120+B121，预测 [147,1084,1702,1228]），Q13 = B122+B123+B124（预测 [147,1226,1702,1330]）——<b>T8-Q12 与 T8-Q13 同时 0 容差通过</b>（rev1 时 Q12 miss 1060 / Q13 extra 1060）。<br>
  <b>T17-Q14 回归说明</b>：约束条件系统由 OCR 只识别出一行（B83，LaTeX cases），另两行是残余墨迹，rev2 独立为 figure 块 B78/B85；VLM 本轮把 B78/B85 放进 ignored → 缺两行（miss 303）。这是 VLM 归类的波动（同一模型 rev1 把它分给了 Q14），不是候选块几何错误；可选修法：prompt 里提示“题干内部的残余小块不应轻易 ignored”，或把与题干行 x 重叠且紧邻的小 figure 合并进题干块后再交 VLM（属规则，需用户拍板）。</div>
  <h3 class="h3">③ 本轮相对 A1-24 新出现的 flag（{len(new_flags)} 项）</h3>
  <table><thead><tr><th>Case</th><th>规则 miss / extra</th><th>judge</th><th>原因</th><th>证据</th></tr></thead><tbody>
  {''.join(new_flag_rows) if new_flag_rows else '<tr><td colspan="5">无</td></tr>'}
  </tbody></table>
  <div class="sub">说明：rev2 候选块 {nb_tot} 块（文字 {nb_txt}、图示 {nb_fig}，旧 A1-24 同 5 Task {sum(old_cand)} 块、rev1 {954} 块）；去掉 line_merge 与残余吸附后，小 figure 块（残余墨迹）数量上升、VLM 要跟踪的 ID 更多，归类出现少量波动（T17 右侧 5px 细块去了 ignored；T16-Q7 的竖线块 rev2 回到 ignored 规则通过；T8-Q12/Q13 均正确）。相对 rev1：T8-Q12（miss 1060）、T8-Q13（extra 1060）、T16-Q7（extra 108156）不再 flag；T17-Q14 由规则通过变为 flag fail。</div>
  <h3 class="h3">④ judge 待人工终裁 / 口径说明</h3>
  <table><thead><tr><th>Case</th><th>本轮状态</th><th>说明</th><th>证据</th></tr></thead><tbody>
  <tr><td>T8-Q5-0</td><td><span class="bad">judge fail · truncation</span></td><td>A1-24 判 pass（当时左侧混入残字“答”）；本轮残字已消失，但同一预测框（y0=1451）切掉 y² 指数 2 的上沿（miss 9px），judge 判定失败。属真实 1–2px 裁边、口径不一致；若人工改判 pass，则 5 Task 合计 {a_new['ok']+1}/{a_new['refq']}、T8 19/19。</td><td><a href='#T8-Q5-0'>↓</a></td></tr>
  <tr><td>T17-Q14-0</td><td><span class="bad">judge fail · missing_element</span></td><td>VLM 分组把 Q14 约束条件两行 figure 块放进 ignored（见 ②）；若改判 pass 则 T17 22/22、5 Task 合计 {a_new['ok']+1}/{a_new['refq']}。</td><td><a href='#T17-Q14-0'>↓</a></td></tr>
  <tr><td>T13-Q5-0 / T16-Q14-0</td><td><span class="ok">judge pass</span></td><td>T13-Q5 规则只剩 1px 抗锯齿差；T16-Q14 的 extra 是图/文 union 框上方空白（已涂白）；均按 judge pass 计。</td><td><a href='#T13-Q5-0'>↓</a> <a href='#T16-Q14-0'>↓</a></td></tr>
  <tr><td>T12-Q7-0 / T12-Q8-0 / T8-Q16-0</td><td><span class="ok">judge pass</span></td><td>片数/页序不一致 flag：参考把配图/续片单独成片，预测把同页同栏的图文输出为一个大框；extra 都在被涂白的区域，交付图无可见杂质。</td><td><a href='#T12-Q7-0'>↓</a> <a href='#T12-Q8-0'>↓</a> <a href='#T8-Q16-0'>↓</a></td></tr>
  </tbody></table>
  <div class="sub">三套口径并存：程序原始分（规则 0 容差）{a_new['rule']}/{a_new['refq']}；judge 复核 {a_new['ok']}/{a_new['refq']}；人工终裁待定。</div>
</section>

<section class="case">
  <div class="title">13 个 bad case 逐卡证据（左=参考（标准）｜右=预测（交付） + 原始 OCR ① / 后处理候选块 ②）</div>
  <div class="sub">对比图：左参考、右预测；每页给两份 OCR 视图：① 原始 OCR = qwen3.5-ocr 模型直接返回的 OCR 行（无任何后处理，青绿框，标签 Lxx=行号）；② 后处理后的候选块 = A1-25 rev2 blocks.json（无 line_merge、无残余墨迹吸附；蓝=文字块、紫=图示块、灰=IGN；标签 Bxx→归属）；两份图都只画自身框，不叠加参考/预测框；块表浅绿底=本题块、浅灰底=IGN 块。</div>
</section>
{''.join(bad_cards)}

<section class="case">
  <div class="title">A1-25 其余 flag 证据（{len(other_cards)} 项）</div>
</section>
{''.join(other_cards)}

<section class="case">
  <div class="title">运行记录（T8/T12/T13/T16/T17，12 页 / 5 Task）</div>
  <table><thead><tr><th>阶段</th><th>配置</th><th>耗时 / 调用</th><th>结果</th></tr></thead>
  <tbody>
  <tr><td>OCR</td><td>复用 A1-24/test_t06_t20 的 qwen3.5-ocr 结果（未重跑）</td><td>{len(ocr_ov)} 页结果文件复制</td><td>同 A1-24（全部 finish=stop）</td></tr>
  <tr><td>候选块</td><td>A1-25 rev2/build_candidates_nomerge.py（无 line_merge；<b>无残余墨迹小块吸附</b>——build_page_no_attach 把残余墨迹全部输出为 figure 块交 VLM；其余同 A1-23）</td><td>5 Task / 12 页</td><td>{N} 块（文字 {nb_txt}，图示 {nb_fig}）；旧（A1-24）：{sum(old_cand)} 块</td></tr>
  <tr><td>VLM 分组</td><td>deepseek-flash，group_prompt_v3（A1-23/run_grouping.py，--live，prompt 未改）</td><td>{gt['calls']} 次调用，api {gt['api_seconds']:.1f}s；tokens {gt['usage']['total_tokens']:,}</td><td>{gt['predicted_questions']} 题 / {gt['predicted_fragments']} 片，0 错误，missing 0</td></tr>
  <tr><td>后处理</td><td>A1-25/postprocess_multi.py（A1-23 逻辑 + A1-25 紧贴拼接）</td><td>—</td><td>交付 {a_new['predq']} 题</td></tr>
  <tr><td>评测（规则）</td><td>A1-23/evaluate.py + A1-25/build_flags_evidence.py</td><td>—</td><td>规则通过 {a_new['rule']}/{a_new['refq']}，flag {a_new['flag']}</td></tr>
  <tr><td>VLM judge</td><td>deepseek-flash，judge_pilot_deepseek_flash（A1-22/run_judge.py，--live）</td><td>{jt['calls']} 次调用，{jt['seconds']:.1f}s；tokens {jt['usage']['total_tokens']:,}</td><td>{jt['pass_']} pass / {jt['fail_']} fail，parse_errors {jt['parse_errors']}</td></tr>
  <tr><td>冻结</td><td>scripts/A1-25/frozen/ + data/A1-25/freeze.json</td><td>{len(fz.get('files', {}))} 个文件 sha256</td><td>created_at {esc(fz.get('created_at'))}</td></tr>
  </tbody></table>
</section>
"""

    css = """*{box-sizing:border-box} body{margin:0;background:#f3f5f8;color:#1c2430;font-family:"Segoe UI","Microsoft YaHei",system-ui,sans-serif}
.wrap{max-width:1280px;margin:0 auto;padding:28px 20px 60px} h1{font-size:22px;margin:0 0 6px} .top{color:#5a6678;font-size:14px;line-height:1.7;margin-bottom:16px}
.h3{margin:16px 0 4px;font-size:15px}
.case{background:#fff;border:1px solid #dfe4ec;border-radius:14px;padding:16px 18px 18px;margin:16px 0 22px;box-shadow:0 1px 3px rgba(20,30,50,.06)}
.title{font-size:18px;font-weight:700} .sub{font-size:13.5px;color:#4a5668;margin-top:5px;line-height:1.65}
.meta{font-size:13px;font-weight:500;color:#5a6678} .meta2{font-size:12px;color:#5a6678} .back{float:right;font-size:12.5px;font-weight:400}
.stats{display:flex;flex-wrap:wrap;gap:10px;margin:12px 0}
.stat{background:#fff;border:1px solid #dfe4ec;border-radius:10px;padding:8px 14px;font-size:12.5px;color:#5a6678} .stat b{display:block;font-size:17px;color:#1c2430}
table{width:100%;border-collapse:collapse;margin-top:10px;font-size:12.5px} th,td{border:1px solid #e2e7ee;padding:6px 8px;text-align:left;vertical-align:top} th{background:#f3f6fb;color:#33415c;font-weight:600}
tr.hl td{background:#fff1f1;color:#a01d1d;font-weight:700}
tr.own td{background:#eef8f1} tr.ign td{background:#f2f4f7;color:#5a6678}
.tag{display:inline-block;font-size:11px;padding:0 5px;border-radius:4px;background:#dbe7f7;color:#1f4e9c;font-weight:600}
.tag.new{background:#fde8cf;color:#8a4b00}
.plabel{font-size:12px;font-weight:600;margin-bottom:6px;color:#33415c} .plabel.ocr{color:#1f4e9c} .plabel.raw{color:#00776a}
.cmp,.ocrrow{margin-top:12px}
.cmp img,.ocrrow img{display:block;width:100%;height:auto;border:1px solid #eef1f5;border-radius:6px}
.ok{color:#0b6b3a;font-weight:700} .bad{color:#a01d1d;font-weight:700} a{color:#1f4e9c}
code{background:#f1f4f8;padding:0 3px;border-radius:3px}"""

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(f'<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">\n<title>A1-25 · 13 bad case 快速验证报告</title>\n<style>\n{css}\n</style></head><body><div class="wrap">\n{body}</div></body></html>', encoding="utf8")
    print("wrote", OUT, round(OUT.stat().st_size / 1024, 1), "KB")
    print("new agg", a_new)
    print("old agg", a_old)
    print("bad13: fix_rule", n_fix_rule, "fix_judge", n_fix_judge, "fail", n_fail)


if __name__ == "__main__":
    main()