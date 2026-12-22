"""A1-24: build HTML report for the remaining electronic_v3 test tasks (T06-T20).

Report format (unified 2026-12-19, see project/jsxst/AGENTS.md §6):
- per flag case: one merged comparison image (left = reference, right = prediction),
  no overview/zoom, plus an OCR-block (candidate blocks) overlay + block table.
Only reads existing artifacts; never re-runs prediction.
"""
import base64
import html
import io
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
PROJ = HERE.parents[1]
D24 = PROJ / "data/A1-24"
W = D24 / "test_t06_t20"
INPUT = D24 / "input"
OUT = PROJ / "results/A1-24/test_t06_t20_report.html"

KIND_COL = {"text": (30, 90, 200), "figure": (150, 70, 190)}
COL_REF = (11, 107, 58)
COL_PRED = (200, 30, 30)
COL_IGN = (125, 133, 145)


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
    """One image: left = reference (standard), right = prediction (delivered)."""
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


def summarize(comp, flags, judge, t0, t1):
    rows = []
    for t in comp["tasks"]:
        ti = t["task"]
        if not (t0 <= ti <= t1):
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


def esc(s):
    return html.escape(str(s), quote=True)


def main():
    comp_new = load(W / "group_prompt_v3_post_multi/comparison.json")
    flags_new = load(W / "flags.json")
    judge_doc = load(W / "judge/predictions.json")
    judge = {r["case_id"]: r for r in judge_doc["rows"]}
    comp_old = load(D24 / "group_prompt_v3_post_multi/comparison.json")
    flags_old = load(D24 / "flags.json")
    judge_old = {r["case_id"]: r for r in load(D24 / "judge/predictions.json")["rows"]}
    gp_tasks = {t["task"]: t for t in load(W / "group_prompt_v3/predictions.json")["tasks"]}
    tasks_map = load(D24 / "tasks.json")
    case_map = {f"T{c['task']}-Q{c['number']}-{c['occurrence']}": c for c in comp_new["cases"]}

    new_rows = summarize(comp_new, flags_new, judge, 6, 20)
    old_rows = summarize(comp_old, flags_old, judge_old, 1, 5)
    a_new, a_old = agg(new_rows), agg(old_rows)
    a_all = agg(old_rows + new_rows)

    ev_root = W / "judge/evidence"
    fl_by = {f"T{f['task']}-Q{f['key'][0]}-{f['key'][1]}": f for f in flags_new["flags"]}

    # ---------- per-task table
    trows = []
    for r in new_rows:
        ok = r["ok"] == r["refq"]
        cell = f'<span class="{"ok" if ok else "bad"}">{"通过" if ok else "未通过"} {r["ok"]}/{r["refq"]}</span>'
        tr = "hl" if not ok else ""
        trows.append(f'<tr class="{tr}"><td>T{r["task"]:02d}</td><td>{r["refq"]}</td><td>{r["predq"]}</td><td>{r["reff"]}</td><td>{r["predf"]}</td><td>{r["rule"]}</td><td>{r["flag"]}</td><td>{r["jp"]} / {r["jf"]}</td><td>{cell}</td></tr>')

    # ---------- flag -> judge table (evidence anchors to case cards)
    frows = []
    for cid, r in judge.items():
        f = fl_by[cid]
        fr = max(f.get("fragments", []) or [{}], key=lambda x: x.get("miss_px", 0) + x.get("extra_px", 0))
        cls = "ok" if r["verdict"] == "pass" else "bad"
        frows.append(
            f"<tr><td>{cid}</td><td>{esc(', '.join(f['reasons']))}</td>"
            f"<td>{fr.get('miss_px', 0)} / {fr.get('extra_px', 0)}</td>"
            f"<td><span class='{cls}'>{r['verdict']}</span></td><td>{esc(r['category'])}</td>"
            f"<td>{esc(r['confidence'])}</td><td>{esc(r['reason'])}</td>"
            f"<td><a href='#{cid}'>对比 + OCR 分块 ↓</a></td></tr>")

    # ---------- per-case evidence cards (compare image + OCR blocks)
    blocks_cache, pages_cache, cards = {}, {}, []
    for cid, r in judge.items():
        ti = int(cid.split("-")[0][1:])
        c = case_map.get(cid)
        f = fl_by[cid]
        fr = max(f.get("fragments", []) or [{}], key=lambda x: x.get("miss_px", 0) + x.get("extra_px", 0))
        if c is not None:
            ref_frags = c["reference"]["fragments"]
            pred_frags = c["prediction"]["fragments"]
        else:  # ink_diff below comparison tolerance: no comparison case -> use flag fragments
            ref_frags = [{"page": x["page"], "bbox": x["ref_bbox"]} for x in f["fragments"]]
            pred_frags = [{"page": x["page"], "bbox": x["pred_bbox"]} for x in f["fragments"]]
        cls = "ok" if r["verdict"] == "pass" else "bad"
        cmp_img = compose_compare(ev_root / cid / "1_ref.jpg", ev_root / cid / "2_pred.jpg")
        cmp_uri = b64(cmp_img, q=80, max_w=1250)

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
            key = (ti, pno)
            if key not in pages_cache:
                pages_cache[key] = Image.open(INPUT / tasks_map[str(ti)][pno - 1]).convert("RGB")
            ov, roi = block_overlay(pages_cache[key], bdoc, owner, ref_frags, pred_frags, pno)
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
                f'<div class="ocrrow"><div class="plabel ocr">OCR 分块 · 第 {pno} 页（ROI {roi}）：仅显示候选块（blocks.json）——蓝=文字块 · 紫=图示块 · 灰=IGN(页眉页脚/家具)；标签 Bxx→归属（Qn 或 IGN）</div>'
                f'<img src="{uri}">'
                f'<table><thead><tr><th>块 ID</th><th>类型</th><th>页·列</th><th>bbox [x0,y0,x1,y1]</th><th>归属</th><th>OCR 文本</th></tr></thead>'
                f'<tbody>{"".join(brs)}</tbody></table></div>')

        cards.append(
            f'<section class="case" id="{cid}">'
            f'<div class="title">{cid}　<span class="{cls}">judge {r["verdict"]}</span> '
            f'<span class="meta">· {esc(r["category"])} · {esc(r["confidence"])}</span>'
            f'<span class="back"><a href="#flagtable">↑ 回明细表</a></span></div>'
            f'<div class="sub">规则 flag：{esc(", ".join(f["reasons"]))} ｜ miss / extra：{fr.get("miss_px", 0)} / {fr.get("extra_px", 0)}<br>judge reason：{esc(r["reason"])}</div>'
            f'<div class="sub">参考片段：{esc(json.dumps(ref_frags, ensure_ascii=False))}；预测片段：{esc(json.dumps(pred_frags, ensure_ascii=False))}</div>'
            f'<div class="cmp"><div class="plabel">参考（标准） ｜ 预测（交付）</div><img src="{cmp_uri}"></div>'
            f'{"".join(ocr_html)}'
            f'</section>')

    # ---------- failure attribution
    ev_link = lambda cid: f"<a href='#{cid}'>对比 + OCR 分块 ↓</a>"
    groups = [
        ("A. 候选块构建把页边/邻栏文字并进题目块（9 项）",
         "A1-23 候选块生成（行合并 / 边距家具吸收）把同一水平带内的页边装订线文字、邻栏题干并进最近文字块；"
         "VLM 分组与后处理均按块归属工作，整块被带入交付裁图（或把邻题首行从本题块里带走）。",
         [
             ("T8-Q3-0", "多出第 4 题首行（extra 19566）：块 [63,1133,1798,1303] 同时含“准考证号/内 + 3. 等比数列题干 + 4. 尽管…地震时”"),
             ("T8-Q4-0", "缺题干首行（miss 11971）：第 4 题首行被并入 Q3 的块"),
             ("T12-Q1-0", "左侧多出装订线“考生号/订”（extra 1329）：块 [62,783,840,884] 同一块内含边距字与 1. 题干"),
             ("T12-Q3-0", "左侧多出“姓名/装”（extra 1773）：块 [62,1026,1207,1072]"),
             ("T13-Q1-0", "左侧多出竖排“考生号”（extra 1132）：选项 C 所在块被并入边距字"),
             ("T13-Q3-0", "左侧多出竖排“姓名”（extra 602）：第 2 行所在块被并入边距字"),
             ("T13-Q5-0", "多出“县(市、区)”与上一题选项 A.–D.（extra 1282）：块 [62,1394,1097,1554] 同时吞入 Q4 选项行"),
             ("T17-Q6-0", "多出邻栏第 14 题题干（extra 9034）：Q6 行尾 x=818 与邻栏 Q14 行首 x=844 间隔仅 26px，被合成同一块 [103,935,1565,1037]"),
             ("T17-Q14-0", "缺题干（miss 3054），只剩“值是______.”：Q14 题干行被并入 Q6 的块"),
         ]),
        ("B. 候选块吸附把上一题答题线并进下一题块（1 项）",
         "snap_blocks_to_ink 把 Q12 的答题横线 + ▲ 吸附到下一题（Q13）文字块顶部，预测框 y0 从 1228 上探到 1184。",
         [("T8-Q13-0", "顶部混入上一题的答题横线、▲ 与句点（extra 1060）；同一要素在 T8-Q12 里表现为 miss 1060（judge 判 pass：仅少答题线，题干文字完整）")]),
        ("C. VLM 分组把配图归到错题（2 项）",
         "候选层的图示块 B118 [930,443,1086,600] 本身正确，但 deepseek-flash 分组把它挂到 Q13（应为 Q14 的 4×4 方格图）。",
         [("T16-Q13-0", "右侧多出 4×4 方格图（extra 13077）"), ("T16-Q14-0", "参考右侧同一配图整块缺失（fragment_count_mismatch）")]),
        ("D. 交付裁图残留页边小残字（1 项）",
         "页边“须知”类竖排文字在 OCR 行归属/涂白时未被完全清除，裁图左上角保留 1 个残字与竖线。",
         [("T8-Q1-0", "左侧混入邻题/页边残字“知”及竖线（extra 838）")]),
    ]
    ghtml = []
    for title, cause, cases in groups:
        ghtml.append(f'<h3 style="margin:16px 0 4px;font-size:15px">{title}</h3><div class="sub">{esc(cause)}</div>')
        ghtml.append('<table><thead><tr><th>Case</th><th>现象 / 证据</th><th>judge reason</th><th>证据</th></tr></thead><tbody>')
        for cid, phen in cases:
            ghtml.append(f"<tr><td>{cid}</td><td>{esc(phen)}</td><td>{esc(judge[cid]['reason'])}</td><td>{ev_link(cid)}</td></tr>")
        ghtml.append("</tbody></table>")

    susp = ["T13-Q4-0", "T8-Q5-0"]
    srows = []
    for cid in susp:
        r = judge[cid]
        f = fl_by[cid]
        fr = max(f.get("fragments", []) or [{}], key=lambda x: x.get("miss_px", 0) + x.get("extra_px", 0))
        srows.append(f"<tr><td>{cid}</td><td>{fr.get('miss_px', 0)} / {fr.get('extra_px', 0)}</td><td>{esc(', '.join(f['reasons']))}</td>"
                     f"<td>{esc(r['reason'])}</td><td>{ev_link(cid)}</td></tr>")

    ocr = load(W / "ocr_qwen35/summary.json")["rows"]
    ocr_sec = sum(r["seconds"] for r in ocr)
    gtime = load(W / "group_prompt_v3/timing.json")["total"]
    jt = judge_doc["total"]

    stat_cards = f"""
  <div class="stat"><b>{a_new['ok']} / {a_new['refq']}</b>题通过（规则+judge），{a_new['ok']/a_new['refq']*100:.2f}%</div>
  <div class="stat"><b>{a_new['tpass']} / {a_new['tasks']}</b>Task 全题通过</div>
  <div class="stat"><b>{a_new['rule']} / {a_new['refq']}</b>规则 0 容差自动通过（{a_new['rule']/a_new['refq']*100:.2f}%）</div>
  <div class="stat"><b>{a_new['flag']}</b>进入 judge 的 flag</div>
  <div class="stat"><b>{a_new['jp']} pass / {a_new['jf']} fail</b>judge 结论</div>
  <div class="stat"><b>{a_all['ok']} / {a_all['refq']}</b>测试集 20 Task 合计（{a_all['ok']/a_all['refq']*100:.2f}%）</div>
  <div class="stat"><b>{a_all['tpass']} / {a_all['tasks']}</b>测试集 20 Task 全通过</div>"""

    roll = f"""
<section class="case">
  <div class="title">测试集 20 Task 合计（electronic_v3 全集：57 页 / {a_all['refq']} 题 / {a_all['reff']} 参考片）</div>
  <table><thead><tr><th>批次</th><th>Task</th><th>参考题</th><th>预测题</th><th>规则通过</th><th>flag</th><th>judge pass / fail</th><th>合计通过</th><th>Task 全通过</th></tr></thead>
  <tbody>
  <tr><td>T01–T05（前批，见 <a href="test_t01_t05_report.html" target="_blank">test_t01_t05_report.html</a>）</td><td>5</td><td>{a_old['refq']}</td><td>{a_old['predq']}</td><td>{a_old['rule']}</td><td>{a_old['flag']}</td><td>{a_old['jp']} / {a_old['jf']}</td><td><span class="ok">{a_old['ok']}/{a_old['refq']}（{a_old['ok']/a_old['refq']*100:.2f}%）</span></td><td>{a_old['tpass']}/5</td></tr>
  <tr><td>T06–T20（本次补跑）</td><td>15</td><td>{a_new['refq']}</td><td>{a_new['predq']}</td><td>{a_new['rule']}</td><td>{a_new['flag']}</td><td>{a_new['jp']} / {a_new['jf']}</td><td><span class="bad">{a_new['ok']}/{a_new['refq']}（{a_new['ok']/a_new['refq']*100:.2f}%）</span></td><td>{a_new['tpass']}/15</td></tr>
  <tr><td><b>测试集合计</b></td><td><b>20</b></td><td><b>{a_all['refq']}</b></td><td><b>{a_all['predq']}</b></td><td><b>{a_all['rule']}</b></td><td><b>{a_all['flag']}</b></td><td><b>{a_all['jp']} / {a_all['jf']}</b></td><td><b>{a_all['ok']}/{a_all['refq']}（{a_all['ok']/a_all['refq']*100:.2f}%）</b></td><td><b>{a_all['tpass']}/20</b></td></tr>
  </tbody></table>
  <div class="sub">口径：规则 strict0（miss&gt;0 或 extra&gt;0、片段数/页序不一致即 flag）→ 未过项交 deepseek-flash VLM judge（整题参考 vs 交付涂白裁图）复核；judge 判 pass 计为通过。本次 15 Task 预测题号与参考一一对应（{a_new['predq']} 题，缺失题 0、多余题 0）。</div>
</section>"""

    body = f"""<h1>electronic_v3 测试集 · T06–T20（补跑剩余 15 Task）测试报告（新后处理方案：只合并大框 + 涂白不合法内容）</h1>
<div class="top">新方案：OCR 文字块/图示块 → VLM 归类 → 按页/栏合并大框 → 按原页绝对坐标拼接 → 后处理只把不合法内容（页眉页脚/纯页码/非本题块墨迹）涂白，不做几何拆分。评测：先规则 0 容差，未过再交 deepseek-flash VLM judge（整题参考裁图 vs 交付涂白预测裁图 + 涂白后的整题标注）。本次为 electronic_v3 剩余 15 个 Task（T06–T20，36 页 / {a_new['refq']} 题）；推理阶段只读原图与题图映射，reference 仅在评测阶段打开。工作目录：data/A1-24/test_t06_t20/（与 T01–T05 的 data/A1-24/ 产物隔离）。<br>
证据约定：每个 flag 案例给「参考（标准）｜预测（交付）」合并对比图 + OCR 分块图与块表（见页面底部逐案证据卡；明细表/归因表的“对比 + OCR 分块 ↓”可直达）。<br>
资源：<a href="{furl(W / 'group_prompt_v3_post_multi/predictions.json')}" target="_blank">predictions.json</a> <a href="{furl(W / 'group_prompt_v3_post_multi/comparison.json')}" target="_blank">comparison.json</a> <a href="{furl(W / 'flags.json')}" target="_blank">flags.json</a> <a href="{furl(W / 'judge/predictions.json')}" target="_blank">judge/predictions.json</a> <a href="{furl(W / 'reference_source.json')}" target="_blank">reference_source.json</a> <a href="test_t01_t05_report.html" target="_blank">T01–T05 报告</a> <a href="dataset_report.html" target="_blank">electronic_v3 建库报告</a></div>
<div class="stats">{stat_cards}
</div>

<section class="case">
  <div class="title">逐 Task 结果（T06–T20）</div>
  <table><thead><tr><th>Task</th><th>参考题</th><th>预测题</th><th>参考片</th><th>预测片</th><th>规则通过</th><th>flag</th><th>judge pass/fail</th><th>合计</th></tr></thead>
  <tbody>{''.join(trows)}</tbody></table>
  <div class="sub">红底行 = 未全通过的 Task：T08 15/19、T12 17/19、T13 16/19、T16 17/19、T17 20/22；其余 10 个 Task 全题通过（T06、T07、T09、T10、T11、T14、T15、T18、T19、T20）。规则 flag 里有相当一部分来自“参考把同一题标成多片（续题/配图/选项单独成片）而新方案按一题一个大框输出”，这类内容完整、由 judge 判 pass（21 项 pass）；另有 2 项 pass 口径偏松，见下文“judge 待人工终裁”。</div>
</section>
{roll}

<section class="case" id="flagtable">
  <div class="title">规则 flag → judge 明细（{a_new['flag']} 项：{a_new['jp']} pass / {a_new['jf']} fail）</div>
  <table><thead><tr><th>Case</th><th>规则 flag</th><th>miss / extra</th><th>judge</th><th>category</th><th>conf</th><th>reason</th><th>证据</th></tr></thead>
  <tbody>{''.join(frows)}</tbody></table>
</section>

<section class="case">
  <div class="title">未通过 13 项归因（judge fail）</div>
  {''.join(ghtml)}
</section>

<section class="case">
  <div class="title">judge 待人工终裁（判 pass 但按 0 容差口径可疑，2 项）</div>
  <table><thead><tr><th>Case</th><th>miss / extra</th><th>规则 flag</th><th>judge reason</th><th>证据</th></tr></thead>
  <tbody>{''.join(srows)}</tbody></table>
  <div class="sub">按当前 judge 结论：{a_new['ok']}/{a_new['refq']}（{a_new['ok']/a_new['refq']*100:.2f}%）、Task {a_new['tpass']}/15。若人工终裁把这两项改判 fail（T13-Q4 整行选项 A.–D. 缺失属漏切元素；T8-Q5 左侧装订线残字“知”与 T8-Q1 判 fail 的情形同型、judge 口径不一致），则 T06–T20 为 {a_new['ok']-2}/{a_new['refq']}（{(a_new['ok']-2)/a_new['refq']*100:.2f}%）、Task 仍 {a_new['tpass']}/15；测试集 20 Task 合计 {a_all['ok']-2}/{a_all['refq']}（{(a_all['ok']-2)/a_all['refq']*100:.2f}%）、Task {a_all['tpass']}/20。三套口径不互相覆盖：程序原始分 {a_new['rule']}/{a_new['refq']}、judge 复核 {a_new['ok']}/{a_new['refq']}、人工终裁待定。</div>
  <div class="sub">对照：本次 pass 中还有 1 项轻微缺口（T8-Q12 少下方答题横线与 ▲，judge 认为题干文字完整，可接受）；T6-Q15/Q17 的大额 extra 来自参考标注漏掉题干中间一行（如 T6-Q15 第 3 行“任意一点 P…”），新方案整题大框包含该行内容，judge 判 pass 合理。</div>
</section>

<section class="case">
  <div class="title">逐案证据（{a_new['flag']} 个 flag：左=参考（标准）｜右=预测（交付） + OCR 分块）</div>
  <div class="sub">对比图：一张图内左边为参考（标准）裁图，右边为预测（交付）裁图；OCR 分块：原页相关 ROI 上只画候选块（blocks.json，不叠加参考/预测框），蓝=文字块、紫=图示块、灰=IGN（页眉页脚/家具，后处理涂白），标签 Bxx→归属（Qn 或 IGN）；块表列出 ROI 内每个候选块的归属与 OCR 文本（浅绿底=本题块，浅灰底=IGN 块）。</div>
</section>
{''.join(cards)}

<section class="case">
  <div class="title">运行记录（T06–T20，36 页 / 15 Task）</div>
  <table><thead><tr><th>阶段</th><th>配置</th><th>耗时 / 调用</th><th>结果</th></tr></thead>
  <tbody>
  <tr><td>OCR</td><td>qwen3.5-ocr（A1-23/extract_qwen35_ocr.py）</td><td>{len(ocr)} 页，{ocr_sec:.0f}s；tokens {sum(r['usage'].get('total_tokens',0) for r in ocr):,}</td><td>全部 finish=stop，无错误</td></tr>
  <tr><td>候选块</td><td>A1-23/build_candidates_snap.py（--tag candidates）</td><td>15 Task / 36 页</td><td>t6–t20 候选块 blocks.json 生成</td></tr>
  <tr><td>VLM 分组</td><td>deepseek-flash，group_prompt_v3（A1-23/run_grouping.py，--live）</td><td>{gtime['calls']} 次调用，api {gtime['api_seconds']:.1f}s；tokens {gtime['usage']['total_tokens']:,}</td><td>{gtime['predicted_questions']} 题 / {gtime['predicted_fragments']} 片，0 错误</td></tr>
  <tr><td>后处理</td><td>A1-23/postprocess_multi.py（只合并大框 + 涂白）</td><td>—</td><td>交付 {a_new['predq']} 题</td></tr>
  <tr><td>评测（规则）</td><td>A1-23/evaluate.py + A1-24/build_flags_evidence_v2.py</td><td>—</td><td>规则通过 {a_new['rule']}/{a_new['refq']}，flag {a_new['flag']}</td></tr>
  <tr><td>VLM judge</td><td>deepseek-flash，judge_pilot_deepseek_flash（A1-22/run_judge.py，--live）</td><td>{jt['calls']} 次调用，{jt['seconds']:.1f}s；tokens {jt['usage']['total_tokens']:,}</td><td>{jt['pass_']} pass / {jt['fail_']} fail，parse_errors {jt['parse_errors']}</td></tr>
  </tbody></table>
</section>
"""

    css = """*{box-sizing:border-box} body{margin:0;background:#f3f5f8;color:#1c2430;font-family:"Segoe UI","Microsoft YaHei",system-ui,sans-serif}
.wrap{max-width:1280px;margin:0 auto;padding:28px 20px 60px} h1{font-size:22px;margin:0 0 6px} .top{color:#5a6678;font-size:14px;line-height:1.7;margin-bottom:16px}
.case{background:#fff;border:1px solid #dfe4ec;border-radius:14px;padding:16px 18px 18px;margin:16px 0 22px;box-shadow:0 1px 3px rgba(20,30,50,.06)}
.title{font-size:18px;font-weight:700} .sub{font-size:13.5px;color:#4a5668;margin-top:5px;line-height:1.65}
.meta{font-size:13px;font-weight:500;color:#5a6678} .back{float:right;font-size:12.5px;font-weight:400}
.stats{display:flex;flex-wrap:wrap;gap:10px;margin:12px 0}
.stat{background:#fff;border:1px solid #dfe4ec;border-radius:10px;padding:8px 14px;font-size:12.5px;color:#5a6678} .stat b{display:block;font-size:17px;color:#1c2430}
table{width:100%;border-collapse:collapse;margin-top:10px;font-size:12.5px} th,td{border:1px solid #e2e7ee;padding:6px 8px;text-align:left;vertical-align:top} th{background:#f3f6fb;color:#33415c;font-weight:600}
tr.hl td{background:#fff1f1;color:#a01d1d;font-weight:700}
tr.own td{background:#eef8f1} tr.ign td{background:#f2f4f7;color:#5a6678}
.plabel{font-size:12px;font-weight:600;margin-bottom:6px;color:#33415c} .plabel.ocr{color:#1f4e9c}
.cmp,.ocrrow{margin-top:12px}
.cmp img,.ocrrow img{display:block;width:100%;height:auto;border:1px solid #eef1f5;border-radius:6px}
.ok{color:#0b6b3a;font-weight:700} .bad{color:#a01d1d;font-weight:700} a{color:#1f4e9c}"""

    OUT.write_text(f'<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">\n<title>A1-24 · electronic_v3 T06–T20 测试报告（新后处理方案）</title>\n<style>\n{css}\n</style></head><body><div class="wrap">\n{body}</div></body></html>', encoding="utf8")
    print("wrote", OUT, round(OUT.stat().st_size / 1024, 1), "KB")
    print("new", a_new)
    print("all", a_all)


if __name__ == "__main__":
    main()