"""Validation 19-Task report (new clean post-process scheme).

Main page: per-task table + flag->judge table; each flag row has links ref / pred /
overview / ocr. OCR details live in separate small pages results/A1-24/ocr_val/<cid>.html.
"""
import base64
import io
import json
from pathlib import Path
from urllib.parse import quote

from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
PROJ = HERE.parents[1]
D21 = PROJ / "data/A1-21"
D23 = PROJ / "data/A1-23"
REG = D23 / "regression"
OUT = PROJ / "results/A1-24"
OCR_OUT = OUT / "ocr_val"


def file_url(p):
    return "file:///" + quote(str(Path(p).resolve()).replace("\\", "/"), safe="/:")


def load(p):
    return json.loads(Path(p).read_text(encoding="utf8"))


def b64(im, q=80, max_w=1100):
    if isinstance(im, (str, Path)):
        im = Image.open(im).convert("RGB")
    if im.width > max_w:
        im = im.resize((max_w, int(round(im.height * max_w / im.width))), Image.LANCZOS)
    buf = io.BytesIO(); im.save(buf, "JPEG", quality=q, optimize=True)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def load_font(size):
    for p in ("C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/arial.ttf"):
        if Path(p).exists():
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                pass
    return ImageFont.load_default()


def ocr_overlay(page, lines, roi, boxes, scale=1.4):
    x0, y0, x1, y1 = roi
    crop = page.crop((x0, y0, x1, y1))
    crop = crop.resize((int(crop.width * scale), int(crop.height * scale)), Image.LANCZOS)
    dr = ImageDraw.Draw(crop)
    font = load_font(15)
    for ln in lines:
        lx0, ly0, lx1, ly1 = ln["bbox_px"]
        cx, cy = (lx0 + lx1) / 2, (ly0 + ly1) / 2
        if not (x0 <= cx <= x1 and y0 <= cy <= y1):
            continue
        inside = any(b[0] <= cx <= b[2] and b[1] <= cy <= b[3] for b in boxes)
        col = (210, 40, 40) if inside else (30, 90, 200)
        rx0, ry0 = (lx0 - x0) * scale, (ly0 - y0) * scale
        rx1, ry1 = (lx1 - x0) * scale, (ly1 - y0) * scale
        w = 3 if inside else 2
        for k in range(w):
            dr.rectangle([rx0 - k, ry0 - k, rx1 + k, ry1 + k], outline=col)
        dr.text((rx0, max(0, ry0 - 19)), ln["text"].strip()[:24], fill=col, font=font)
    return crop


def ocr_rows(lines, roi):
    x0, y0, x1, y1 = roi
    rows = [ln for ln in lines if x0 <= (ln["bbox_px"][0] + ln["bbox_px"][2]) / 2 <= x1
            and y0 <= (ln["bbox_px"][1] + ln["bbox_px"][3]) / 2 <= y1]
    rows.sort(key=lambda l: (round(l["bbox_px"][1] / 8), l["bbox_px"][0]))
    return rows


def group(qs):
    out, cnt = {}, {}
    for q in qs:
        n = str(q["number"]); k = (n, cnt.get(n, 0)); cnt[n] = cnt.get(n, 0) + 1; out[k] = q
    return out


OCR_CSS = """
*{box-sizing:border-box} body{margin:0;background:#f3f5f8;color:#1c2430;font-family:"Segoe UI","Microsoft YaHei",system-ui,sans-serif}
.wrap{max-width:1100px;margin:0 auto;padding:24px 18px 50px} h1{font-size:20px;margin:0 0 6px}
.sub{font-size:13.5px;color:#4a5668;line-height:1.65;margin:5px 0} .back{font-size:13px;margin-bottom:10px;display:inline-block}
.pair{display:grid;grid-template-columns:1fr 1fr;gap:14px;margin-top:10px} @media(max-width:900px){.pair{grid-template-columns:1fr}}
.pane{background:#fff;border:1px solid #e2e7ee;border-radius:10px;padding:8px} .plabel{font-size:12px;font-weight:600;margin-bottom:6px}
.plabel.std{color:#0b6b3a} .plabel.prd{color:#a01d1d} .plabel.ocr{color:#1f4e9c}
.pane img,.ocrrow img{display:block;width:100%;height:auto;border:1px solid #eef1f5;border-radius:6px} .ocrrow{margin-top:12px;background:#fff;border:1px solid #e2e7ee;border-radius:10px;padding:8px}
table{width:100%;border-collapse:collapse;margin-top:10px;font-size:12.5px;background:#fff} th,td{border:1px solid #e2e7ee;padding:6px 8px;text-align:left;vertical-align:top} th{background:#f3f6fb;color:#33415c;font-weight:600}
tr.hl td{background:#fff1f1;color:#a01d1d;font-weight:700} a{color:#1f4e9c;text-decoration:none} a:hover{text-decoration:underline}
.ok{color:#0b6b3a;font-weight:700} .bad{color:#a01d1d;font-weight:700} .muted{color:#8893a5;font-weight:400;font-size:12px}
"""


def write_ocr_page(cid, r, f, fr, pq, rq, g, tasks_map, blk_cache, main_report):
    ti = f["task"]; num = str(f["key"][0]); occ = f["key"][1]
    pages = sorted({x["page"] for x in rq["fragments"]} | {x["page"] for x in pq["fragments"]})
    page = pages[0]
    if f.get("fragments"):
        page = max(f["fragments"], key=lambda x: x.get("miss_px", 0) + x.get("extra_px", 0)).get("page", page)
    ref_boxes = [[int(round(v)) for v in x["bbox"]] for x in rq["fragments"] if x["page"] == page]
    pred_boxes = [[int(round(v)) for v in x["bbox"]] for x in pq["fragments"] if x["page"] == page]
    ocr_file = g["ocr_dir"] / f"t{ti}_p{page}_loc.json"
    if not ocr_file.exists():
        return None
    ocr_doc = load(ocr_file)
    lines = ocr_doc["lines"]
    W, H = ocr_doc["width"], ocr_doc["height"]
    allb = ref_boxes + pred_boxes
    roi = (max(0, min(b[0] for b in allb) - 60), max(0, min(b[1] for b in allb) - 60),
           min(W, max(b[2] for b in allb) + 60), min(H, max(b[3] for b in allb) + 60))
    page_img = Image.open(g["input_dir"] / tasks_map[str(ti)][page - 1]).convert("RGB")
    ov = ocr_overlay(page_img, lines, roi, ref_boxes + pred_boxes)
    ukey = f"{g['work'].name}__{cid}"
    ov_path = OCR_OUT / f"{ukey}.jpg"
    ov.save(ov_path, quality=86)
    rows = ocr_rows(lines, roi)
    trs = []
    for ln in rows:
        x0, y0, x1, y1 = [round(v, 1) for v in ln["bbox_px"]]
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        inside = any(b[0] <= cx <= b[2] and b[1] <= cy <= b[3] for b in ref_boxes + pred_boxes)
        cls = ' class="hl"' if inside else ""
        trs.append(f"<tr{cls}><td>{ln['text']}</td><td>[{x0}, {y0}, {x1}, {y1}]</td>"
                   f"<td>{x1-x0:.1f} × {y1-y0:.1f}</td></tr>")
    extra_note = ""
    if ti == 10 and num in ("5", "6"):
        if ti not in blk_cache:
            blk_cache[ti] = load(g["cands_dir"] / f"t{ti}/blocks.json")["blocks"]
        by = {b["id"]: b for b in blk_cache[ti]}
        grp_doc = load(g["work"] / "group_prompt_v3/predictions.json")
        gq = group(next(t for t in grp_doc["tasks"] if t["task"] == ti)["grouping"]["questions"]).get((num, occ), {})
        blks = []
        for bid in gq.get("block_ids", []):
            b = by.get(bid)
            if b:
                blks.append(f"{bid}({b['kind']},{b['x0']},{b['y0']},{b['x1']},{b['y1']})")
        extra_note = ("<div class='sub'><b>图示块说明：</b>配图 B38=[2135,218,2348,434] 是图像残差检测到的图示块（非 OCR 文字行，不在 OCR 表里）；"
                      "VLM 分组把它归入 Q5（Q5 block_ids 含 B38），Q6 没有配图块。<br>"
                      f"当前分组块：Q{num} = {'; '.join(blks)}</div>")
    ed = g["work"] / "judge/evidence" / cid
    cls = "ok" if r["verdict"] == "pass" else "bad"
    html = f"""<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>OCR · {cid}</title><style>{OCR_CSS}</style></head><body><div class="wrap">
<a class="back" href="{file_url(main_report)}">← 返回验证集 19 Task 报告</a>
<h1>OCR · {cid}　<span class="{cls}">judge {r['verdict']}</span> <span class="muted">（{r['category']} / {r['confidence']}）</span></h1>
<div class="sub">规则 flag：{', '.join(f['reasons'])}；miss={fr.get('miss_px')} / extra={fr.get('extra_px')}；judge：{r['reason']}</div>
<div class="sub">OCR 证据：第 {page} 页，ROI {list(roi)}（红框 = 落在本题参考/预测框内的 OCR 行，蓝框 = 区域内其他行）。</div>
{extra_note}
<div class="pair">
  <div class="pane"><div class="plabel std">参考裁图（整题）</div><img src="{b64(ed / '1_ref.jpg')}"></div>
  <div class="pane"><div class="plabel prd">预测裁图（交付涂白图）</div><img src="{b64(ed / '2_pred.jpg')}"></div>
</div>
<div class="ocrrow">
  <div class="plabel ocr">OCR 行框（Qwen3.5-OCR）</div>
  <img src="{b64(ov)}">
  <table><thead><tr><th>OCR 文字</th><th>行框 [x0, y0, x1, y1]</th><th>尺寸</th></tr></thead><tbody>{''.join(trs)}</tbody></table>
</div>
</div></body></html>"""
    page_path = OCR_OUT / f"{ukey}.html"
    page_path.write_text(html, encoding="utf8")
    return page_path


def main():
    OCR_OUT.mkdir(parents=True, exist_ok=True)
    main_report = OUT / "validation19_report.html"
    groups = [
        dict(ds="electronic_v1", label="T01–T05", work=REG / "val_t01_t05", input_dir=D21 / "input",
             ocr_dir=D21 / "ocr_qwen35", cands_dir=D21 / "candidates_a123"),
        dict(ds="electronic_v1", label="T06–T09", work=REG / "val_t06_t09", input_dir=D21 / "input",
             ocr_dir=D21 / "ocr_qwen35", cands_dir=D21 / "candidates_a123"),
        dict(ds="electronic_v2", label="T01–T10", work=REG / "e10_v2", input_dir=D23 / "input",
             ocr_dir=D23 / "ocr_qwen35", cands_dir=D23 / "candidates"),
    ]
    task_rows, flag_rows, fail_notes = [], [], []
    tot_rule = tot_flags = tot_jp = tot_jf = tot_q = tot_pages = tot_frags = 0
    tasks_pass = 0
    for g in groups:
        ds, work = g["ds"], g["work"]
        comp = load(work / "group_prompt_v3_post_multi/comparison.json")
        flags = load(work / "flags.json")
        judge = {r["case_id"]: r for r in load(work / "judge/predictions.json")["rows"]}
        fl_by_id = {f"T{f['task']}-Q{f['key'][0]}-{f['key'][1]}": f for f in flags["flags"]}
        tasks_map = load(work / "tasks.json")
        ref = load(work / "reference_source.json")
        pred_doc = load(work / "group_prompt_v3_post_multi/predictions.json")
        src_map = {t["task"]: t.get("source_id", "") for t in ref["tasks"]}
        ref_tasks = {t["task"]: t for t in ref["tasks"]}
        pred_tasks = {t["task"]: t for t in pred_doc["tasks"]}
        blk_cache = {}
        for t in comp["tasks"]:
            ti = t["task"]
            tf = [f for f in flags["flags"] if f["task"] == ti]
            jp = sum(1 for f in tf if judge.get(f"T{ti}-Q{f['key'][0]}-{f['key'][1]}", {}).get("verdict") == "pass")
            jf = len(tf) - jp
            ok = t["reference_questions"] - len(tf) + jp
            passed = ok == t["reference_questions"]
            if passed:
                tasks_pass += 1
            tot_rule += t["reference_questions"] - len(tf)
            tot_flags += len(tf); tot_jp += jp; tot_jf += jf
            tot_q += t["reference_questions"]; tot_pages += len(tasks_map[str(ti)])
            tot_frags += t["reference_fragments"]
            st = f'<span class="ok">通过 {ok}/{t["reference_questions"]}</span>' if passed else f'<span class="bad">未通过 {ok}/{t["reference_questions"]}</span>'
            task_rows.append(
                f"<tr><td>{ds}</td><td>T{ti:02d}</td><td><code>{src_map.get(ti,'')}</code></td>"
                f"<td>{len(tasks_map[str(ti)])}</td><td>{t['reference_questions']}</td>"
                f"<td>{t['reference_fragments']} → {t['predicted_fragments']}</td>"
                f"<td>{t['reference_questions'] - len(tf)}</td><td>{len(tf)}</td>"
                f"<td>{jp} / {jf}</td><td>{st}</td></tr>")
        for cid, r in judge.items():
            f = fl_by_id[cid]
            ti = f["task"]; num = str(f["key"][0]); occ = f["key"][1]
            fr = max(f.get("fragments", []) or [{}], key=lambda x: x.get("miss_px", 0) + x.get("extra_px", 0))
            cls = "ok" if r["verdict"] == "pass" else "bad"
            ed = work / "judge/evidence" / cid
            pq = group(pred_tasks[ti]["questions"]).get((num, occ))
            rq = group(ref_tasks[ti]["questions"]).get((num, occ))
            ocr_page = write_ocr_page(cid, r, f, fr, pq, rq, g, tasks_map, blk_cache, main_report) if pq and rq else None
            ocr_link = f" · <a href='{file_url(ocr_page)}' target='_blank'><b>ocr</b></a>" if ocr_page else ""
            flag_rows.append(
                f"<tr><td>{cid}</td><td>{', '.join(f['reasons'])}</td><td>{fr.get('miss_px')} / {fr.get('extra_px')}</td>"
                f"<td><span class='{cls}'>{r['verdict']}</span></td><td>{r['category']}</td><td>{r['confidence']}</td>"
                f"<td>{r['reason']}</td><td><a href='{file_url(ed / '1_ref.jpg')}' target='_blank'>ref</a> · "
                f"<a href='{file_url(ed / '2_pred.jpg')}' target='_blank'>pred</a> · "
                f"<a href='{file_url(ed / '3_overview.jpg')}' target='_blank'>overview</a>{ocr_link}</td></tr>")
            if r["verdict"] == "fail":
                fail_notes.append((cid, r, fr, ocr_page))

    tot_ok = tot_rule + tot_jp
    links = " ".join([
        f'<a href="{file_url(PROJ / "results/summary_dev_test_sets.html")}" target="_blank">验证集/测试集汇总</a>',
        f'<a href="{file_url(REG / "val_t01_t05/flags.json")}" target="_blank">val T01-T05 flags</a>',
        f'<a href="{file_url(REG / "val_t06_t09/flags.json")}" target="_blank">val T06-T09 flags</a>',
        f'<a href="{file_url(REG / "e10_v2/flags.json")}" target="_blank">e10 flags</a>',
        f'<a href="{file_url(REG / "e10_v2/judge/predictions.json")}" target="_blank">e10 judge</a>',
        f'<a href="{file_url(REG / "val_t01_t05/judge/predictions.json")}" target="_blank">val T01-T05 judge</a>',
        f'<a href="{file_url(REG / "val_t06_t09/judge/predictions.json")}" target="_blank">val T06-T09 judge</a>',
    ])
    fail_html = ""
    if fail_notes:
        items = ""
        for cid, r, fr, op in fail_notes:
            link = f' · <a href="{file_url(op)}" target="_blank"><b>查看 OCR 结果</b></a>' if op else ""
            items += (f"<li><b>{cid}</b>：规则 flag miss={fr.get('miss_px')} / extra={fr.get('extra_px')}，"
                      f"judge <span class='bad'>{r['verdict']}</span>（{r['category']}）—— {r['reason']}{link}</li>")
        fail_html = f"""<section class="case"><div class="title">未通过项</div><ul>{items}</ul>
<div class="sub">根因：T10 Q5/Q6 的配图块 B38（正三棱台图）被 VLM 误归到 Q5，Q6 缺图。新后处理按方案只做“合并大框 + 涂白不合法内容”，不再用几何/语义规则改块归属，因此该 VLM 分组错误直接暴露为 Q5 混入配图（foreign_content）与 Q6 缺图（missing_element）。修复方向：在分组阶段修正配图归属（prompt/模型重跑），或保留“配图归属归一化”作为分组后处理步骤。</div></section>"""
    html = f"""<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>A1-24 · 验证集 19 Task 测试报告</title>
<style>
*{{box-sizing:border-box}} body{{margin:0;background:#f3f5f8;color:#1c2430;font-family:"Segoe UI","Microsoft YaHei",system-ui,sans-serif}}
.wrap{{max-width:1320px;margin:0 auto;padding:28px 20px 60px}} h1{{font-size:22px;margin:0 0 6px}} .top{{color:#5a6678;font-size:14px;line-height:1.7;margin-bottom:16px}}
.case{{background:#fff;border:1px solid #dfe4ec;border-radius:14px;padding:16px 18px 18px;margin:16px 0 22px;box-shadow:0 1px 3px rgba(20,30,50,.06)}}
.title{{font-size:18px;font-weight:700}} .sub{{font-size:13.5px;color:#4a5668;margin-top:5px;line-height:1.65}}
.stats{{display:flex;flex-wrap:wrap;gap:10px;margin:12px 0}}
.stat{{background:#fff;border:1px solid #dfe4ec;border-radius:10px;padding:8px 14px;font-size:12.5px;color:#5a6678}} .stat b{{display:block;font-size:17px;color:#1c2430}}
table{{width:100%;border-collapse:collapse;margin-top:10px;font-size:12.5px}} th,td{{border:1px solid #e2e7ee;padding:6px 8px;text-align:left;vertical-align:top}} th{{background:#f3f6fb;color:#33415c;font-weight:600}}
code{{background:#f1f4f9;border-radius:4px;padding:1px 5px;font-size:12px}}
.ok{{color:#0b6b3a;font-weight:700}} .bad{{color:#a01d1d;font-weight:700}} .links a{{margin-right:10px}}
ul{{font-size:13.5px;line-height:1.8}}
</style></head><body><div class="wrap">
<h1>验证集 19 Task · 新后处理方案测试报告（规则 0 容差 → VLM judge）</h1>
<div class="top">验证集 = electronic_v1（9 Task）+ electronic_v2（10 Task）= 19 Task / {tot_pages} 页 / {tot_q} 题 / {tot_frags} 参考片。T01–T05（electronic_v1）沿用上一轮相同代码的结果（未做任何修改，直接复用），本轮补跑 electronic_v1 T06–T09 与 electronic_v2 T01–T10。<br>
新后处理：OCR 块 → VLM 归类 → 按页/栏合并大框 → 原页绝对坐标拼接 → 只涂白不合法内容（页眉页脚/纯页码/非本题块墨迹），不做几何拆分。评测：规则 0 容差 → flag 交 deepseek-flash VLM judge（整题参考 vs 交付涂白裁图）。<br>资源：{links}</div>
<div class="stats">
  <div class="stat"><b>{tot_ok} / {tot_q}</b>题通过（规则+judge）</div>
  <div class="stat"><b>{tasks_pass} / 19</b>Task 通过</div>
  <div class="stat"><b>{tot_rule} / {tot_q}</b>规则 0 容差自动通过</div>
  <div class="stat"><b>{tot_flags}</b>进入 judge 的 flag</div>
  <div class="stat"><b>{tot_jp} pass / {tot_jf} fail</b>judge 结论</div>
</div>

<section class="case">
  <div class="title">逐 Task 结果</div>
  <table><thead><tr><th>数据集</th><th>Task</th><th>source_id</th><th>页</th><th>参考题</th><th>参考片 → 预测片</th><th>规则通过</th><th>flag</th><th>judge pass/fail</th><th>合计</th></tr></thead>
  <tbody>{''.join(task_rows)}</tbody></table>
  <div class="sub">electronic_v1 T01–T05：95/95 题、5/5 Task（规则 88，flag 7 全 pass）；electronic_v1 T06–T09：82/82 题、4/4 Task（规则 76，flag 6 全 pass）；electronic_v2 T01–T10：201/203 题、9/10 Task（规则 193，flag 10 → 8 pass / 2 fail）。</div>
</section>

<section class="case">
  <div class="title">规则 flag → judge 明细（23 题）</div>
  <div class="sub">证据列：ref / pred / overview 直接打开图片；<b>ocr</b> 打开该题 OCR 详情页（参考裁图 + 预测裁图 + OCR 行框叠加 + OCR 文字表）。</div>
  <table><thead><tr><th>Case</th><th>规则 flag</th><th>miss / extra</th><th>judge</th><th>category</th><th>conf</th><th>reason</th><th>证据</th></tr></thead>
  <tbody>{''.join(flag_rows)}</tbody></table>
</section>

{fail_html}
</div></body></html>"""
    main_report.write_text(html, encoding="utf8")
    print("wrote", main_report, round(main_report.stat().st_size / 1024, 1), "KB", "ocr pages", len(list(OCR_OUT.glob("*.html"))))


if __name__ == "__main__":
    main()
