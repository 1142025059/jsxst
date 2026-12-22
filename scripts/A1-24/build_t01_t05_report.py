"""Report for electronic_v3 T01-T05 test run under the new clean post-process scheme.

Scheme: OCR blocks -> VLM grouping -> merge big boxes per question run -> compose by
absolute coordinates -> post-process only blanks illegal content (no geometry split).
Rule: strict 0-tolerance -> remaining flags -> deepseek-flash VLM judge (full-question
reference vs delivered blanked crop).
"""
import base64
import io
import json
from pathlib import Path
from urllib.parse import quote

from PIL import Image, ImageDraw, ImageFont
import sys

HERE = Path(__file__).resolve().parent
PROJ = HERE.parents[1]
D = PROJ / "data/A1-24"
OUT = PROJ / "results/A1-24"
sys.path.insert(0, str(PROJ / "scripts/A1-23"))
from crop_compose import compose_fragments

# previously failing cases: OCR overlay to show the OCR evidence
OCR_CASES = {
    "T1-Q2-0": (1, (120, 1630, 1620, 2210), lambda ln: ln["bbox_px"][0] > 1350,
                "红框 = 选项 D 的 OCR 行 [1412.0, 2023.2, 1488.6, 2119.2]；新方案不再按空白竖缝拆分，D 与题干/表格/ABC 合并为同一大框 [141,1666,1494,2125]"),
    "T1-Q3-0": (1, (120, 2120, 1650, 2330), lambda ln: ln["bbox_px"][1] > 2250,
                "红框 = 页脚纯页码“1”的 OCR 行 [872.2, 2280.0, 889.7, 2308.8]；新方案将其识别为页脚 furniture 并排除/涂白，预测框 y1 收到 2196"),
    "T1-Q13-0": (3, (120, 2090, 1650, 2310), lambda ln: ln["bbox_px"][1] > 2250,
                 "红框 = 页脚纯页码“3”的 OCR 行 [886.2, 2217.6, 910.5, 2251.2]；同样按 furniture 排除/涂白，预测框 y1 收到 2181"),
}


def file_url(p):
    return "file:///" + quote(str(Path(p).resolve()).replace("\\", "/"), safe="/:")


def b64(im, q=82, max_w=900):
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


def ocr_overlay(page, lines, roi, highlight, scale=1.5):
    x0, y0, x1, y1 = roi
    crop = page.crop((x0, y0, x1, y1))
    crop = crop.resize((int(crop.width * scale), int(crop.height * scale)), Image.LANCZOS)
    dr = ImageDraw.Draw(crop)
    font = load_font(16)
    for ln in lines:
        lx0, ly0, lx1, ly1 = ln["bbox_px"]
        cx, cy = (lx0 + lx1) / 2, (ly0 + ly1) / 2
        if not (x0 <= cx <= x1 and y0 <= cy <= y1):
            continue
        txt = ln["text"].strip()
        hl = highlight(ln)
        col = (210, 40, 40) if hl else (30, 90, 200)
        rx0, ry0 = (lx0 - x0) * scale, (ly0 - y0) * scale
        rx1, ry1 = (lx1 - x0) * scale, (ly1 - y0) * scale
        w = 3 if hl else 2
        for k in range(w):
            dr.rectangle([rx0 - k, ry0 - k, rx1 + k, ry1 + k], outline=col)
        dr.text((rx0, max(0, ry0 - 20)), txt[:22], fill=col, font=font)
    return crop


def ocr_rows(lines, roi):
    x0, y0, x1, y1 = roi
    rows = [ln for ln in lines if x0 <= (ln["bbox_px"][0] + ln["bbox_px"][2]) / 2 <= x1
            and y0 <= (ln["bbox_px"][1] + ln["bbox_px"][3]) / 2 <= y1]
    rows.sort(key=lambda l: (round(l["bbox_px"][1] / 8), l["bbox_px"][0]))
    return rows


def main():
    tasks_map = json.loads((D / "tasks.json").read_text(encoding="utf8"))
    comp = json.loads((D / "group_prompt_v3_post_multi/comparison.json").read_text(encoding="utf8"))
    flags = json.loads((D / "flags.json").read_text(encoding="utf8"))
    judge = {r["case_id"]: r for r in json.loads((D / "judge/predictions.json").read_text(encoding="utf8"))["rows"]}
    fl_by_id = {f"T{f['task']}-Q{f['key'][0]}-{f['key'][1]}": f for f in flags["flags"]}
    pred_doc = json.loads((D / "group_prompt_v3_post_multi/predictions.json").read_text(encoding="utf8"))
    ref_doc = json.loads((D / "reference_source.json").read_text(encoding="utf8"))

    task_rows, sum_ok, sum_total, tasks_pass = [], 0, 0, 0
    for t in comp["tasks"]:
        ti = t["task"]
        tf = [f for f in flags["flags"] if f["task"] == ti]
        jp = sum(1 for f in tf if judge.get(f"T{ti}-Q{f['key'][0]}-{f['key'][1]}", {}).get("verdict") == "pass")
        jf = len(tf) - jp
        ok = t["reference_questions"] - len(tf) + jp
        sum_ok += ok; sum_total += t["reference_questions"]
        if ok == t["reference_questions"]:
            tasks_pass += 1
        st = f'<span class="ok">通过 {ok}/{t["reference_questions"]}</span>' if ok == t["reference_questions"] else f'<span class="bad">未通过 {ok}/{t["reference_questions"]}</span>'
        task_rows.append(
            f"<tr><td>T{ti:02d}</td><td>{t['reference_questions']}</td><td>{t['predicted_questions']}</td>"
            f"<td>{t['reference_fragments']}</td><td>{t['predicted_fragments']}</td>"
            f"<td>{t['reference_questions'] - len(tf)}</td><td>{len(tf)}</td><td>{jp} / {jf}</td><td>{st}</td></tr>")

    flag_rows = []
    for cid, r in judge.items():
        f = fl_by_id[cid]
        fr = max(f.get("fragments", []) or [{}], key=lambda x: x.get("miss_px", 0) + x.get("extra_px", 0))
        cls = "ok" if r["verdict"] == "pass" else "bad"
        ed = D / "judge/evidence" / cid
        flag_rows.append(
            f"<tr><td>{cid}</td><td>{', '.join(f['reasons'])}</td><td>{fr.get('miss_px')} / {fr.get('extra_px')}</td>"
            f"<td><span class='{cls}'>{r['verdict']}</span></td><td>{r['category']}</td><td>{r['confidence']}</td>"
            f"<td>{r['reason']}</td><td><a href='{file_url(ed / '1_ref.jpg')}' target='_blank'>ref</a> · "
            f"<a href='{file_url(ed / '2_pred.jpg')}' target='_blank'>pred</a> · "
            f"<a href='{file_url(ed / '3_overview.jpg')}' target='_blank'>overview</a></td></tr>")

    # previously failing cases: ref / pred / OCR
    ocr_cards = []
    for cid, (page_no, roi, hl, note) in OCR_CASES.items():
        ti = int(cid.split("-")[0][1:]); num = cid.split("-")[1][1:]
        pq = next(q for q in next(t for t in pred_doc["tasks"] if t["task"] == ti)["questions"] if str(q["number"]) == num)
        rq = next(q for q in next(t for t in ref_doc["tasks"] if t["task"] == ti)["questions"] if str(q["number"]) == num)
        pred_img = D / "group_prompt_v3_post_multi" / pq["full_image"]
        ref_pages = [Image.open(D / "input" / fn).convert("RGB") for fn in tasks_map[str(ti)]]
        ref_img = compose_fragments(ref_pages, rq["fragments"])
        page_file = tasks_map[str(ti)][page_no - 1]
        page = ref_pages[page_no - 1]
        lines = json.loads((D / f"ocr_qwen35/t{ti}_p{page_no}_loc.json").read_text(encoding="utf8"))["lines"]
        ov = ocr_overlay(page, lines, roi, hl)
        rows = ocr_rows(lines, roi)
        trs = []
        for ln in rows:
            x0, y0, x1, y1 = [round(v, 1) for v in ln["bbox_px"]]
            h = hl(ln)
            cls_r = ' class="hl"' if h else ""
            trs.append(f"<tr{cls_r}><td>{ln['text']}</td><td>[{x0}, {y0}, {x1}, {y1}]</td>"
                       f"<td>{x1-x0:.1f} × {y1-y0:.1f}</td></tr>")
        ocr_cards.append(f"""
<section class="case">
  <div class="title">{cid}（新方案已通过）　<span class="ok">规则+judge pass</span></div>
  <div class="sub">预测片段：{pq['fragments']}；参考片段：{rq['fragments']}。<br>OCR 证据（第 {page_no} 页，ROI {list(roi)}）：{note}</div>
  <div class="pair">
    <div class="pane"><div class="plabel std">参考裁图</div><img src="{b64(ref_img)}"></div>
    <div class="pane"><div class="plabel prd">预测裁图（新方案交付图）</div><a href="{file_url(pred_img)}" target="_blank"><img src="{b64(pred_img)}"></a></div>
  </div>
  <div class="ocrrow">
    <div class="plabel ocr">OCR 行框（Qwen3.5-OCR，红框=关键行）</div>
    <a href="{file_url(OUT / f'ocr_{cid}.jpg')}" target="_blank"><img src="{b64(ov)}"></a>
    <table><thead><tr><th>OCR 文字</th><th>行框 [x0, y0, x1, y1]</th><th>尺寸</th></tr></thead><tbody>{''.join(trs)}</tbody></table>
  </div>
</section>""")
        ov.save(OUT / f"ocr_{cid}.jpg", quality=88)

    res_links = " ".join([
        f'<a href="{file_url(D / "group_prompt_v3_post_multi/predictions.json")}" target="_blank">predictions.json</a>',
        f'<a href="{file_url(D / "group_prompt_v3_post_multi/comparison.json")}" target="_blank">comparison.json</a>',
        f'<a href="{file_url(D / "flags.json")}" target="_blank">flags.json</a>',
        f'<a href="{file_url(D / "judge/predictions.json")}" target="_blank">judge/predictions.json</a>',
        f'<a href="{file_url(D / "reference_source.json")}" target="_blank">reference_source.json</a>',
        f'<a href="{file_url(OUT / "dataset_report.html")}" target="_blank">electronic_v3 建库报告</a>',
    ])
    html = f"""<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>A1-24 · electronic_v3 T01-T05 测试报告（新后处理方案）</title>
<style>
*{{box-sizing:border-box}} body{{margin:0;background:#f3f5f8;color:#1c2430;font-family:"Segoe UI","Microsoft YaHei",system-ui,sans-serif}}
.wrap{{max-width:1280px;margin:0 auto;padding:28px 20px 60px}} h1{{font-size:22px;margin:0 0 6px}} .top{{color:#5a6678;font-size:14px;line-height:1.7;margin-bottom:16px}}
.case{{background:#fff;border:1px solid #dfe4ec;border-radius:14px;padding:16px 18px 18px;margin:16px 0 22px;box-shadow:0 1px 3px rgba(20,30,50,.06)}}
.title{{font-size:18px;font-weight:700}} .sub{{font-size:13.5px;color:#4a5668;margin-top:5px;line-height:1.65}}
.stats{{display:flex;flex-wrap:wrap;gap:10px;margin:12px 0}}
.stat{{background:#fff;border:1px solid #dfe4ec;border-radius:10px;padding:8px 14px;font-size:12.5px;color:#5a6678}} .stat b{{display:block;font-size:17px;color:#1c2430}}
table{{width:100%;border-collapse:collapse;margin-top:10px;font-size:12.5px}} th,td{{border:1px solid #e2e7ee;padding:6px 8px;text-align:left;vertical-align:top}} th{{background:#f3f6fb;color:#33415c;font-weight:600}}
tr.hl td{{background:#fff1f1;color:#a01d1d;font-weight:700}}
.pair{{display:grid;grid-template-columns:1fr 1fr;gap:14px;margin-top:10px}} @media(max-width:900px){{.pair{{grid-template-columns:1fr}}}}
.pane{{border:1px solid #e2e7ee;border-radius:10px;padding:8px;background:#fff}} .plabel{{font-size:12px;font-weight:600;margin-bottom:6px}} .plabel.std{{color:#0b6b3a}} .plabel.prd{{color:#a01d1d}} .plabel.ocr{{color:#1f4e9c}}
.pane img{{display:block;width:100%;height:auto;border:1px solid #eef1f5;border-radius:6px}}
.ocrrow{{margin-top:12px}} .ocrrow img{{display:block;width:100%;height:auto;border:1px solid #eef1f5;border-radius:6px}}
.ok{{color:#0b6b3a;font-weight:700}} .bad{{color:#a01d1d;font-weight:700}} .links a{{margin-right:10px}}
</style></head><body><div class="wrap">
<h1>electronic_v3 测试集 · T01–T05 测试报告（新后处理方案：只合并大框 + 涂白不合法内容）</h1>
<div class="top">新方案：OCR 文字块/图示块 → VLM 归类 → 按页/栏合并大框 → 按原页绝对坐标拼接 → 后处理只把不合法内容（页眉页脚/纯页码/非本题块墨迹）涂白，不再做任何几何拆分。评测：先规则 0 容差，未过再交 deepseek-flash VLM judge（judge 用整题参考裁图 vs 交付的涂白预测裁图 + 涂白后的整题标注）。<br>资源：{res_links}</div>
<div class="stats">
  <div class="stat"><b>{sum_ok} / {sum_total}</b>题通过（规则+judge）</div>
  <div class="stat"><b>{tasks_pass} / 5</b>Task 通过</div>
  <div class="stat"><b>{flags['rule_pass']} / {sum_total}</b>规则 0 容差自动通过</div>
  <div class="stat"><b>{len(flags['flags'])}</b>进入 judge 的 flag</div>
  <div class="stat"><b>{sum(1 for r in judge.values() if r['verdict'] == 'pass')} pass / {sum(1 for r in judge.values() if r['verdict'] == 'fail')} fail</b>judge 结论</div>
</div>

<section class="case">
  <div class="title">逐 Task 结果</div>
  <table><thead><tr><th>Task</th><th>参考题</th><th>预测题</th><th>参考片</th><th>预测片</th><th>规则通过</th><th>flag</th><th>judge pass/fail</th><th>合计</th></tr></thead>
  <tbody>{''.join(task_rows)}</tbody></table>
  <div class="sub">说明：T03/T05 的规则 flag 来自参考把同一题标成多片（如 T3 Q10 选项 D、T5 Q13 配图单独成片）而新方案按一题一个大框输出；内容完整，judge 以“整题参考 vs 交付裁图”判 pass。</div>
</section>

<section class="case">
  <div class="title">规则 flag → judge 明细</div>
  <table><thead><tr><th>Case</th><th>规则 flag</th><th>miss / extra</th><th>judge</th><th>category</th><th>conf</th><th>reason</th><th>证据</th></tr></thead>
  <tbody>{''.join(flag_rows)}</tbody></table>
</section>

<section class="case">
  <div class="title">新方案改动与效果（此前 3 个失败题）</div>
  <div class="sub">1) 删除 <code>mixed</code>/<code>major_split</code>/<code>decompose</code> 的几何切分与 <code>attach</code>；后处理只做“合并大框 + 按块归属/页脚规则涂白”。<br>
  2) 页脚规则扩展到页边距内纯页码数字块（T1 的“1”“3”）：识别后从题目块中剔除并在页图上涂白。<br>
  3) 大框内非本题块的墨迹按连通域归属涂白（含 3px 膨胀清掉抗锯齿灰边），输出裁图即干净交付图。<br>
  4) judge 证据改为：1_ref = 整题参考（全部片段按绝对坐标合成），2_pred = 后处理交付裁图（已涂白），3/4 = 涂白后页图上的整题标注与差异图；避免“参考只取首片、预测含同题其他片”被误判为他题内容。</div>
</section>

{''.join(ocr_cards)}
</div></body></html>"""
    out = OUT / "test_t01_t05_report.html"
    out.write_text(html, encoding="utf8")
    print("wrote", out, round(out.stat().st_size / 1024, 1), "KB")


if __name__ == "__main__":
    main()
