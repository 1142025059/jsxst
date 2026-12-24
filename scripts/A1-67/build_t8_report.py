# -*- coding: utf-8 -*-
"""Build single-file HTML report: A1-67 T8 direct-block rerun vs A1-64 baseline."""
import base64, json, html
from pathlib import Path
from collections import defaultdict

P = Path(r"C:\workspace\interview\____offerGiveMe\project\jsxst")
OLD = P / "data/A1-64/test_new20"
NEW = P / "data/A1-67/t8_direct"
OUT = P / "results/A1-67/t8_direct_report"
OUT_RAW = P / "results/A1-67/raw_task87_direct_report"
OUT.mkdir(parents=True, exist_ok=True)
OUT_RAW.mkdir(parents=True, exist_ok=True)

MAPPING = json.loads((P / "data/A1-67/test_new20_to_raw_task_mapping.json").read_text(encoding="utf8"))["mapping"]
RAW_TASK = MAPPING["8"]["raw_task"]  # 87
DISPLAY_T = f"T{RAW_TASK}"


def b64(path):
    mime = "image/png" if str(path).lower().endswith(".png") else "image/jpeg"
    return f"data:{mime};base64," + base64.b64encode(Path(path).read_bytes()).decode("ascii")


def img(path, alt="", cls=""):
    return f'<img class="{cls}" src="{b64(path)}" alt="{html.escape(alt)}">'


old_flags = json.loads((OLD / "flags/flags.json").read_text(encoding="utf8"))["flags"]
new_flags = json.loads((NEW / "flags/flags.json").read_text(encoding="utf8"))["flags"]
old_summary = json.loads((OLD / "summary.json").read_text(encoding="utf8"))
new_judge = json.loads((NEW / "judge/summary.json").read_text(encoding="utf8"))

old_f = {str(f["key"][0]): f for f in old_flags if f["task"] == 8}
new_f = {str(f["key"][0]): f for f in new_flags if f["task"] == 8}
old_j = {str(r["number"]): r for r in old_summary["rows"] if r["task"] == 8}
new_j = {str(r["number"]): r for r in new_judge["rows"]}

ref = json.loads((P / "data/A1-61/base_new20/reference_source.json").read_text(encoding="utf8"))
ref_t8 = next(t for t in ref["tasks"] if t["task"] == 8)
ref_qs = {str(q["number"]): q for q in ref_t8["questions"]}

# Gather new question ids (order) from clean predictions
new_clean = json.loads((NEW / "clean/predictions.json").read_text(encoding="utf8"))
new_qs = new_clean["tasks"][0]["questions"]
qnums = [str(q["number"]) for q in new_qs]
qid_by_num = {str(q["number"]): q["id"] for q in new_qs}


def flag_text(fl):
    if not fl:
        return "—"
    parts = []
    for frag in fl.get("fragments", []):
        parts.append(f'miss {frag.get("miss_px", 0)}px · extra {frag.get("extra_px", 0)}px')
    return f'{", ".join(fl.get("reasons", []))}<br><span class="muted">{" · ".join(parts)}</span>'


def judge_cell(j, fl):
    if not fl:
        return '<span class="pill ok">直接通过（未进 judge）</span>'
    if not j:
        return '<span class="pill warn">未判</span>'
    v = j.get("verdict")
    cls = "ok" if v == "pass" else "bad"
    return f'<span class="pill {cls}">{html.escape(str(v))}</span><br><span class="muted">{html.escape(str(j.get("category","")))}</span>'


rows = []
for n in qnums:
    of, nf = old_f.get(n), new_f.get(n)
    oj, nj = old_j.get(n), new_j.get(n)
    old_strict = "fail" if of else "pass"
    new_strict = "fail" if nf else "pass"
    cl = ""
    if n == "8":
        cl = ' class="row-q8"'
    rows.append(f"<tr{cl}><td><b>Q{n}</b></td>"
                f"<td>{len(ref_qs.get(n,{}).get('fragments', []))}</td>"
                f"<td>{flag_text(of)}</td>"
                f"<td><span class='pill {'bad' if old_strict=='fail' else 'ok'}'>{old_strict}</span></td>"
                f"<td>{judge_cell(oj, of)}</td>"
                f"<td>{flag_text(nf)}</td>"
                f"<td><span class='pill {'bad' if new_strict=='fail' else 'ok'}'>{new_strict}</span></td>"
                f"<td>{judge_cell(nj, nf)}</td></tr>")

# Old/new Q8 images
old_q8_dir = OLD / "flags/judge/evidence/T8-Q8-0"
new_q8_img = NEW / "clean/crops/predicted/t8-multi-08.png"
new_q20_img = NEW / "clean/crops/predicted/t8-multi-20.png"

# New flags evidence cards
flag_cards = []
for n in sorted(new_f, key=lambda x: int(x)):
    fl = new_f[n]
    ev = NEW / "flags/judge/evidence" / f"T8-Q{n}-0"
    j = new_j.get(n, {})
    reason = html.escape(str(j.get("reason", "")))
    frag_info = "<br>".join(
        f'frag{f["fi"]}: ref {f["ref_bbox"]} · pred {f["pred_bbox"]} · miss {f["miss_px"]} · extra {f["extra_px"]}'
        for f in fl.get("fragments", []))
    flag_cards.append(f"""
    <div class="card flag-card" id="flag-Q{n}">
      <div class="flag-head"><h3>{DISPLAY_T}-Q{n}-0 · 规则 flag</h3>
      <span class="pill {'ok' if j.get('verdict')=='pass' else 'bad'}">judge {html.escape(str(j.get('verdict','')))}</span></div>
      <div class="muted">规则：{html.escape(', '.join(fl.get('reasons', [])))}　{frag_info.replace('<br>', ' ｜ ')}</div>
      <div class="reason"><b>judge reason：</b>{reason}</div>
      <div class="grid4">
        <figure><figcaption>① 标准参考（绿框=参考片段）</figcaption>{img(ev/'1_ref.jpg','参考')}</figure>
        <figure><figcaption>② 规则结果（绿=参考，红=预测，蓝像素=漏墨，橙像素=多墨）</figcaption>{img(ev/'3_overview.jpg','规则结果')}</figure>
        <figure><figcaption>③ VLM 预测交付裁图</figcaption>{img(ev/'2_pred.jpg','VLM结果')}</figure>
        <figure><figcaption>④ 漏墨/多墨锚点放大</figcaption>{img(ev/'4_zoom.jpg','放大')}</figure>
      </div>
    </div>""")

map_rows = []
for k in sorted(MAPPING, key=int):
    m = MAPPING[k]
    hi = ' class="row-q8"' if int(k) == 8 else ""
    map_rows.append(
        f"<tr{hi}><td>test_new20 Task{k}</td><td><b>raw_data Task{m['raw_task']}</b></td>"
        f"<td>{html.escape(m['raw_pdf'])}</td><td>p{m['raw_pages'][0]}–p{m['raw_pages'][1]}</td>"
        f"<td>{m['score']:.4f}</td><td class='small'>{html.escape(', '.join(m['input_files']))}</td></tr>")

html_doc = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>A1-67 raw_data Task {RAW_TASK} 去分栏直接标注块重跑汇报</title>
<style>
:root{{--bg:#f5f7fb;--card:#fff;--ink:#1f2937;--mut:#6b7280;--ac:#2563eb;--ok:#15803d;--bad:#b91c1c;--line:#e5e7eb}}
*{{box-sizing:border-box}} body{{margin:0;background:var(--bg);color:var(--ink);font:14px/1.65 -apple-system,BlinkMacSystemFont,"Segoe UI","Microsoft YaHei",sans-serif}}
.wrap{{max-width:1320px;margin:0 auto;padding:28px 22px 70px}}
h1{{font-size:26px;margin:0 0 6px}} h2{{font-size:19px;margin:30px 0 12px;padding-left:10px;border-left:4px solid var(--ac)}}
h3{{font-size:16px;margin:0}}
.sub{{color:var(--mut);margin:0 0 18px}}
.card{{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:16px 18px;box-shadow:0 1px 2px rgba(15,23,42,.04)}}
.kpis{{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin:14px 0}}
.kpi{{background:#fff;border:1px solid var(--line);border-radius:12px;padding:14px 16px}}
.kpi .label{{color:var(--mut);font-size:12px}} .kpi .num{{font-size:25px;font-weight:700;margin-top:4px}}
.kpi .delta{{font-size:12px;color:var(--ok);margin-top:2px}} .kpi.blue .num{{color:var(--ac)}}
.note{{border-left:4px solid var(--ac);background:#eff6ff;padding:12px 14px;border-radius:8px;margin:12px 0}}
.good{{border-left-color:var(--ok);background:#f0fdf4}} .warnbox{{border-left-color:#d97706;background:#fffbeb}}
table{{width:100%;border-collapse:collapse;background:#fff;border:1px solid var(--line);border-radius:10px;overflow:hidden}}
th,td{{padding:8px 9px;border-bottom:1px solid var(--line);vertical-align:top;text-align:left;font-size:13px}}
th{{background:#f8fafc;font-weight:600}} tr:last-child td{{border-bottom:0}} .row-q8{{background:#fffbeb}}
.pill{{display:inline-block;padding:1px 8px;border-radius:999px;font-size:12px;font-weight:600}}
.pill.ok{{background:#dcfce7;color:#166534}} .pill.bad{{background:#fee2e2;color:#991b1b}} .pill.warn{{background:#fef3c7;color:#92400e}}
.muted{{color:var(--mut);font-size:12px}}
.two{{display:grid;grid-template-columns:1fr 1fr;gap:14px}} .three{{display:grid;grid-template-columns:1fr 1fr 1fr;gap:12px}}
figure{{margin:0;background:#fff;border:1px solid var(--line);border-radius:10px;padding:8px;overflow:hidden}}
figure img{{width:100%;height:auto;display:block;border-radius:6px;background:#f8fafc}}
figcaption{{font-size:12px;color:var(--mut);margin-bottom:6px;font-weight:600}}
.grid4{{display:grid;grid-template-columns:1fr 1fr;gap:10px;margin-top:10px}}
.flag-card{{margin-bottom:16px}} .flag-head{{display:flex;align-items:center;justify-content:space-between;gap:10px}}
.reason{{margin:8px 0;background:#f8fafc;border:1px dashed var(--line);border-radius:8px;padding:8px 10px}}
.small{{font-size:12px;color:var(--mut)}} code{{background:#f1f5f9;padding:1px 5px;border-radius:4px;font-family:Consolas,monospace}}
@media(max-width:900px){{.kpis,.two,.three,.grid4{{grid-template-columns:1fr}}}}
</style></head><body><div class="wrap">
<h1>A1-67 · Task {RAW_TASK} 去分栏「整页 OCR 行块 + 残余墨迹块」直接标注 VLM 重跑汇报</h1>
<p class="sub">对比基线：A1-64（原始 test_new20 编号 Task 8；本报告口径统一按 raw_data 编号 = <b>Task {RAW_TASK}</b>）。<code>raw_data/Task{RAW_TASK}.pdf</code> 与 <code>data/A1-61/base_new20/tasks.json["8"]</code> 的 <code>b3-7c0b4b6681b5-p01.jpg / p02.jpg</code> 逐页匹配相似度 1.0000（映射见附录）。A1-64 中列切分失败，Task {RAW_TASK} 被切成 2 栏且左/中栏合为一块，Q8 出现大片空白/题干缺失；本实验仅去掉 <code>columns()</code> 硬切与按栏裁剪，其余 block 过滤、VLM 分组、clean、judge v2 口径与 A1-64 一致。</p>

<div class="kpis">
  <div class="kpi"><div class="label">A1-64 基线 · 严格通过</div><div class="num">17 / 22</div><div class="delta" style="color:#6b7280">5 个 strict flag</div></div>
  <div class="kpi blue"><div class="label">A1-67 去分栏 · 严格通过</div><div class="num">19 / 22</div><div class="delta">+2（Q2、Q3、Q8 转通过；新增 Q16 flag）</div></div>
  <div class="kpi"><div class="label">A1-64 基线 · judge v2（仅判 strict 未过）</div><div class="num">21 / 22</div><div class="delta" style="color:#b91c1c">Q8 fail（missing_element）</div></div>
  <div class="kpi blue"><div class="label">A1-67 去分栏 · judge v2（仅判 3 个 flag）</div><div class="num">22 / 22</div><div class="delta">3/3 flag 均 pass</div></div>
</div>

<div class="note good"><b>核心结论：{DISPLAY_T}-Q8 的 bad case 已被直接标注方案解决。</b> A1-64 中 Q8 被合成一个 <code>[91,75,1576,1628]</code> 的超大 bbox（跨左、中两栏），裁图出现大片空白，VLM 分组/clean 只保留右上配图与选项，题干整块缺失；A1-67 不再按栏硬切，整页 172 个 blocks 直接交给 VLM 分组，Q8 被空间聚类正确拆成 2 个片段：左下题干 <code>[91,1433,832,1628]</code> + 中上杯子/选项 <code>[868,75,1576,337]</code>，与参考 2 片段一致，裁图完整包含题干、4 个酒杯配图与 4 个选项。Task {RAW_TASK} 总片段数也由 24 恢复为参考的 23。</div>

<h2>1. {DISPLAY_T}-Q8：基线 Bad Case vs 去分栏重跑结果</h2>
<div class="three">
  <figure><figcaption>参考标准（完整题面，2 个片段）</figcaption>{img(old_q8_dir/'1_ref.jpg',f'{DISPLAY_T}-Q8参考')}</figure>
  <figure style="border-color:#fca5a5"><figcaption style="color:#b91c1c">A1-64 基线预测（→ judge fail：题干整块缺失）</figcaption>{img(old_q8_dir/'2_pred.jpg',f'{DISPLAY_T}-Q8旧预测')}</figure>
  <figure style="border-color:#86efac"><figcaption style="color:#166534">A1-67 去分栏预测（严格通过，judge 未进/通过）</figcaption>{img(new_q8_img,f'{DISPLAY_T}-Q8新预测')}</figure>
</div>
<p class="small">注：A1-67 Q8 的 2 个片段在交付裁图中按绝对页面坐标排序纵向拼接：中上配图/选项在前，左下题干在后并列成完整题面；清洁阶段移除了扩框带入的邻题残块 <code>B115/B116/B17</code>。</p>

<h2>2. 重跑方案与关键差异</h2>
<div class="card"><ul>
<li><b>输入候选块：</b>整页 Qwen3.5-OCR 行直接作为 text blocks（不调用 <code>columns()</code>、不做按栏 clip/分配）；整页 mask 扣除 OCR 行后的残余墨迹 CC 生成 figure blocks（仍保留 <code>split_absorb_furniture</code>、<code>snap_blocks_to_ink</code>）。Task {RAW_TASK} 共 <b>172 blocks</b>（135 text + 37 figure）。</li>
<li><b>VLM 分组：</b>整页标注图 + 无栏号块清单调用 deepseek-flash thinking，Task {RAW_TASK} 输出 <b>22 题、missing_blocks=0</b>。</li>
<li><b>片段生成：</b>去掉分栏后改为同页块空间聚类（同视觉行 / 相邻文本行 / 垂直相邻块 / 侧边残片），再做 PAD + 扩框；最终 Task {RAW_TASK} = <b>22 题 / 23 片段</b>，与参考 22 题 / 23 片段一致。Q20 的题干与下方几何图通过垂直相邻规则合并为一个片段。</li>
<li><b>其余阶段：</b>clean（按块涂白+compose）、strict 0 容差规则（INK_PX_TOL=30）、judge v2（仅判 strict flag）均复用 A1-64 实现与口径。</li>
</ul></div>

<h2>3. 逐题对比（A1-64 基线 vs A1-67 去分栏）</h2>
<table><thead><tr><th>题号</th><th>参考片数</th><th>旧 strict flag</th><th>旧严格</th><th>旧 judge v2</th><th>新 strict flag</th><th>新严格</th><th>新 judge v2</th></tr></thead>
<tbody>{''.join(rows)}</tbody></table>

<h2>4. A1-67 新产生的 3 个 strict flag（judge v2 均 pass）</h2>
<p class="small">以下 3 题严格 0 容差未过，但均属于扩框/页边带入少量残墨或噪点，judge v2 业务口径均判 pass；按 AGENTS 要求保留规则 flag 明细与证据图。</p>
{''.join(flag_cards)}

<h2>5. 差异归因与结论</h2>
<div class="card"><ul>
<li><b>{DISPLAY_T}-Q8（已解决）：</b>旧列切 <code>columns()</code> 只切出 2 栏，左栏 x818 的 5px 真实笔画导致 20px 缝未达 21.6px 门槛，左/中栏合并；新方案不依赖栏切，VLM 分组后空间聚类把左下题干与中上配图自然拆成 2 片段，严格通过（旧 fail）。</li>
<li><b>{DISPLAY_T}-Q2、Q3（严格转通过）：</b>旧列切把左栏右边界截到 x765/770，漏掉行尾答题括号约 55px；新方案使用整页 OCR 行，保留到 x829，miss 消失。</li>
<li><b>{DISPLAY_T}-Q1（仍 flag，judge pass）：</b>规则仍有 miss 60px（左栏行首/括号附近），但从 115px 降低；judge v2 判题干/选项完整。</li>
<li><b>{DISPLAY_T}-Q11（仍 flag，judge pass）：</b>extra 1px 噪点，沿用旧结论 pass。</li>
<li><b>{DISPLAY_T}-Q16（新增 flag，judge pass）：</b>扩框后顶部带入少量邻题/页眉残墨 extra 51px，未影响本题题干/选项完整性，judge v2 pass。</li>
<li><b>指标变化：</b>严格通过 17/22 → 19/22；judge v2 21/22 → 22/22；bad case Q8 从 fail 变为严格+业务双通过。</li>
</ul></div>

<h2>6. 附录：test_new20 ↔ raw_data Task 全量映射（已落盘复用）</h2>
<p class="small">已有结果不重跑；后续汇报统一按 raw_data 的 Task 编号。映射文件：<code>data/A1-67/test_new20_to_raw_task_mapping.json</code>（由 <code>scripts/A1-67/map_test20_to_raw.py</code> 生成）。逐页 OCR/缩略图暗墨匹配分均为 1.0000（T2 与 raw Task4 内容相近得分 0.9804，但 raw Task81 精确匹配），全部为一对一顺序映射：test Task k → raw Task k+79。</p>
<table><thead><tr><th>原 test_new20 编号</th><th>统一后的 raw_data 编号</th><th>raw PDF</th><th>匹配页</th><th>匹配分</th><th>输入文件</th></tr></thead>
<tbody>{''.join(map_rows)}</tbody></table>

<p class="small" style="margin-top:20px">产物：<code>data/A1-67/candidates/t8/blocks.json</code> · <code>data/A1-67/t8_direct/group_think/predictions.json</code> · <code>data/A1-67/t8_direct/clean/predictions.json</code> · <code>data/A1-67/t8_direct/flags/flags.json</code> · <code>data/A1-67/t8_direct/judge/summary.json</code> · <code>data/A1-67/test_new20_to_raw_task_mapping.json</code></p>
</div></body></html>"""

(OUT / "index_single.html").write_text(html_doc, encoding="utf8")
(OUT / "index.html").write_text(html_doc, encoding="utf8")
(OUT_RAW / "index_single.html").write_text(html_doc, encoding="utf8")
(OUT_RAW / "index.html").write_text(html_doc, encoding="utf8")
print("written", OUT_RAW / "index_single.html", "and", OUT / "index_single.html", len(html_doc))