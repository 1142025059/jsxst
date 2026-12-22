"""Build self-contained A1-04 result page from persisted first-run data."""
import base64
import html
import io
import json
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
PROJ = HERE.parents[1]
DATA = PROJ / "data/A1-04"
OUT = PROJ / "results/A1-04"


def esc(s):
    return html.escape(str(s), quote=True)


def b64(im, max_w=600, q=66):
    im = im.convert("RGB")
    if im.width > max_w:
        im = im.resize((max_w, round(im.height * max_w / im.width)), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=q, optimize=True)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def thumb(base, rel, max_w=480, q=62):
    return b64(Image.open(base / rel), max_w, q)


def overlay_b64(path, gold_qs, pred_qs, bad_keys, max_w=1100):
    im = Image.open(path).convert("RGB")
    scale = max_w / im.width
    im = im.resize((max_w, round(im.height * scale)), Image.LANCZOS)
    d = ImageDraw.Draw(im)

    def sc(box):
        return tuple(round(v * scale) for v in box)

    for q in gold_qs:
        for f in q["fragments"]:
            x0, y0, x1, y1 = sc(f["bbox"])
            d.rectangle((x0, y0, x1, y1), outline=(40, 100, 235), width=2)
    for q in pred_qs:
        key = (str(q["number"]), 0)
        col = (205, 38, 38) if key in bad_keys else (20, 140, 70)
        for f in q["fragments"]:
            x0, y0, x1, y1 = sc(f["bbox"])
            d.rectangle((x0, y0, x1, y1), outline=col, width=3)
            d.text((x0 + 3, max(0, y0 - 12)), str(q["number"]), fill=col)
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=58, optimize=True)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def grouped(items):
    out, counts, order = {}, defaultdict(int), []
    for q in items:
        label = str(q["number"])
        key = (label, counts[label])
        counts[label] += 1
        out[key] = q
        order.append(key)
    return out, order


CSS = r"""
:root{--bg:#f3f4f7;--card:#fff;--ink:#1b1f27;--muted:#667085;--line:#e4e7ec;--blue:#245bdb;--blue-soft:#eef3ff;--blue-line:#bcd0ff;--green:#137a3d;--green-soft:#eaf8ef;--green-line:#bfe6cd;--red:#c02626;--red-soft:#fdeeee;--red-line:#f3c2c2;--amber:#a55a06;--amber-soft:#fff6e5;--amber-line:#f2d49b;--mono:"Cascadia Code","JetBrains Mono",Consolas,"Courier New",monospace}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.65 "PingFang SC","Microsoft YaHei","Segoe UI",system-ui,sans-serif}
.wrap{max-width:1240px;margin:0 auto;padding:28px 22px 64px}
header h1{margin:0;font-size:25px}
header p{margin:9px 0 0;color:#475467;font-size:13.5px;max-width:1080px}
code{font-family:var(--mono);font-size:.92em;background:#f1f3f7;border:1px solid var(--line);padding:1px 5px;border-radius:5px}
.stats{display:grid;grid-template-columns:repeat(6,minmax(0,1fr));gap:10px;margin-top:16px}
.stat{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:12px 13px}
.stat .v{font-size:22px;font-weight:750;line-height:1.25}
.stat .l{font-size:12px;color:var(--muted)}
.stat .s{font-size:11px;color:#98a2b3;margin-top:3px;line-height:1.45}
.stat.ok .v{color:var(--green)}.stat.info .v{color:var(--blue)}.stat.bad .v{color:var(--red)}.stat.warn .v{color:var(--amber)}
section{margin-top:28px}
.sec-head{display:flex;align-items:baseline;gap:10px;margin-bottom:9px}
.sec-no{font:600 12px/1.3 var(--mono);color:var(--blue);background:var(--blue-soft);border:1px solid var(--blue-line);padding:4px 8px;border-radius:7px}
.sec-head h2{font-size:19px;margin:0}
.sec-desc{color:var(--muted);font-size:13px;margin:0 0 12px}
.card{background:var(--card);border:1px solid var(--line);border-radius:16px;padding:16px 18px}
table{width:100%;border-collapse:collapse;font-size:13px}
th,td{padding:8px 9px;border-bottom:1px solid var(--line);text-align:left;vertical-align:top}
th{font-weight:650;color:#475467;background:#fbfcfe;font-size:12px}
td.num,th.num{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}
tr.total{background:#fbfcfe;font-weight:650}
.ok-text{color:var(--green);font-weight:650}.bad-text{color:var(--red);font-weight:650}.mut{color:var(--muted)}
.mono{font-family:var(--mono);font-size:12px}
.badge{display:inline-block;font-size:11.5px;border-radius:999px;padding:2px 8px;border:1px solid;margin:0 4px 3px 0;white-space:nowrap}
.case-table td:nth-child(1),.case-table td:nth-child(3),.case-table td:nth-child(4){white-space:nowrap}
.b-ok{color:var(--green);background:var(--green-soft);border-color:var(--green-line)}
.b-bad{color:var(--red);background:var(--red-soft);border-color:var(--red-line)}
.b-warn{color:var(--amber);background:var(--amber-soft);border-color:var(--amber-line)}
.b-info{color:var(--blue);background:var(--blue-soft);border-color:var(--blue-line)}
.ba{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px}
.pane{border:1px solid var(--line);border-radius:10px;padding:9px;background:#fbfcfe}
.pane.before{border-color:var(--red-line);background:#fffafa}
.pane.after{border-color:var(--green-line);background:#f7fcf9}
.pane .ph{font-size:12px;font-weight:650;margin-bottom:6px;display:flex;justify-content:space-between}
.pane .cap{font-size:11.5px;color:var(--muted);margin:6px 0 3px}
.pane img{max-width:100%;display:block;border:1px solid var(--line);border-radius:6px;background:#fff}
.empty{font-size:12.5px;color:var(--muted);border:1px dashed var(--line);border-radius:8px;padding:14px;text-align:center;background:#fff}
.fixcard{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:14px 16px;margin-top:12px}
.fixcard h3{font-size:14.5px;margin:0 0 4px}
.fixcard p{margin:0 0 8px;font-size:12.8px;color:#344054;line-height:1.7}
details.block{margin-top:10px;background:var(--card);border:1px solid var(--line);border-radius:12px;padding:10px 14px}
details.block>summary{cursor:pointer;font-weight:650;font-size:14px}
details.block .grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:10px;margin-top:10px}
.qitem{border:1px solid var(--line);border-radius:9px;padding:8px 10px;background:#fff;font-size:12px;color:#475467}
.qitem.bad{border-color:var(--red-line);background:#fffafa}
.qitem b{color:var(--ink);font-size:13px}
.qitem .imgs{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:6px;margin-top:5px}
.qitem .imgs figure{margin:0}
.qitem .imgs figcaption{font-size:10.5px;color:#98a2b3;margin-bottom:2px}
.qitem img{width:100%;height:auto;display:block;border:1px solid var(--line);border-radius:5px}
.pageimg{display:block;max-width:100%;border:1px solid var(--line);border-radius:8px;margin-top:8px}
.legend{font-size:12px;color:var(--muted);margin:4px 0 8px}
.legend span{display:inline-block;margin-right:14px}
.dot{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:4px;vertical-align:middle}
.foot{margin-top:24px;font-size:12px;color:var(--muted);line-height:1.8}
.kv{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:6px 24px;font-size:12.8px}
ul.plain{margin:8px 0 0;padding-left:20px;font-size:13px;line-height:1.85;color:#344054}
@media(max-width:1000px){.stats{grid-template-columns:repeat(3,minmax(0,1fr))}.ba{grid-template-columns:1fr}details.block .grid{grid-template-columns:1fr}}
"""

pred = json.loads((DATA / "predictions.json").read_text(encoding="utf8"))["tasks"]
ref = json.loads((DATA / "reference.json").read_text(encoding="utf8"))["tasks"]
cmp = json.loads((DATA / "comparison.json").read_text(encoding="utf8"))
cold = json.loads((DATA / "timing_cold.json").read_text(encoding="utf8"))
warm = json.loads((DATA / "timing_warm.json").read_text(encoding="utf8"))
freeze = json.loads((DATA / "freeze.json").read_text(encoding="utf8"))
analysis = json.loads((DATA / "case_analysis.json").read_text(encoding="utf8"))
manifest = json.loads((DATA.parents[2].joinpath("interview/a1_ocr/local/clean_math_v1/test/manifest.json") if False else Path(r"C:/workspace/interview/____offerGiveMe/interview/a1_ocr/local/clean_math_v1/test/manifest.json")).read_text(encoding="utf8"))

t = cmp["total"]
warm_by_task = {x["task"]: x for x in warm["tasks"]}
cold_by_task = {x["task"]: x for x in cold["tasks"]}
cases = cmp["cases"]
alg_sub = [c for c in cases if c["category"] == "algorithm_error" and analysis[c["case_id"]]["severity"] == "substantive"]
alg_non = [c for c in cases if c["category"] == "algorithm_error" and analysis[c["case_id"]]["severity"] == "non_substantive"]
ann = [c for c in cases if c["category"] == "annotation_error"]
inf_total = sum(x["inference_seconds"] for x in cold["tasks"])
hit_cold = sum(x["cache_hit_seconds"] for x in cold["tasks"])
nonocr_cold = sum(x["non_ocr_seconds"] for x in cold["tasks"])
warm_total = warm["total_seconds"]
manual_ok = t["ok_questions"] + len(alg_non) + len(ann)

TASK_LABEL = {
    1: "b2 卷 · 4 页单栏 · 19 题",
    2: "b3 卷 · 4 页单栏 · 19 题（含图文拆片题）",
    3: "gk2004 卷 A · 2 页横版 · 22 题（含跨栏题）",
    4: "gk2004 卷 B · 2 页横版 · 22 题",
}

parts = []
parts.append('<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">')
parts.append("<title>A1-04 · OCR+规则切题独立测试集验收（clean_math_v1/test）</title>")
parts.append(f"<style>{CSS}</style></head><body><div class=\"wrap\">")
parts.append("<header><h1>A1-04 · OCR + 规则切题 v4 独立测试集验收</h1>")
parts.append(
    "<p>测试集 <b>clean_math_v1/test</b>（4 份试卷 / 12 页，独立于 dev），一份试卷一个 Task；"
    "推理只读取原始页面图片，<b>未读取任何标注</b>；算法为 A1-03 v4 的字节级冻结副本"
    f"（SHA-256 <code>{esc(freeze['script_sha256'])}</code>），测试过程中未修改任何算法/参数。"
    "评估沿用 A1-03 结构匹配 + 墨迹内容比对口径。首次冷启动结果已持久化，另做暖缓存复跑对照。</p>"
)
parts.append('<div class="stats">')
stats = [
    ("info", "4 Task / 12 页", "独立测试集规模", "4 份试卷，每卷 1 Task"),
    ("info", f"{t['reference_questions']} / {t['reference_fragments']}", "实际题目 / 实际分片", f"预测 {t['predicted_questions']} 题 / {t['predicted_fragments']} 片"),
    ("ok", f"{t['ok_questions']}/{t['reference_questions']}", f"严格整题通过 {t['ref_ok_rate']*100:.2f}%", f"沿用 A1-03 口径（墨迹≤30px）"),
    ("warn", f"{len(cases)} 行", "Bad Case", f"算法错误 {len(cases)-len(ann)}（实质 {len(alg_sub)} / 非实质 {len(alg_non)}）· 标注问题 {len(ann)}"),
    ("ok", f"{manual_ok}/{t['reference_questions']}（{manual_ok/t['reference_questions']*100:.2f}%）", "人工复核修正口径", "剔除标注拆片与页边线/微差等非实质项"),
    ("info", f"{cold['total_seconds']:.1f}s → {warm_total:.1f}s", "冷启动 → 暖缓存耗时", f"首次 23 次全部真实推理 {inf_total:.1f}s"),
]
for cls, v, l, s in stats:
    parts.append(f'<div class="stat {cls}"><div class="v">{v}</div><div class="l">{l}</div><div class="s">{s}</div></div>')
parts.append("</div></header>")

# Section 1
parts.append('<section><div class="sec-head"><span class="sec-no">01</span><h2>按 Task 汇总（首次冷启动结果）</h2></div>')
parts.append('<p class="sec-desc">“正确题目数量”= 严格整题通过数（结构匹配 + 分片墨迹差异 ≤30px）。实际题目/分片来自 test manifest（仅评估阶段读取）；预测值来自首次运行。'
             '“人工复核修正口径”仅用于区分标注问题与非实质边界噪声，不替换正式指标。</p>')
parts.append('<div class="card"><table><thead><tr><th>Task</th><th>来源卷</th><th class="num">页</th><th class="num">实际题数</th><th class="num">实际片数</th>'
             '<th class="num">预测题数</th><th class="num">预测片数</th><th class="num">正确题数</th><th class="num">严格通过率</th><th class="num">漏题</th><th class="num">多题</th><th class="num">Bad 行</th><th class="num">冷耗时</th></tr></thead><tbody>')
for s in cmp["tasks"]:
    ok_rate = s["ok_questions"] / max(1, s["reference_questions"]) * 100
    bad = s["rows_total"] - s["ok_questions"]
    parts.append(
        f'<tr><td><b>Task {s["task"]}</b></td><td class="mono">{esc(s["source_id"])}</td><td class="num">{s["pages"]}</td>'
        f'<td class="num">{s["reference_questions"]}</td><td class="num">{s["reference_fragments"]}</td>'
        f'<td class="num">{s["predicted_questions"]}</td><td class="num">{s["predicted_fragments"]}</td>'
        f'<td class="num"><b class="{"ok-text" if s["ok_questions"]==s["reference_questions"] else ("bad-text" if ok_rate<80 else "")}">{s["ok_questions"]}</b></td>'
        f'<td class="num">{ok_rate:.2f}%</td><td class="num">{s["missing"]}</td><td class="num">{s["extra"]}</td>'
        f'<td class="num bad-text">{bad}</td><td class="num">{cold_by_task[s["task"]]["seconds"]:.1f}s</td></tr>'
    )
parts.append(
    f'<tr class="total"><td>合计</td><td class="mut">4 卷</td><td class="num">{t["pages"]}</td><td class="num">{t["reference_questions"]}</td>'
    f'<td class="num">{t["reference_fragments"]}</td><td class="num">{t["predicted_questions"]}</td><td class="num">{t["predicted_fragments"]}</td>'
    f'<td class="num">{t["ok_questions"]}</td><td class="num">{t["ref_ok_rate"]*100:.2f}%</td><td class="num">{t["missing"]}</td>'
    f'<td class="num">{t["extra"]}</td><td class="num">{t["bad_rows"]}</td><td class="num">{cold["total_seconds"]:.1f}s</td></tr>'
)
parts.append("</tbody></table>")
parts.append(f'<p style="margin:10px 2px 0;font-size:12.5px;color:#667085">人工复核修正口径：严格正确 {t["ok_questions"]} + 非实质算法边界/页边线 {len(alg_non)} + 原始标注拆片 {len(ann)} = {manual_ok}/{t["reference_questions"]}（{manual_ok/t["reference_questions"]*100:.2f}%）。'
             f'另有 margin_only 1 题（Task2 Q18，参考框带白边、墨迹一致），严格口径已计入正确。</p>')
parts.append("</div></section>")

# Section 2 timing
parts.append('<section><div class="sec-head"><span class="sec-no">02</span><h2>每个 Task 处理耗时（真实推理 vs OCR 缓存命中）</h2></div>')
parts.append('<p class="sec-desc">首次运行前 <code>data/A1-04/ocr_cache</code> 为空，23 次 OCR 全部为本地 CPU 真实推理；暖复跑复用同一缓存，题目坐标与首次完全一致（已校验）。'
             '耗时只统计切题 <code>split()</code>，不含裁剪图输出；非 OCR = 分栏/锚点/边界/裁框等纯 Python+NumPy 开销。</p>')
parts.append('<div class="card"><table><thead><tr><th>Task</th><th class="num">冷启动总耗时</th><th class="num">真实推理次数</th><th class="num">真实推理耗时</th>'
             '<th class="num">冷缓存命中</th><th class="num">非 OCR 耗时</th><th class="num">暖缓存总耗时</th><th class="num">暖命中次数</th><th class="num">暖命中耗时</th><th class="num">暖非 OCR</th></tr></thead><tbody>')
for c in cold["tasks"]:
    w = warm_by_task[c["task"]]
    parts.append(
        f'<tr><td><b>Task {c["task"]}</b></td><td class="num">{c["seconds"]:.3f}s</td><td class="num">{c["inference_calls"]}</td>'
        f'<td class="num">{c["inference_seconds"]:.3f}s</td><td class="num">{c["cache_hit_calls"]} / {c["cache_hit_seconds"]:.3f}s</td>'
        f'<td class="num">{c["non_ocr_seconds"]:.3f}s</td><td class="num ok-text">{w["seconds"]:.3f}s</td><td class="num">{w["cache_hit_calls"]}</td>'
        f'<td class="num">{w["cache_hit_seconds"]:.3f}s</td><td class="num">{w["non_ocr_seconds"]:.3f}s</td></tr>'
    )
parts.append(
    f'<tr class="total"><td>合计</td><td class="num">{cold["total_seconds"]:.3f}s</td><td class="num">{sum(x["inference_calls"] for x in cold["tasks"])}</td>'
    f'<td class="num">{inf_total:.3f}s</td><td class="num">{hit_cold:.3f}s</td><td class="num">{nonocr_cold:.3f}s</td>'
    f'<td class="num">{warm_total:.3f}s</td><td class="num">{sum(x["cache_hit_calls"] for x in warm["tasks"])}</td>'
    f'<td class="num">{sum(x["cache_hit_seconds"] for x in warm["tasks"]):.3f}s</td><td class="num">{sum(x["non_ocr_seconds"] for x in warm["tasks"]):.3f}s</td></tr>'
)
parts.append("</tbody></table>")
parts.append(f'<p style="margin:10px 2px 0;font-size:12.5px;color:#667085">首次冷启动 165.499s 中 OCR 真实推理占 {inf_total/cold["total_seconds"]*100:.1f}%（{inf_total:.1f}s），纯规则逻辑 {nonocr_cold:.2f}s。暖缓存复跑总耗时 {warm_total:.2f}s，比冷启动快约 {cold["total_seconds"]/warm_total:.0f} 倍。</p>')
parts.append("</div></section>")

# Section 3 classification
parts.append('<section><div class="sec-head"><span class="sec-no">03</span><h2>Bad Case 分类：算法错误 vs 原始标注错误</h2></div>')
parts.append('<p class="sec-desc">共 12 行 Bad Case。算法错误 11 行：实质内容错误 4 行（边界切入/吞邻题、漏题），非实质 7 行（页边竖线被裁入框、边界 2–6px 的阈值敏感微差）；原始标注错误 1 行（题 14 被拆成文字+图两片）。'
             'T2-13 同时受“参考把题 13 拆两片”影响，但预测框确有顶部内容缺失，主因归算法实质错误。</p>')
parts.append('<div class="card" style="overflow-x:auto"><table class="case-table"><thead><tr><th>Case</th><th>Task</th><th>分类</th><th>严重度</th><th>触发标签</th><th>原因</th></tr></thead><tbody>')
for c in cases:
    a = analysis[c["case_id"]]
    cat_badge = ('<span class="badge b-bad">算法错误</span>' if a["category"] == "algorithm_error"
                 else '<span class="badge b-warn">原始标注错误</span>')
    sev = '<span class="badge b-bad">实质</span>' if a["severity"] == "substantive" else '<span class="badge b-info">非实质</span>'
    parts.append(f'<tr><td class="mono"><b>{esc(c["case_id"])}</b></td><td>T{c["task"]}</td><td>{cat_badge}</td><td>{sev}</td>'
                 f'<td class="mono">{esc(" / ".join(c["labels"]))}</td><td><b>{esc(a["cause_title"])}</b><br><span class="mut">{esc(a["cause_detail"])}</span></td></tr>')
parts.append("</tbody></table></div>")

parts.append('<section style="margin-top:18px"><div class="sec-head"><h2 style="font-size:17px">逐案裁图对照（左参考 · 右预测）</h2></div>')
def render_case_group(title, desc, items, badge_cls):
    parts.append(f'<div class="fixcard"><h3><span class="badge {badge_cls}">{title}</span><span class="mut" style="font-weight:400;font-size:12.5px">{esc(desc)}</span></h3>')
    for c in items:
        a = analysis[c["case_id"]]
        ref_img = thumb(DATA, c["ref_image"], 460, 62) if c.get("ref_image") else None
        pred_img = thumb(DATA, c["pred_image"], 460, 62) if c.get("pred_image") else None
        parts.append(f'<div style="border-top:1px dashed var(--line);padding-top:10px;margin-top:10px"><b>{esc(c["case_id"])}</b> · <span class="mut">{esc(a["cause_code"])}</span> · <b>{esc(a["cause_title"])}</b><p>{esc(a["cause_detail"])}</p><div class="ba">')
        parts.append('<div class="pane before"><div class="ph"><span>参考标注裁图</span></div>' + (f'<img src="{ref_img}" alt="ref">' if ref_img else '<div class="empty">无参考</div>') + '</div>')
        parts.append('<div class="pane after"><div class="ph"><span>算法首次预测裁图</span></div>' + (f'<img src="{pred_img}" alt="pred">' if pred_img else '<div class="empty">算法未输出该题</div>') + '</div>')
        parts.append('</div></div>')
    parts.append('</div>')

render_case_group("算法错误 · 实质（4 行）", "边界切入/吞邻题、题号漏检导致整题漏", alg_sub, "b-bad")
render_case_group("算法错误 · 非实质（7 行）", "页边竖线被裁入框 6 行 + 2–6px 边界微差 1 行；内容视觉完整", alg_non, "b-info")
render_case_group("原始标注错误（1 行）", "参考标注拆片口径导致按片比对失败", ann, "b-warn")
parts.append("</section></section>")

# Section 4 overlays
parts.append('<section><div class="sec-head"><span class="sec-no">04</span><h2>原图定位框（4 Task / 12 页）</h2></div>')
parts.append('<p class="legend"><span><i class="dot" style="background:#2864eb"></i>参考框（蓝）</span><span><i class="dot" style="background:#148c46"></i>预测框 · 严格通过（绿）</span><span><i class="dot" style="background:#cd2626"></i>预测框 · Bad Case（红）</span></p>')
bad_keys_by_task = defaultdict(set)
for c in cases:
    bad_keys_by_task[c["task"]].add((c["number"], c["occurrence"]))
for tsk, g in zip(pred, ref):
    ti = tsk["task"]
    parts.append(f'<details class="block" open><summary>Task {ti} · {esc(tsk["source_id"])} · {esc(TASK_LABEL[ti])} · {len(g["questions"])} 题 / {sum(len(q["fragments"]) for q in g["questions"])} 片</summary>')
    for pi, name in enumerate(tsk["images"], 1):
        qs_gold = [q for q in g["questions"] if any(f["page"] == pi for f in q["fragments"])]
        qs_pred = [q for q in tsk["questions"] if any(f["page"] == pi for f in q["fragments"])]
        uri = overlay_b64(DATA / "input" / name, qs_gold, qs_pred, bad_keys_by_task[ti])
        parts.append(f'<div style="margin-top:12px"><div class="mut" style="font-size:12px">第 {pi} 页 · <code>{esc(name)}</code></div><img class="pageimg" src="{uri}" alt="T{ti} page {pi}"></div>')
    parts.append("</details>")
parts.append("</section>")

# Section 5 all questions
parts.append('<section><div class="sec-head"><span class="sec-no">05</span><h2>全部 82 题逐题对照（左参考 · 右预测）</h2></div>')
parts.append('<p class="sec-desc">按题号+同号出现序对齐；点击各 Task 展开。Bad Case 题卡红框标记，并在卡片内写明分类与原因。</p>')
case_by_key = {(c["task"], c["number"], c["occurrence"]): c for c in cases}
for tsk, g in zip(pred, ref):
    ti = tsk["task"]
    gmap, gorder = grouped(g["questions"])
    pmap, _ = grouped(tsk["questions"])
    parts.append(f'<details class="block"><summary>Task {ti} · {esc(tsk["source_id"])} · 参考 {len(g["questions"])} 题 / {sum(len(q["fragments"]) for q in g["questions"])} 片 · 预测 {len(tsk["questions"])} 题 / {sum(len(q["fragments"]) for q in tsk["questions"])} 片</summary><div class="grid">')
    for key in gorder:
        r = gmap[key]
        q = pmap.get(key)
        c = case_by_key.get((ti, key[0], key[1]))
        cls = "qitem bad" if c else "qitem"
        badge = ""
        if c:
            a = analysis[c["case_id"]]
            badge = f'<span class="badge {"b-bad" if a["category"]=="algorithm_error" else "b-warn"}">{esc(a["cause_title"])}</span>'
        elif key in [(m["key"][0], m["key"][1]) for m in cmp["benign_margin_list"] if m["task"] == ti]:
            badge = '<span class="badge b-info">margin_only（墨迹一致）</span>'
        ref_uri = thumb(DATA, r["full_image"], 380, 60)
        pred_html = (f'<figure><figcaption>预测 · {len(q["fragments"])} 片</figcaption><img src="{thumb(DATA, q["full_image"], 380, 60)}" alt="T{ti} Q{esc(key[0])} pred"></figure>'
                     if q else '<figure><figcaption>预测</figcaption><div class="empty">算法未输出该题</div></figure>')
        parts.append(f'<div class="{cls}"><b>第 {esc(key[0])} 题</b> <span class="mut">#{r["id"]}{" · 第2次同号" if key[1] else ""} · 参考 {len(r["fragments"])} 片</span> {badge}'
                     f'<div class="imgs"><figure><figcaption>参考 · {len(r["fragments"])} 片</figcaption><img src="{ref_uri}" alt="T{ti} Q{esc(key[0])} ref"></figure>{pred_html}</div>')
        if q:
            fr = " + ".join(f'p{f["page"]}·c{f["column"]}·{f["bbox"]}' for f in q["fragments"])
            parts.append(f'<div class="mono" style="margin-top:4px">{esc(fr)}</div>')
        parts.append('</div>')
    parts.append("</div></details>")
parts.append("</section>")

# Section 6 conclusion + freeze
parts.append('<section><div class="sec-head"><span class="sec-no">06</span><h2>结论与泛化观察</h2></div><div class="card">')
parts.append('<ul class="plain">')
parts.append(f'<li><b>泛化差距明确：</b>A1-03 v4 在 dev 5 Task 上严格 95/95（100%），在独立测试集 4 Task 上严格 <b>{t["ok_questions"]}/{t["reference_questions"]}（{t["ref_ok_rate"]*100:.2f}%）</b>；开发集 0 Bad Case 是过拟合信号，不代表泛化。人工复核修正标注/页边线等后实质正确 {manual_ok}/82（95.12%）。</li>')
parts.append(f'<li><b>题目级召回稳定：</b>82 题只漏 1 题（Task3 第 17 题），无多题、无误检；81 题预测中 70 题严格通过，11 题差异集中在框边界而不是整题切错。</li>')
parts.append('<li><b>测试集暴露的新失败模式：</b>① 题号行 OCR 漏检 + 缺号跨栏（T3-17）：补号只处理“同栏相邻锚点缺口 2–4”或“整栏无锚点”，栏内已有锚点时跨栏漏号无法补回；② 上下边界切入题内或吞入下一题顶部（T2-12/T2-13/T4-1）：空白带中点/最小墨迹行在紧邻分式、上标、大题标题时失准；③ 框边界把页面左右边缘竖线裁入（T2-8–11、T2-15/16），内容无缺但严格墨迹口径失败。</li>')
parts.append('<li><b>原始标注问题：</b>测试集 manifest 全部 <code>human_verified=false</code>（revision 7accd6f1）。Task2 第 2 页把题 13 拆成 whole + 17px 细条 continuation，把题 14 拆成文字框 + 电路图框；参考片段顺序为 14→13 的 continuation，按片比对直接失败。题 14 预测单片内容视觉完整，属标注拆片口径问题；题 13 预测另有顶部缺失，仍计算法实质错误。</li>')
parts.append(f'<li><b>耗时与资源：</b>最终部署应把 OCR 缓存纳入（暖复跑 {warm_total:.2f}s / 4 Task，冷启动 {cold["total_seconds"]:.1f}s）；首次独立测试 23 次推理 163.8s / 12 页 ≈ 13.7s/页（本地 CPU）。若走服务化，需 GPU 或云 OCR 兜底降低冷启动延迟。</li>')
parts.append('<li><b>下一步建议（本轮不执行）：</b>把“题号槽 2× 扫描”从“缺号触发”改成固定步骤并允许跨栏补号；边界用“题号行顶部/上一题末行墨迹”而不是空白带中点，给上标/分式留固定字高保护；裁框前剔除页面边缘竖线/边框；对跨栏缺号或边界异常页交 VLM/云 OCR 兜底。并先修正/双标 test 的拆片标注再复评。</li>')
parts.append('</ul></div></section>')

parts.append('<section><div class="sec-head"><span class="sec-no">07</span><h2>冻结信息与产物</h2></div><div class="card"><div class="kv">')
kv = [
    ("冻结算法", f"<code>scripts/A1-04/frozen/split_images_v4.py</code>，SHA-256 <code>{esc(freeze['script_sha256'])}</code>（与 A1-03 v4 字节一致）"),
    ("冻结内容", "v4 算法、OCR 模型（rapidocr_onnxruntime 本地 CPU，2 线程/1 线程）、分栏/锚点/边界/页脚参数、A1-03 评估阈值（墨迹 30px、IoU 0.8 仅提示）全部未改"),
    ("测试集", f"clean_math_v1/test：12 页 / 4 卷 / 82 题 / 85 片；manifest revision 7accd6f1，human_verified=false；subject=math"),
    ("推理约束", "run_a1_04.py 只扫描 test/*.jpg 文件名分组并复制为输入，未打开 manifest.json / 任何标注；评估阶段才读取 manifest 构建参考框"),
    ("首次冷启动", f"<code>data/A1-04/timing_cold.json</code>：{cold['total_seconds']:.3f}s，23 次真实推理 {inf_total:.3f}s，缓存命中 0 次；结果 <code>predictions.json</code> 首次落盘未覆盖"),
    ("暖缓存复跑", f"<code>data/A1-04/timing_warm.json</code>：{warm_total:.3f}s，23 次全部命中缓存；<code>warm_predictions.json</code> 题目坐标与首次完全一致（已校验）"),
    ("环境", f"Python {esc(freeze['python'])} · onnxruntime {esc(freeze['onnxruntime'])} · numpy {esc(freeze['numpy'])} · Pillow {esc(freeze['pillow'])} · RapidOCR 本地 CPU"),
    ("产物", "<code>data/A1-04/</code>：predictions / reference / comparison / bad_cases / case_analysis / freeze / timing_cold / timing_warm / input / crops(predicted 81, reference 82) / ocr_cache；<code>results/A1-04/</code>：index.html、report.md、sha256.json"),
]
for k, v in kv:
    parts.append(f'<div><span class="mut">{k}：</span>{v}</div>')
parts.append("</div></div></section>")

parts.append('<div class="foot">文件：<code>project/jsxst/results/A1-04/index.html</code>、<code>report.md</code>、<code>sha256.json</code>；'
             '数据：<code>project/jsxst/data/A1-04/</code>；脚本：<code>project/jsxst/scripts/A1-04/</code>。本页只读生成，不修改任何首次结果或冻结算法。</div>')
parts.append("</div></body></html>")

OUT.mkdir(parents=True, exist_ok=True)
(OUT / "index.html").write_text("".join(parts), encoding="utf8")
print("written", OUT / "index.html", (OUT / "index.html").stat().st_size)
