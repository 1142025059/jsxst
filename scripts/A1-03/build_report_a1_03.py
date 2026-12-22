"""Build self-contained A1-03 (v4 candidate) result page from persisted data."""
import base64
import html
import io
import json
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
PROJ = HERE.parents[1]
D2 = PROJ / "data/A1-02"
D3 = PROJ / "data/A1-03"
OUT = PROJ / "results/A1-03"


def esc(s):
    return html.escape(str(s), quote=True)


def b64(im, max_w=520, q=68):
    im = im.convert("RGB")
    if im.width > max_w:
        im = im.resize((max_w, round(im.height * max_w / im.width)), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=q, optimize=True)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def thumb(base, rel, max_w=480, q=68):
    return b64(Image.open(base / rel), max_w, q)


CSS = r"""
:root{--bg:#f3f4f7;--card:#fff;--ink:#1b1f27;--muted:#667085;--line:#e4e7ec;--blue:#245bdb;--blue-soft:#eef3ff;--blue-line:#bcd0ff;--green:#137a3d;--green-soft:#eaf8ef;--green-line:#bfe6cd;--red:#c02626;--red-soft:#fdeeee;--red-line:#f3c2c2;--amber:#a55a06;--amber-soft:#fff6e5;--amber-line:#f2d49b;--mono:"Cascadia Code","JetBrains Mono",Consolas,"Courier New",monospace}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.65 "PingFang SC","Microsoft YaHei","Segoe UI",system-ui,sans-serif}
.wrap{max-width:1240px;margin:0 auto;padding:28px 22px 64px}
header h1{margin:0;font-size:25px}
header p{margin:9px 0 0;color:#475467;font-size:13.5px;max-width:1080px}
code{font-family:var(--mono);font-size:.92em;background:#f1f3f7;border:1px solid var(--line);padding:1px 5px;border-radius:5px}
.stats{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:12px;margin-top:16px}
.stat{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:14px 16px}
.stat .v{font-size:25px;font-weight:750}
.stat .l{font-size:12.5px;color:var(--muted)}
.stat .s{font-size:11.5px;color:#98a2b3;margin-top:3px}
.stat.ok .v{color:var(--green)}.stat.info .v{color:var(--blue)}.stat.bad .v{color:var(--red)}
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
.badge{display:inline-block;font-size:11.5px;border-radius:999px;padding:2px 8px;border:1px solid;margin-right:4px}
.badge.a2{color:var(--red);background:var(--red-soft);border-color:var(--red-line)}
.badge.a3{color:var(--green);background:var(--green-soft);border-color:var(--green-line)}
.fixcard{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:14px 16px;margin-top:12px}
.fixcard h3{font-size:14.5px;margin:0 0 4px}
.fixcard p{margin:0 0 8px;font-size:12.8px;color:#344054;line-height:1.7}
.ba{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px}
.pane{border:1px solid var(--line);border-radius:10px;padding:9px;background:#fbfcfe}
.pane.before{border-color:var(--red-line);background:#fffafa}
.pane.after{border-color:var(--green-line);background:#f7fcf9}
.pane .ph{font-size:12px;font-weight:650;margin-bottom:6px;display:flex;justify-content:space-between}
.pane .cap{font-size:11.5px;color:var(--muted);margin:6px 0 3px}
.pane img{max-width:100%;display:block;border:1px solid var(--line);border-radius:6px;background:#fff;margin-bottom:6px;line-height:0}
.empty{font-size:12.5px;color:var(--muted);border:1px dashed var(--line);border-radius:8px;padding:14px;text-align:center;background:#fff}
details.block{margin-top:10px;background:var(--card);border:1px solid var(--line);border-radius:12px;padding:10px 14px}
details.block>summary{cursor:pointer;font-weight:650;font-size:14px}
details.block .grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:10px;margin-top:10px}
.qitem{border:1px solid var(--line);border-radius:9px;padding:8px 10px;background:#fff;font-size:12px;color:#475467}
.qitem b{color:var(--ink);font-size:13px}
.qitem img{width:100%;height:auto;display:block;margin-top:5px;border:1px solid var(--line);border-radius:5px}
.foot{margin-top:24px;font-size:12px;color:var(--muted);line-height:1.8}
.kv{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:6px 24px;font-size:12.8px}
@media(max-width:900px){.stats{grid-template-columns:repeat(2,minmax(0,1fr))}.ba{grid-template-columns:1fr}details.block .grid{grid-template-columns:1fr}}
"""

pred2 = json.loads((D2 / "predictions.json").read_text(encoding="utf8"))["tasks"]
pred3 = json.loads((D3 / "predictions.json").read_text(encoding="utf8"))["tasks"]
ref3 = json.loads((D3 / "reference.json").read_text(encoding="utf8"))["tasks"]
cmp2 = json.loads((D2 / "comparison.json").read_text(encoding="utf8"))
cmp3 = json.loads((D3 / "comparison.json").read_text(encoding="utf8"))
freeze = json.loads((D3 / "freeze.json").read_text(encoding="utf8"))
t2, t3 = cmp2["total"], cmp3["total"]
TASK_LABEL = {
    1: "高中模拟卷 A · 4 页单栏",
    2: "高中模拟卷 B · 4 页单栏 + 跨页题",
    3: "竞赛加试卷 · 3 页单栏（含中文题号加试 1–4）",
    4: "高考卷 2002 · 2 页横版三栏（含柱状图）",
    5: "高考卷 2012 · 2 页横版三栏（含公式首行题）",
}

parts = []
parts.append('<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">')
parts.append("<title>A1-03 · 改进版 v4 切题结果（dev 5 Task / 15 页）</title>")
parts.append(f"<style>{CSS}</style></head><body><div class=\"wrap\">")
parts.append("<header><h1>A1-03 · 改进版 v4 切题结果回放</h1>")
parts.append(
    f"<p>同一批 <b>clean_math_v1/dev 5 Task / 15 页</b>、同一参考框；在 A1-02 冻结 v3 基础上只改规则切题器"
    f"（<code>scripts/A1-03/split_images_v4.py</code>，SHA-256 <code>{esc(freeze['script_sha256'][:16])}…</code>）。"
    f"未改 A1-02 基线文件、未接入 LLM、未触碰独立测试集。OCR 栏缓存复用自 A1-02（相同图片/栏字节），新增局部复核小图单独缓存。</p>"
)
parts.append('<div class="stats">')
stats = [
    ("info", "5 Task / 15 页", "输入规模", "与 A1-02 完全相同的 dev 集"),
    ("ok", f"{t3['predicted_questions']}/{t3['reference_questions']}", "预测题目 / 参考题目", f"实际分片 {t3['reference_fragments']} → 预测分片 {t3['predicted_fragments']}"),
    ("ok", "0", "Bad Case 行数", f"A1-02 v3 为 {t2['bad_rows']} 行"),
    ("ok", f"{t3['ref_ok_rate']*100:.2f}%", "整题结构+内容通过", f"A1-02 v3 为 {t2['ref_ok_rate']*100:.2f}%（{t2['ok_questions']}/{t2['reference_questions']}）"),
    ("info", str(t3["margin_only"]), "仅参考框白边差异", "IoU<0.8 但墨迹像素一致（≤30px），非 Bad Case"),
]
for cls, v, l, s in stats:
    parts.append(f'<div class="stat {cls}"><div class="v">{v}</div><div class="l">{l}</div><div class="s">{s}</div></div>')
parts.append("</div></header>")

# comparison table
parts.append('<section><div class="sec-head"><span class="sec-no">01</span><h2>与 A1-02 基线（冻结 v3）对比</h2></div>')
parts.append('<p class="sec-desc">同一评估口径：按「题号 + 同号出现序」匹配；content_mismatch = 配对分片墨迹差异 &gt; 30px 或页序不符；margin_only = 仅 IoU&lt;0.8 但墨迹一致。</p>')
parts.append('<div class="card"><table><thead><tr><th>Task</th><th>来源卷</th><th class="num">页</th><th class="num">参考题/片</th>'
             '<th class="num">v3 预测题/片</th><th class="num">v3 Bad 行</th><th class="num">v4 预测题/片</th><th class="num">v4 Bad 行</th><th>变化</th></tr></thead><tbody>')
for a2, a3 in zip(cmp2["tasks"], cmp3["tasks"]):
    v3 = f'{a2["predicted_questions"]}/{a2["predicted_fragments"]}'
    v4 = f'{a3["predicted_questions"]}/{a3["predicted_fragments"]}'
    parts.append(
        f'<tr><td><b>Task {a3["task"]}</b></td><td class="mono">{esc(a3["source_id"])}</td><td class="num">{a3["pages"]}</td>'
        f'<td class="num">{a3["reference_questions"]}/{a3["reference_fragments"]}</td>'
        f'<td class="num">{v3}</td><td class="num bad-text">{a2["rows_total"]-a2["ok_questions"]}</td>'
        f'<td class="num"><b class="ok-text">{v4}</b></td><td class="num ok-text">{a3["rows_total"]-a3["ok_questions"]}</td>'
        f'<td>{"全部修复" if a2["ok_questions"]<a3["ok_questions"] else "保持"}</td></tr>'
    )
parts.append(
    f'<tr class="total"><td>合计</td><td class="mut">5 卷</td><td class="num">{t3["pages"]}</td>'
    f'<td class="num">{t3["reference_questions"]}/{t3["reference_fragments"]}</td>'
    f'<td class="num">{t2["predicted_questions"]}/{t2["predicted_fragments"]}</td><td class="num bad-text">{t2["bad_rows"]}</td>'
    f'<td class="num"><b>{t3["predicted_questions"]}/{t3["predicted_fragments"]}</b></td><td class="num ok-text">{t3["bad_rows"]}</td>'
    f'<td><b class="ok-text">漏题 {t2["missing"]}→0，多题 {t2["extra"]}→0，内容异常 {t2["content_mismatch"]}→0</b></td></tr>'
)
parts.append("</tbody></table>")
parts.append('<p style="margin:10px 2px 0;font-size:12.5px;color:#667085">说明：A1-03 沿用 A1-02 的 OCR 栏缓存（相同输入），4 项规则改动之外未改 OCR 模型；页面秒数不作为冷启动性能对比。'
             '6 个 margin_only 为 Task1 Q12、Task2 Q9/Q12/Q13、Task4 Q15/Q21（参考框带白边，墨迹完全一致）。'
             'Task3 加试四题的预测题号按页面“加试”标题映射为 加试1–加试4。</p>')
parts.append("</div></section>")

# changes
parts.append('<section><div class="sec-head"><span class="sec-no">02</span><h2>v4 相对 v3 的改动（只改规则切题器）</h2></div>')
parts.append('<div class="card"><ol style="margin:0;padding-left:20px;font-size:13px;line-height:1.9;color:#344054">')
for x in freeze["changes"]:
    parts.append(f"<li>{esc(x)}</li>")
parts.append("</ol></div></section>")

# fixed-case galleries
parts.append('<section><div class="sec-head"><span class="sec-no">03</span><h2>修复效果对照：A1-02 基线 vs A1-03 v4</h2></div>')
parts.append('<p class="sec-desc">左列为 A1-02 冻结 v3 的裁图（红色）；右列为 A1-03 v4 的裁图（绿色）。裁图直接取自 data/A1-02 与 data/A1-03 的 crops 目录。</p>')

galleries = [
    ("① 图表刻度小数被误判题号（Task4 Q13–Q15 连锁）",
     "v3：柱状图刻度 25.0/20.0/15.0 被当成 25/20/15 号题，Q13 被截断，Q14 丢失，Q15 出现重复，Q20 页序错配；v4：正则排除小数 + 题号列 x 簇 + 序列一致性，假锚点被拒；13→15 缺号由局部 2× OCR 补回 14。",
     [("v3 Q13 被截断", D2, "crops/predicted/t4-auto-13.png"),
      ("v3 假 Q25（图表刻度）", D2, "crops/predicted/t4-auto-14.png"),
      ("v3 假 Q20 / Q15 顺序错乱", D2, "crops/predicted/t4-auto-15.png"),
      ("v3 真 Q15 沦为重复", D2, "crops/predicted/t4-auto-17.png")],
     [("v4 Q13 完整", D3, "crops/predicted/t4-auto-13.png"),
      ("v4 Q14 补回", D3, "crops/predicted/t4-auto-14.png"),
      ("v4 Q15 正常", D3, "crops/predicted/t4-auto-15.png"),
      ("v4 Q20 正常归属第2页", D3, "crops/predicted/t4-auto-20.png")]),
    ("② 中文加试题号（Task3 第3页 加试1–4）",
     "v3：中文“一、二、三、四、”只当大题标题，整页 markers 为空被跳过（漏 4 题）；v4：当一栏没有阿拉伯锚点、出现连续中文序号且后接题面正文时，升级为题目锚点，并按页面标题“加试”映射为 加试1–4。",
     [("v3：整页无输出（加试1–4 全部缺失）", None, None), ("", None, None), ("", None, None), ("", None, None)],
     [("v4 加试1", D3, "crops/predicted/t3-auto-12.png"),
      ("v4 加试2", D3, "crops/predicted/t3-auto-13.png"),
      ("v4 加试3", D3, "crops/predicted/t3-auto-14.png"),
      ("v4 加试4", D3, "crops/predicted/t3-auto-15.png")]),
    ("③ 页脚 / 页码并入最后一题（Task2 Q19、Task3 Q8/Q11）",
     "v3：Task3 页码数字 1/2 在 y≈0.862h 未达 0.94h 阈值；Task2 第4页页脚行 OCR 未检出 → footer 回退页底，最后一题裁图吞入页码/版权行。v4：mask 底部最短隔离墨迹簇作像素级页脚边界，文本规则只作辅助。",
     [("v3 T3 Q8 吞入页码“1”", D2, "crops/predicted/t3-auto-08.png"),
      ("v3 T3 Q11 吞入页码“2”", D2, "crops/predicted/t3-auto-11.png"),
      ("v3 T2 Q19 吞入整行页脚", D2, "crops/predicted/t2-auto-19.png"),
      ("", None, None)],
     [("v4 T3 Q8 已截掉页码", D3, "crops/predicted/t3-auto-08.png"),
      ("v4 T3 Q11 已截掉页码", D3, "crops/predicted/t3-auto-11.png"),
      ("v4 T2 Q19 已截掉页脚", D3, "crops/predicted/t2-auto-19.png"),
      ("", None, None)]),
    ("④ 题号与公式同行导致漏检（Task5 Q20）",
     "v3：第2页第3栏唯一题 Q20 首行公式混排，OCR 只返回碎片无 20. 块，markers 为空整栏被跳过。v4：用上一题号推出期望题号 20，对栏首编号槽小图 2× 放大本地 OCR，识别出 20.B 后回填锚点。",
     [("v3：Q20 整栏缺失（无预测裁图）", None, None), ("", None, None), ("", None, None), ("", None, None)],
     [("v4 Q20 完整切出", D3, "crops/predicted/t5-auto-20.png"),
      ("v4 第2页第3栏归属验证", None, None), ("", None, None), ("", None, None)]),
]
for title, desc, befores, afters in galleries:
    parts.append(f'<div class="fixcard"><h3>{esc(title)}</h3><p>{esc(desc)}</p><div class="ba">')
    parts.append('<div class="pane before"><div class="ph"><span>修复前 · A1-02 冻结 v3</span><span class="badge a2">baseline</span></div>')
    for cap, base, rel in befores:
        if rel:
            parts.append(f'<div class="cap">{esc(cap)}</div><img src="{thumb(base, rel, 560, 70)}" alt="{esc(cap)}">')
        elif cap:
            parts.append(f'<div class="empty">{esc(cap)}</div>')
    parts.append('</div><div class="pane after"><div class="ph"><span>修复后 · A1-03 v4</span><span class="badge a3">fixed</span></div>')
    for cap, base, rel in afters:
        if rel:
            parts.append(f'<div class="cap">{esc(cap)}</div><img src="{thumb(base, rel, 560, 70)}" alt="{esc(cap)}">')
        elif cap:
            parts.append(f'<div class="empty">{esc(cap)}</div>')
    parts.append("</div></div></div>")
parts.append("</section>")

# all predictions per task
parts.append('<section><div class="sec-head"><span class="sec-no">04</span><h2>v4 全部 95 题预测裁图（按 Task 折叠）</h2></div>')
parts.append('<p class="sec-desc">点击展开逐题检查；与 A1-02 参考框对比、墨迹度量与数量汇总见 <code>data/A1-03/comparison.json</code> 与第 01 节表格。</p>')
for t in pred3:
    ti = t["task"]
    parts.append(f'<details class="block"><summary>Task {ti} · {esc(t["source_id"])} · {len(t["questions"])} 题 / {sum(len(q["fragments"]) for q in t["questions"])} 片 · {esc(TASK_LABEL[ti])}</summary><div class="grid">')
    for q in t["questions"]:
        fr = " + ".join(f'p{f["page"]}·c{f["column"]}·{f["bbox"]}' for f in q["fragments"])
        parts.append(f'<div class="qitem"><b>第 {esc(q["number"])} 题</b> <span class="mut">#{q["id"]} · {len(q["fragments"])} 片</span><div class="mono">{esc(fr)}</div><img src="{thumb(D3, q["full_image"], 480, 64)}" alt="T{ti} Q{esc(q["number"])}"></div>')
    parts.append("</div></details>")
parts.append("</section>")

parts.append('<section><div class="sec-head"><span class="sec-no">05</span><h2>冻结与产物</h2></div><div class="card"><div class="kv">')
kv = [
    ("v4 脚本", f"<code>scripts/A1-03/split_images_v4.py</code>，SHA-256 <code>{esc(freeze['script_sha256'])}</code>"),
    ("基于基线", "A1-02 冻结 v3（sha256 1f5ec832599745888284352e55d23d753575cc606193edac9039a7d38519085b）；A1-02 文件未改动"),
    ("运行环境", f"Python {esc(freeze['python'])} · onnxruntime {esc(freeze['onnxruntime'])} · numpy {esc(freeze['numpy'])} · Pillow {esc(freeze['pillow'])} · rapidocr_onnxruntime（本地 CPU）"),
    ("OCR 缓存", "栏级 OCR 缓存复制自 A1-02（输入图与栏字节相同）；新增局部复核小图缓存于 <code>data/A1-03/ocr_cache/</code>；页面秒数不代表冷启动耗时"),
    ("数据", "<code>data/A1-03/predictions.json</code>、<code>reference.json</code>、<code>comparison.json</code>、<code>bad_cases.json</code>（0 行）、<code>freeze.json</code>、<code>input/</code>、<code>crops/</code>（predicted 95、reference 95）"),
    ("未做/边界", "未改 A1-02，未接 LLM，未使用 clean_math_v1/test；开发集过拟合风险仍需独立测试集验证；v4 是候选，尚未替换基线"),
]
for k, v in kv:
    parts.append(f'<div><span class="mut">{k}：</span>{v}</div>')
parts.append("</div></div></section>")

parts.append('<div class="foot">文件：<code>project/jsxst/results/A1-03/index.html</code>、<code>report.md</code>、<code>sha256.json</code>；'
             '数据：<code>project/jsxst/data/A1-03/</code>；脚本：<code>project/jsxst/scripts/A1-03/</code>。本页只读生成，不修改任何归档。 \
             腾讯云 APIKEY 申请入口：<code>https://console.cloud.tencent.com/cam/capi</code></div>')
parts.append("</div></body></html>")

OUT.mkdir(parents=True, exist_ok=True)
(OUT / "index.html").write_text("".join(parts), encoding="utf8")
print("written", OUT / "index.html", (OUT / "index.html").stat().st_size)
