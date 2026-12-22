"""A1-07 preview page: original pages + reference annotation overlays for electronic_v2."""
import base64
import html
import io
import json
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
PROJ = HERE.parents[1]
DS = PROJ / "datasets/test/electronic_v2"
OUT = PROJ / "results/A1-07"


def esc(s):
    return html.escape(str(s), quote=True)


COLORS = [(220, 40, 40), (25, 110, 220), (20, 150, 80), (200, 120, 10), (150, 50, 190),
          (0, 150, 160), (180, 60, 100), (90, 90, 200), (120, 130, 20), (200, 80, 30)]


def overlay(path, boxes, labels, max_w=760, q=68):
    im = Image.open(path).convert("RGB")
    scale = max_w / im.width
    im = im.resize((max_w, round(im.height * scale)), Image.LANCZOS)
    d = ImageDraw.Draw(im)
    for i, (box, lab) in enumerate(zip(boxes, labels)):
        x0, y0, x1, y1 = [round(float(v) * scale) for v in box]
        col = COLORS[i % len(COLORS)]
        d.rectangle((x0, y0, x1, y1), outline=col, width=2)
        d.text((x0 + 3, max(0, y0 + 2)), str(lab), fill=col)
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=q, optimize=True)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


CSS = r"""
:root{--bg:#f3f4f7;--card:#fff;--ink:#1b1f27;--muted:#667085;--line:#e4e7ec;--blue:#245bdb;--blue-soft:#eef3ff;--blue-line:#bcd0ff;--green:#137a3d;--green-soft:#eaf8ef;--green-line:#bfe6cd;--amber:#a55a06;--amber-soft:#fff6e5;--amber-line:#f2d49b;--mono:"Cascadia Code","JetBrains Mono",Consolas,"Courier New",monospace}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.65 "PingFang SC","Microsoft YaHei","Segoe UI",system-ui,sans-serif}
.wrap{max-width:1240px;margin:0 auto;padding:28px 22px 64px}
header h1{margin:0;font-size:25px}
header p{margin:9px 0 0;color:#475467;font-size:13.5px;max-width:1100px}
code{font-family:var(--mono);font-size:.92em;background:#f1f3f7;border:1px solid var(--line);padding:1px 5px;border-radius:5px}
.stats{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:10px;margin-top:16px}
.stat{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:12px 13px}
.stat .v{font-size:22px;font-weight:750;line-height:1.25;color:var(--blue)}
.stat .l{font-size:12px;color:var(--muted)}
.stat .s{font-size:11px;color:#98a2b3;margin-top:3px;line-height:1.45}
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
.mut{color:var(--muted)}.mono{font-family:var(--mono);font-size:12px}
.badge{display:inline-block;font-size:11.5px;border-radius:999px;padding:2px 8px;border:1px solid;margin:0 4px 3px 0;white-space:nowrap}
.b-info{color:var(--blue);background:var(--blue-soft);border-color:var(--blue-line)}
.b-ok{color:var(--green);background:var(--green-soft);border-color:var(--green-line)}
.b-warn{color:var(--amber);background:var(--amber-soft);border-color:var(--amber-line)}
details.block{margin-top:10px;background:var(--card);border:1px solid var(--line);border-radius:12px;padding:10px 14px}
details.block>summary{cursor:pointer;font-weight:650;font-size:14px}
.pages{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px;margin-top:10px}
.pagecard{border:1px solid var(--line);border-radius:10px;padding:8px;background:#fbfcfe}
.pagecard .ph{font-size:12px;color:#475467;margin-bottom:5px}
.pagecard img{width:100%;height:auto;display:block;border:1px solid var(--line);border-radius:6px;background:#fff}
.kv{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:6px 24px;font-size:12.8px}
ul.plain{margin:8px 0 0;padding-left:20px;font-size:13px;line-height:1.85;color:#344054}
.foot{margin-top:24px;font-size:12px;color:var(--muted);line-height:1.8}
@media(max-width:1000px){.stats{grid-template-columns:repeat(2,minmax(0,1fr))}.pages{grid-template-columns:1fr}}
"""

ds = json.loads((DS / "dataset.json").read_text(encoding="utf8"))
manifest = json.loads((DS / "manifest.json").read_text(encoding="utf8"))
by_task = defaultdict(list)
order = {t["source_id"]: t["task"] for t in ds["tasks"]}
for r in manifest:
    by_task[r["source_id"]].append(r)

c = ds["counts"]
parts = []
parts.append('<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">')
parts.append("<title>A1-07 · electronic_v2 独立电子试卷测试集（Test-A）</title>")
parts.append(f"<style>{CSS}</style></head><body><div class=\"wrap\">")
parts.append("<header><h1>A1-07 · electronic_v2 独立电子试卷测试集（Test-A）</h1>")
parts.append(
    "<p>数据来源：<a href='https://huggingface.co/datasets/ccace/chinese-exam-question-regions'>ccace/chinese-exam-question-regions</a> "
    f"<code>train</code> split、<code>subject=math</code>、revision <code>{esc(ds['upstream']['revision'])}</code>。"
    "按整份试卷分组，排除现有 V1（9 Task）来源与同场考试组，完成文件哈希与 32×32 图像相似度查重、缩略图人工查看与标注一致性检查。"
    "本轮仅构建数据集：<b>未运行 OCR、未调用大模型、未修改 v6 算法</b>。</p>"
)
parts.append('<div class="stats">')
stats = [
    ("10", "Task 数量", "一份完整试卷 = 一个 Task"),
    ("31", "图片数量", "竖版 21 页 + 横版 10 页"),
    (str(c["questions"]), "实际题目数量", "按试卷题号去重口径（同 V1）"),
    (str(c["fragments"]), "实际分片数量", f"含 {c['continuations']} 个 continuation 分片"),
    ("100%", "人工查看候选无笔迹", "入选 31 页彩色饱和度异常=0；详见筛选记录"),
]
for v, l, s in stats:
    parts.append(f'<div class="stat"><div class="v">{v}</div><div class="l">{l}</div><div class="s">{s}</div></div>')
parts.append("</div></header>")

# Section 1 tasks table
parts.append('<section><div class="sec-head"><span class="sec-no">01</span><h2>Task 统计（保留原始页序与原始标注）</h2></div>')
parts.append('<div class="card"><table><thead><tr><th>Task</th><th>来源卷</th><th class="num">页数</th><th class="num">题目数</th><th class="num">分片数</th><th class="num">续片</th><th>方向/尺寸</th><th>来源考试组</th><th>覆盖场景</th></tr></thead><tbody>')
for t in ds["tasks"]:
    parts.append(f'<tr><td><b>{esc(t["task"])}</b></td><td class="mono">{esc(t["source_id"])}</td><td class="num">{t["pages"]}</td>'
                 f'<td class="num">{t["questions"]}</td><td class="num">{t["fragments"]}</td><td class="num">{t["continuations"]}</td>'
                 f'<td>{esc(t["orientation"])} · {t["width"]}×{t["height"]}</td><td class="mono">{esc(t["split_group"])}</td><td>{esc(t["note"])}</td></tr>')
parts.append(f'<tr class="total"><td>合计</td><td class="mut">10 卷</td><td class="num">{c["pages"]}</td><td class="num">{c["questions"]}</td>'
             f'<td class="num">{c["fragments"]}</td><td class="num">{c["continuations"]}</td><td colspan="3" class="mut">5 竖版 Task（21 页）+ 5 横版 Task（10 页）</td></tr>')
parts.append("</tbody></table></div></section>")

# Section 2 selection & dedup
s = ds["selection"]; d = ds["dedup"]
parts.append('<section><div class="sec-head"><span class="sec-no">02</span><h2>筛选条件、排除与查重证据</h2></div><div class="card">')
parts.append('<ul class="plain">')
parts.append(f'<li><b>上游规模：</b>Train 数学共 {c["upstream_pages_math"]} 页 / {c["papers_total"]} 份试卷，其中页序连续完整的 {c["complete_papers"]} 份；不完整 1 份已排除（{esc(c["incomplete_papers"])}）。</li>')
parts.append(f'<li><b>现有 V1 排除：</b>现有 clean_math_v1 dev 5 + test 4 = 9 Task / 27 页（source 9、考试组 9）。按 source_id 或 split_group 与 Train 候选论文求交，排除 {len(c["excluded_group_or_source"])} 份（Train 中未出现现有来源/同场组）。</li>')
parts.append(f'<li><b>文件哈希查重：</b>候选池上游 image_sha256 与现有 27 页的上游/本地哈希交集为空；入选 31 页本地 sha256 互不重复，与现有 27 页哈希交集为空（{len(d["hash_overlap_with_existing"])} 个冲突）。</li>')
parts.append(f'<li><b>图片相似度查重：</b>32×32 灰度缩略图相关系数阈值 0.97；入选页 vs 现有 27 页最高 {d["max_corr_vs_existing"]["max_corr"]}（{esc(d["max_corr_vs_existing"]["page_id"])} ↔ {esc(d["max_corr_vs_existing"]["nearest_existing"])}），入选页两两最高 {d["max_corr_pairwise"]["corr"]}（{esc(d["max_corr_pairwise"]["a"])} ↔ {esc(d["max_corr_pairwise"]["b"])}），均低于阈值；超阈值 0 / 0。</li>')
parts.append(f'<li><b>人工查看缩略图：</b>候选 {s["screened_candidates"]} 卷 / {s["screened_pages"]} 页全部查看；排除项：{esc("；".join(s["rejected_notes"]))}。{esc(s["visual_review"])}。</li>')
parts.append('<li><b>版面覆盖：</b>5 份竖版单栏（4页×3、6页长卷、3页短卷，含 1938px 宽版）＋ 5 份横版三栏（2页，2400×1698，含 2018/2020/2023 全国卷、上海 2024、b3r）；续题 18 片；函数图像、几何图、概率统计图、表格与图文混排均有覆盖。</li>')
parts.append('</ul>')
parts.append('<p style="margin:10px 0 0;font-size:12.5px;color:#667085">数据版本与所有字段：<code>project/jsxst/datasets/test/electronic_v2/dataset.json</code>；清单：<code>manifest.json</code>；上游原始标注（bboxes / question_ids / kinds / yolo_labels 等）逐页保留。'
             f'上游 revision <code>{esc(ds["upstream"]["revision"])}</code>；标注意见：{esc(ds["upstream"]["license"])}。</p>')
parts.append("</div></section>")

# Section 3 visual pages
parts.append('<section><div class="sec-head"><span class="sec-no">03</span><h2>原始试卷与参考标注预览（31 页）</h2></div>')
parts.append('<p class="sec-desc">每页为原始图片等比缩略，彩色框为原始标注 bboxes，框左上角数字为原始 question_ids；图片顺序即原始 page_number。颜色仅用于区分不同框/题号。</p>')
for t in ds["tasks"]:
    pages = sorted(by_task[t["source_id"]], key=lambda r: r["page_number"])
    parts.append(f'<details class="block" open><summary>{esc(t["task"])} · {esc(t["source_id"])} · {t["pages"]} 页 · {t["questions"]} 题 / {t["fragments"]} 片 · {esc(t["note"])}</summary><div class="pages">')
    for r in pages:
        uri = overlay(DS / r["file"], r["bboxes"], r["question_ids"], max_w=720, q=66)
        parts.append(f'<div class="pagecard"><div class="ph">第 {r["page_number"]} 页 · <code>{esc(r["file"])}</code> · {len(r["bboxes"])} 个分片 · {esc(" / ".join(r["question_ids"]))}</div><img src="{uri}" alt="{esc(r["file"])}"></div>')
    parts.append('</div></details>')
parts.append("</section>")

# Section 4 provenance
parts.append('<section><div class="sec-head"><span class="sec-no">04</span><h2>数据来源、文件哈希与版本</h2></div><div class="card"><div class="kv">')
kv = [
    ("数据集", "<code>ccace/chinese-exam-question-regions</code> · <code>train</code> · <code>subject=math</code>"),
    ("上游地址", "<code>https://huggingface.co/datasets/ccace/chinese-exam-question-regions</code>"),
    ("revision", f"<code>{esc(ds['upstream']['revision'])}</code>；本地通过 hf-mirror 获取 11 个 parquet 分片，image.bytes sha256 与原始 image_sha256 一致"),
    ("dataset_id / version", f"<code>{esc(ds['dataset_id'])}</code> · {esc(ds['version'])} · 创建 {esc(ds['created_at'])}"),
    ("持久化目录", "<code>project/jsxst/datasets/test/electronic_v2/</code>：31 张原图 + <code>manifest.json</code>（含原始 bboxes/question_ids/kinds/yolo_labels 与本地/上游 sha256）+ <code>dataset.json</code>（统计、筛选条件、去重明细、源分片哈希）"),
    ("配套记录", "<code>project/jsxst/data/A1-07/selection_report.json</code>、<code>source/train_math_rows.json</code>（882 页元数据）、<code>source/shard_hashes</code> 已含于 dataset.json"),
    ("复现脚本", "<code>project/jsxst/scripts/A1-07/build_dataset.py</code>、<code>build_preview.py</code>"),
    ("约束", "本轮未运行 OCR / 未调用大模型 / 未修改 v6 算法与任何既有实验归档；电子卷成绩不能外推到真实拍摄场景"),
]
for k, v in kv:
    parts.append(f'<div><span class="mut">{k}：</span>{v}</div>')
parts.append("</div></div></section>")
parts.append('<div class="foot">文件：project/jsxst/results/A1-07/index.html、report.md；数据：project/jsxst/datasets/test/electronic_v2/；脚本：project/jsxst/scripts/A1-07/。本页只读生成。</div>')
parts.append("</div></body></html>")

OUT.mkdir(parents=True, exist_ok=True)
(OUT / "index.html").write_text("".join(parts), encoding="utf8")
print("written", OUT / "index.html", (OUT / "index.html").stat().st_size)
