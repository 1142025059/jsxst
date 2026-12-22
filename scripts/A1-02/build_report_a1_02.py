"""Build self-contained A1-02 review page and report.md from persisted data."""
import base64
import html
import io
import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
PROJ = HERE.parents[1]
DATA = PROJ / "data/A1-02"
OUT = PROJ / "results/A1-02"


def esc(s):
    return html.escape(str(s), quote=True)


def b64(im, max_w=520, q=68):
    im = im.convert("RGB")
    if im.width > max_w:
        im = im.resize((max_w, round(im.height * max_w / im.width)), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=q, optimize=True)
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


pred = json.loads((DATA / "predictions.json").read_text(encoding="utf8"))["tasks"]
ref = json.loads((DATA / "reference.json").read_text(encoding="utf8"))["tasks"]
cmp_ = json.loads((DATA / "comparison.json").read_text(encoding="utf8"))
freeze = json.loads((DATA / "freeze.json").read_text(encoding="utf8"))
case_map = {(c["task"], c["number"], c["occurrence"]): c for c in cmp_["cases"]}
TASK_LABEL = {
    1: "高中模拟卷 A · 4 页单栏",
    2: "高中模拟卷 B · 4 页单栏 + 跨页题",
    3: "竞赛加试卷 · 3 页单栏（含中文题号加试 1–4）",
    4: "高考卷 2002 · 2 页横版三栏",
    5: "高考卷 2012 · 2 页横版三栏",
}

THUMB_CACHE = {}


def thumb(rel_path, max_w=480, q=68):
    key = (rel_path, max_w, q)
    if key not in THUMB_CACHE:
        THUMB_CACHE[key] = b64(Image.open(DATA / rel_path), max_w, q)
    return THUMB_CACHE[key]


CSS = r"""
:root{--bg:#f3f4f7;--card:#fff;--ink:#1b1f27;--muted:#667085;--line:#e4e7ec;--blue:#245bdb;--blue-soft:#eef3ff;--blue-line:#bcd0ff;--green:#137a3d;--green-soft:#eaf8ef;--green-line:#bfe6cd;--red:#c02626;--red-soft:#fdeeee;--red-line:#f3c2c2;--amber:#a55a06;--amber-soft:#fff6e5;--amber-line:#f2d49b;--mono:"Cascadia Code","JetBrains Mono",Consolas,"Courier New",monospace}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.65 "PingFang SC","Microsoft YaHei","Segoe UI",system-ui,-apple-system,sans-serif}
.wrap{max-width:1240px;margin:0 auto;padding:28px 22px 70px}
header h1{margin:0;font-size:25px}
header p{margin:9px 0 0;color:#475467;font-size:13.5px;max-width:1090px}
code{font-family:var(--mono);font-size:.92em;background:#f1f3f7;border:1px solid var(--line);padding:1px 5px;border-radius:5px}
.stats{display:grid;grid-template-columns:repeat(6,minmax(0,1fr));gap:10px;margin-top:16px}
.stat{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:13px 14px}
.stat .v{font-size:24px;font-weight:750;letter-spacing:-.01em}
.stat .l{font-size:12px;color:var(--muted)}
.stat .s{font-size:11px;color:#98a2b3;margin-top:3px}
.stat.info .v{color:var(--blue)}.stat.ok .v{color:var(--green)}.stat.bad .v{color:var(--red)}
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
.bad-text{color:var(--red);font-weight:600}
.ok-text{color:var(--green);font-weight:600}
.mut{color:var(--muted)}
.mono{font-family:var(--mono);font-size:12px}
.pill{display:inline-block;font-size:11.5px;border-radius:999px;padding:2px 8px;border:1px solid;white-space:nowrap;margin:1px 2px 1px 0}
.pill.ok{color:var(--green);background:var(--green-soft);border-color:var(--green-line)}
.pill.bad{color:var(--red);background:var(--red-soft);border-color:var(--red-line)}
.pill.miss{color:var(--amber);background:var(--amber-soft);border-color:var(--amber-line)}
.pill.extra{color:#5b3ac7;background:#f2eeff;border-color:#d6c9fb}
.cause{border:1px solid var(--line);border-radius:14px;margin-top:10px;padding:12px 15px;background:#fbfcfe}
.cause.red{border-color:var(--red-line);background:var(--red-soft)}
.cause.amber{border-color:var(--amber-line);background:var(--amber-soft)}
.cause h3{margin:0 0 4px;font-size:14px;display:flex;align-items:center;gap:8px;flex-wrap:wrap}
.cause p{margin:0;font-size:12.8px;color:#344054;line-height:1.7}
.cause .cnt{font:600 11px var(--mono);background:#fff;border:1px solid var(--line);border-radius:999px;padding:1px 7px;color:#475467}
.taskblock{margin-top:20px}
.taskhead{display:flex;align-items:flex-start;justify-content:space-between;gap:12px;flex-wrap:wrap;margin-bottom:8px}
.taskhead h3{font-size:17px;margin:0}
.taskhead .note{font-size:12.5px;color:var(--muted);margin-top:3px}
.pages{display:grid;gap:12px}
.pages.two{grid-template-columns:repeat(2,minmax(0,1fr))}
.pages.four{grid-template-columns:repeat(4,minmax(0,1fr))}
.pagebox{background:#fbfcfe;border:1px solid var(--line);border-radius:12px;padding:8px}
.pagebox .cap{font-size:11.5px;color:var(--muted);margin-bottom:6px;display:flex;justify-content:space-between;gap:6px}
.pimg{position:relative;border-radius:7px;overflow:hidden;border:1px solid var(--line);line-height:0;background:#fff}
.pimg img{width:100%;height:auto;display:block}
.box{position:absolute;border:1.5px solid rgba(36,91,219,.85);background:rgba(36,91,219,.07);border-radius:2px}
.box.bad{border-color:rgba(192,38,38,.95);background:rgba(239,68,68,.12);border-style:dashed}
.box .tag{position:absolute;left:-1px;top:-15px;font:600 9.5px/14px var(--mono);background:var(--blue);color:#fff;padding:0 3px;border-radius:3px 3px 0 0;white-space:nowrap;line-height:14px}
.box.bad .tag{background:var(--red)}
.legend{display:flex;gap:14px;font-size:12px;color:var(--muted);margin:6px 0 8px;flex-wrap:wrap}
.legend i{display:inline-block;width:11px;height:11px;border-radius:3px;margin-right:5px;vertical-align:-1px}
.lg-ok{background:rgba(36,91,219,.12);border:1.5px solid rgba(36,91,219,.85)}
.lg-bad{background:rgba(239,68,68,.14);border:1.5px dashed rgba(192,38,38,.95)}
.qlist{display:flex;flex-direction:column;gap:10px;margin-top:10px}
.qcard{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:11px 14px}
.qcard.bad{border-color:var(--red-line);background:#fffafa}
.qtop{display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap;margin-bottom:5px}
.qtop .qid{font-weight:700;font-size:14px}
.qmeta{font-size:11.8px;color:#475467;line-height:1.8;margin-bottom:7px}
.qmeta .k{color:var(--muted)}
.qmeta code{font-size:10.8px}
.qimgs{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:10px}
.qimgs.one{grid-template-columns:1fr}
.pic{border:1px solid var(--line);border-radius:8px;overflow:hidden;background:#fff;line-height:0}
.pic .cap{font-size:11px;color:var(--muted);padding:5px 8px;border-bottom:1px solid var(--line);line-height:1.4;background:#fbfcfe}
.pic img{width:100%;height:auto;display:block}
.pic.empty{padding:16px 10px;font-size:12px;color:var(--muted);text-align:center;line-height:1.5}
.why{margin-top:8px;border-radius:10px;padding:8px 11px;font-size:12.6px;border:1px solid var(--red-line);background:var(--red-soft);color:#7c1d1d;line-height:1.65}
.why b{font-weight:700}
.qcard.bad .why{display:block}
a.jump{color:var(--blue);text-decoration:none}
.foot{margin-top:24px;font-size:12px;color:var(--muted);line-height:1.8}
.kv{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:6px 24px;font-size:12.8px}
.kv div{line-height:1.7}
@media (max-width:1000px){.stats{grid-template-columns:repeat(3,minmax(0,1fr))}.pages.four{grid-template-columns:repeat(2,minmax(0,1fr))}}
@media (max-width:720px){.stats{grid-template-columns:repeat(2,minmax(0,1fr))}.pages.two,.pages.four,.qimgs,.kv{grid-template-columns:1fr}}
"""

parts = []
parts.append('<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">')
parts.append("<title>A1-02 · OCR + 规则切题泛化能力验证</title>")
parts.append(f"<style>{CSS}</style></head><body><div class=\"wrap\">")

# header
parts.append("<header><h1>A1-02 · OCR + 规则切题泛化能力验证</h1>")
parts.append(
    f"<p>冻结的 v3 切题方案（<code>split_images.py</code>，SHA-256 <code>{esc(freeze['algorithm_sha256'][:16])}…</code>）"
    f"在 <b>clean_math_v1 开发集 5 个 Task / 15 张图</b>上的完整运行结果与逐题复核。"
    f"本轮不修改算法、不接入 LLM、不碰独立测试集。纯本地 RapidOCR + 像素/正则规则，总耗时 {freeze['total_seconds']:.1f}s（CPU）。</p>"
)
parts.append('<div class="stats">')
t = cmp_["total"]
stats = [
    ("info", "5 Task / 15 页", "输入规模", "4+4+3+2+2 页；含单栏/三栏/跨页"),
    ("info", str(t["reference_questions"]), "实际题目数量（参考）", f"实际分片数量 {t['reference_fragments']}"),
    ("bad", str(t["predicted_questions"]), "预测题目数量", f"预测分片数量 {t['predicted_fragments']}"),
    ("bad", f"-{t['missing']} / +{t['extra']}", "漏题 / 多题（按题号+出现序）", f"分片数差异 {t['predicted_fragments']-t['reference_fragments']:+d}"),
    ("ok", f"{t['ok_questions']}/{t['reference_questions']}", "逐题结构+内容通过", f"{t['ref_ok_rate']*100:.2f}%（以参考题数为分母）"),
    ("bad", str(t["bad_rows"]), "Bad Case 行数", "归入 5 类根因"),
]
for cls, v, l, s in stats:
    parts.append(f'<div class="stat {cls}"><div class="v">{v}</div><div class="l">{l}</div><div class="s">{s}</div></div>')
parts.append("</div></header>")

# summary table
parts.append('<section id="summary"><div class="sec-head"><span class="sec-no">01</span><h2>Task 数量与题数 / 分片数汇报</h2></div>')
parts.append('<p class="sec-desc">匹配口径：按「题号 + 同号出现序」配对；<b>content_mismatch</b> = 配对分片墨迹差异 &gt; 30px 或页序不符；'
             '若仅 IoU&lt;0.8 但墨迹差异 ≤30px（参考框带白边），标为 margin_only 不算 Bad Case。参考标注来自上游数据集（未人工逐题核准）。</p>')
parts.append('<div class="card"><table><thead><tr><th>Task</th><th>来源卷（source_id）</th><th class="num">页数</th><th>输入</th>'
             '<th class="num">实际题目数量</th><th class="num">实际分片数量</th><th class="num">预测题目数量</th><th class="num">预测分片数量</th>'
             '<th class="num">漏题</th><th class="num">多题</th><th class="num">内容/页序异常</th><th class="num">整题通过</th><th class="num">耗时 s</th></tr></thead><tbody>')
for task, gold, s in zip(pred, ref, cmp_["tasks"]):
    ti = task["task"]
    parts.append(
        f'<tr><td><b>Task {ti}</b><br><span class="mut" style="font-size:11.5px">{esc(TASK_LABEL[ti])}</span></td>'
        f'<td class="mono">{esc(s["source_id"])}</td><td class="num">{s["pages"]}</td>'
        f'<td class="mono" style="font-size:11px">{", ".join(esc(x) for x in task["images"])}</td>'
        f'<td class="num">{s["reference_questions"]}</td><td class="num">{s["reference_fragments"]}</td>'
        f'<td class="num"><b>{s["predicted_questions"]}</b></td><td class="num"><b>{s["predicted_fragments"]}</b></td>'
        f'<td class="num">{("<span class=bad-text>"+str(s["missing"])+"</span>") if s["missing"] else 0}</td>'
        f'<td class="num">{("<span class=bad-text>"+str(s["extra"])+"</span>") if s["extra"] else 0}</td>'
        f'<td class="num">{s["content_mismatch"] + s["page_sequence_mismatch"] + s["fragment_count_mismatch"]}</td>'
        f'<td class="num {"ok-text" if s["ok_questions"]==s["reference_questions"] else ""}">{s["ok_questions"]}/{s["reference_questions"]}</td>'
        f'<td class="num">{s["seconds"]:.1f}</td></tr>'
    )
parts.append(
    f'<tr class="total"><td>合计</td><td class="mut">5 卷</td><td class="num">{t["pages"]}</td><td class="mut">15 张</td>'
    f'<td class="num">{t["reference_questions"]}</td><td class="num">{t["reference_fragments"]}</td>'
    f'<td class="num">{t["predicted_questions"]}</td><td class="num">{t["predicted_fragments"]}</td>'
    f'<td class="num bad-text">{t["missing"]}</td><td class="num bad-text">{t["extra"]}</td>'
    f'<td class="num bad-text">{t["content_mismatch"] + t["page_sequence_mismatch"] + t["fragment_count_mismatch"]}</td>'
    f'<td class="num">{t["ok_questions"]}/{t["reference_questions"]}（{t["ref_ok_rate"]*100:.2f}%）</td><td class="num">{t["seconds"]:.1f}</td></tr>'
)
parts.append("</tbody></table>")
parts.append('<p style="margin:10px 2px 0;font-size:12.5px;color:#667085">补充：匹配上的 89 对中 fragment_count_mismatch=0（跨页/跨栏分片数均对齐：Task 2 第 6 题、Task 5 第 7 题均正确为 2 片），'
             '有 5 题仅参考框带白边导致 IoU 偏低（margin_only，墨迹完全一致），不计入 Bad Case。'
             '预测题目 92 = 89 匹配 + 3 多余；预测分片 94 = 参考 97 − 6 漏题分片 + 3 多余分片。</p>')
parts.append("</div></section>")

# freeze / persistence
parts.append('<section id="freeze"><div class="sec-head"><span class="sec-no">02</span><h2>算法冻结与持久化</h2></div>')
parts.append('<div class="card"><div class="kv">')
kv = [
    ("算法版本", f"v3 冻结副本 <code>scripts/A1-02/frozen/split_images.py</code>，SHA-256 <code>{esc(freeze['algorithm_sha256'])}</code>，算法文件字节未改，仅运行时把 OCR 缓存目录指到 <code>data/A1-02/ocr_cache</code>"),
    ("冻结时间", esc(freeze["frozen_at"])),
    ("运行环境", f"Python {esc(freeze['python'])} · onnxruntime {esc(freeze['onnxruntime'])} · numpy {esc(freeze['numpy'])} · Pillow {esc(freeze['pillow'])} · rapidocr_onnxruntime（本地 CPU）"),
    ("数据版本", f"clean_math_v1/dev，manifest SHA-256 <code>{esc(freeze['dataset_manifest_sha256'])}</code>；15 张输入图逐张核对 SHA-256 与 manifest 一致"),
    ("外部调用", "0 次（不使用 DeepSeek / 千问 / 任何外部 API）；仅本地 RapidOCR 推理"),
    ("独立测试集", "未读取、未运行 clean_math_v1/test 12 页"),
    ("产物", "<code>data/A1-02/predictions.json</code>、<code>reference.json</code>、<code>comparison.json</code>、<code>bad_cases.json</code>、<code>freeze.json</code>、<code>crops/</code>（predicted 92、reference 95）、<code>ocr_cache/</code>、<code>results/A1-02/index.html</code>、<code>report.md</code>、<code>sha256.json</code>"),
]
for k, v in kv:
    parts.append(f'<div><span class="k mut">{k}：</span>{v}</div>')
parts.append("</div></div></section>")

# bad cases
parts.append('<section id="badcases"><div class="sec-head"><span class="sec-no">03</span><h2>Bad Case 整理（15 行，归为 5 类根因）</h2></div>')
parts.append('<p class="sec-desc">按根因分组；每条可点击跳转到下方任务区的逐题卡片。下列坐标与 OCR 片段均来自本轮持久化数据。</p>')
ordered_causes = ["chart_decimal_labels", "non_arabic_numbering", "page_number_not_footer", "footer_ocr_missed", "no_flank_anchor"]
for code in ordered_causes:
    cause = cmp_["causes"][code]
    group_cases = [c for c in cmp_["cases"] if c["cause_code"] == code]
    cls = "red" if code in ("chart_decimal_labels", "no_flank_anchor") else "amber"
    parts.append(f'<div class="cause {cls}"><h3>{esc(cause["title"])} <span class="cnt">{cause["count"]} 行 · {len(group_cases)} 题号</span></h3>')
    parts.append(f'<p>{esc(cause["detail"])}</p>')
    links = []
    for c in group_cases:
        lbl = ",".join(c["labels"])
        links.append(f'<a class="jump" href="#case-{c["task"]}-{esc(c["number"])}-{c["occurrence"]}">Task {c["task"]} Q{c["number"]}{("#"+str(c["occurrence"]+1)) if c["occurrence"] else ""}</a> <span class="mut" style="font-size:11.5px">[{lbl}]</span>')
    parts.append('<p style="margin-top:6px;font-size:12px">涉及：' + "；".join(links) + "</p></div>")
parts.append("</section>")

# per task detail
parts.append('<section id="detail"><div class="sec-head"><span class="sec-no">04</span><h2>逐题复核：整页定位 + 每道题的预测/参考裁图</h2></div>')
parts.append('<p class="sec-desc">整页图上叠加的是 <code>predictions.json</code> 的框（蓝=通过；红虚线=该题进入 Bad Case 或为多余预测）；'
             '每题卡片左侧为自动裁图（多片已拼接），右侧为参考框裁图；“参考”图来自上游标注。通过题以蓝边展示，Bad Case 以红底卡片展示并给出根因。</p>')
for task, gold, s in zip(pred, ref, cmp_["tasks"]):
    ti = task["task"]
    g, go = grouped(gold["questions"])
    p, po = grouped(task["questions"])
    keys = list(dict.fromkeys(go + po))
    parts.append(f'<div class="taskblock" id="task{ti}"><div class="taskhead">')
    parts.append(f'<div><h3>Task {ti} · {esc(s["source_id"])}</h3><div class="note">{esc(TASK_LABEL[ti])} · 参考 {s["reference_questions"]} 题/{s["reference_fragments"]} 片 · 预测 {s["predicted_questions"]} 题/{s["predicted_fragments"]} 片 · 通过 {s["ok_questions"]}/{s["reference_questions"]}</div></div>')
    status_counts = []
    parts.append('</div><div class="legend"><span><i class="lg-ok"></i>通过 / 仅白边差异</span><span><i class="lg-bad"></i>Bad Case 或多余预测</span></div>')

    # pages overlay
    imgs = task["images"]
    n = len(imgs)
    cls = "four" if n >= 3 else ("two" if n == 2 else "")
    parts.append(f'<div class="pages {cls}">')
    # map predicted question id -> bad?
    bad_pred_ids = set()
    for key in keys:
        c = case_map.get((ti, key[0], key[1]))
        q = p.get(key)
        if c and q:
            bad_pred_ids.add(q["id"])
    for pi, name in enumerate(imgs, 1):
        im = Image.open(DATA / "input" / name)
        W, H = im.size
        ov = []
        for q in task["questions"]:
            isbad = q["id"] in bad_pred_ids
            for f in q["fragments"]:
                if f["page"] != pi:
                    continue
                b = f["bbox"]
                ov.append(f'<div class="box {"bad" if isbad else ""}" style="left:{b[0]/W*100:.2f}%;top:{b[1]/H*100:.2f}%;width:{(b[2]-b[0])/W*100:.2f}%;height:{(b[3]-b[1])/H*100:.2f}%"><span class="tag">Q{esc(q["number"])}</span></div>')
        maxw = 1000 if W > H else 620
        parts.append(
            f'<div class="pagebox"><div class="cap"><span>{esc(name)}</span><span>{W}×{H}</span></div>'
            f'<div class="pimg"><img src="{b64(im, maxw, 70)}" alt="{esc(name)}">{"".join(ov)}</div></div>'
        )
    parts.append("</div>")

    parts.append('<div class="qlist">')
    for key in keys:
        r, q = g.get(key), p.get(key)
        c = case_map.get((ti, key[0], key[1]))
        bad = c is not None
        anchor = f' id="case-{ti}-{esc(key[0])}-{key[1]}"' if bad else ""
        badges = ""
        if c:
            for lbl in c["labels"]:
                bcls = {"missing": "miss", "extra": "extra"}.get(lbl, "bad")
                badges += f'<span class="pill {bcls}">{lbl}</span>'
            badges += f'<span class="pill bad">{esc(c["cause_code"])}</span>'
        else:
            badges += '<span class="pill ok">ok</span>'
        # meta
        def frag_str(obj):
            if not obj:
                return "—"
            bits = []
            for f in obj["fragments"]:
                col = f'·c{f["column"]}' if "column" in f else ""
                bits.append(f'p{f["page"]}{col}·<code>{[int(x) for x in f["bbox"]]}</code>')
            return " + ".join(bits)
        meta = f'<span class="k">参考：</span>Q{esc(key[0])} {frag_str(r)} &nbsp;|&nbsp; <span class="k">预测：</span>' + (f'id #{q["id"]} · Q{esc(q["number"])} {frag_str(q)}' if q else "无")
        if c and c["metrics"]:
            mm = "；".join(f'分片{m["pair"]}: IoU {m["iou"]:.2f}，漏墨 {m["miss_px"]}px(>{m["miss_frac"]*100:.1f}%)，多墨 {m["extra_px"]}px' for m in c["metrics"])
            meta += f'<br><span class="k">度量：</span>{esc(mm)}'
        # images
        pred_html = (f'<div class="pic"><div class="cap">自动裁图 · {esc(q["full_image"].split("/")[-1])}</div><img src="{thumb(q["full_image"], 640 if bad else 480, 72 if bad else 66)}" alt="pred"></div>') if q else '<div class="pic empty">无预测记录（missing）</div>'
        ref_html = (f'<div class="pic"><div class="cap">参考裁图 · {esc(r["full_image"].split("/")[-1])}</div><img src="{thumb(r["full_image"], 640 if bad else 480, 72 if bad else 66)}" alt="ref"></div>') if r else '<div class="pic empty">无参考记录（extra）</div>'
        one = " one" if (not q or not r) else ""
        parts.append(f'<div class="qcard {"bad" if bad else ""}"{anchor}>')
        occ_txt = f'（同号第 {key[1]+1} 次出现）' if str(key[0]) in ([k[0] for k in keys if k[1] > 0] or []) and key[1] > 0 else ""
        parts.append(f'<div class="qtop"><div class="qid">第 {esc(key[0])} 题{occ_txt}</div><div>{badges}</div></div>')
        parts.append(f'<div class="qmeta">{meta}</div>')
        parts.append(f'<div class="qimgs{one}">{pred_html}{ref_html}</div>')
        if bad:
            parts.append(f'<div class="why"><b>Bad Case 归因 · {esc(c["cause_code"])}：</b>{esc(c["cause_title"])}。{esc(c["cause_detail"])}</div>')
        parts.append("</div>")
    parts.append("</div></div>")
parts.append("</section>")

parts.append('<div class="foot">数据与脚本位置：<code>project/jsxst/data/A1-02/</code>（predictions.json / reference.json / comparison.json / bad_cases.json / freeze.json / crops / ocr_cache）、'
             '<code>project/jsxst/scripts/A1-02/</code>（frozen/split_images.py、run_a1_02.py、evaluate_a1_02.py、build_report_a1_02.py）、'
             '<code>project/jsxst/results/A1-02/</code>（index.html、report.md、sha256.json）。本页由持久化数据只读生成；算法、LLM、独立测试集均未改动/调用。</div>')
parts.append("</div></body></html>")

OUT.mkdir(parents=True, exist_ok=True)
(OUT / "index.html").write_text("".join(parts), encoding="utf8")
print("written", OUT / "index.html", (OUT / "index.html").stat().st_size)
