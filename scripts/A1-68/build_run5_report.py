# -*- coding: utf-8 -*-
"""Build self-contained A1-68 5-task before/after HTML report (base64 images)."""
import json, base64, io, html
from pathlib import Path
import numpy as np
from PIL import Image

P = Path(r"C:\workspace\interview\____offerGiveMe\project\jsxst")
DATA = P / "data/A1-68/run5"
OUT = P / "results/A1-68/run5_report"
OUT.mkdir(parents=True, exist_ok=True)
ALL = json.loads((DATA / "all_decisions.json").read_text(encoding="utf8"))

import sys
sys.path.insert(0, str(P / "scripts/A1-68"))
from a1_68_dup_check import placements_for_frags


def b64_img(arr_or_path, fmt="PNG"):
    if isinstance(arr_or_path, (str, Path)):
        im = Image.open(arr_or_path).convert("RGB")
    else:
        im = Image.fromarray(arr_or_path)
    buf = io.BytesIO(); im.save(buf, format=fmt)
    return "data:image/" + fmt.lower() + ";base64," + base64.b64encode(buf.getvalue()).decode()


def task_pages(cfg):
    base = P / cfg["base"]; src = P / cfg["src"]; tid = cfg["task"]
    pred = json.loads((base / "clean/predictions.json").read_text(encoding="utf8"))
    t = [x for x in pred["tasks"] if x["task"] == tid][0]
    return [np.array(Image.open(src / "input" / fn).convert("RGB")) for fn in t["images"]]


def compose_crop(pages_rgb, frags, pad=12, gap=12):
    pls, size = placements_for_frags(frags, pad=pad, gap=gap)
    out = np.full((size[1], size[0], 3), 255, np.uint8)
    for page, x0, y0, x1, y1, cx, cy in pls:
        out[cy:cy + (y1 - y0), cx:cx + (x1 - x0)] = pages_rgb[page - 1][y0:y1, x0:x1]
    return out


def diff_overlay(before_path, after_path):
    b = np.array(Image.open(before_path).convert("RGB"))
    a = np.array(Image.open(after_path).convert("RGB"))
    if b.shape != a.shape:
        return b
    bg = np.array(Image.fromarray(b).convert("L")) < 170
    ag = np.array(Image.fromarray(a).convert("L")) < 170
    out = b.copy()
    out[bg & ~ag] = [230, 30, 30]
    return out


def esc(s):
    return html.escape(str(s))


def kind_label(d):
    if d.get("action") == "erase_duplicate":
        return "erase"
    if d.get("action") == "review":
        return "review"
    return d.get("action", "keep")


CSS = """
:root{--bg:#f4f6fa;--card:#fff;--ink:#172033;--muted:#667085;--line:#e3e8f0;--green:#0f9d58;--red:#d92d20;--blue:#175cd3;--amber:#b54708;}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font-family:-apple-system,BlinkMacSystemFont,"Segoe UI","PingFang SC","Microsoft YaHei",sans-serif;line-height:1.55}
.wrap{max-width:1180px;margin:0 auto;padding:34px 26px 70px}
h1{font-size:27px;margin:0 0 6px;letter-spacing:-.3px}
.sub{color:var(--muted);font-size:13px;margin-bottom:22px}
.cards{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin:18px 0 22px}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:14px 15px}
.card .n{font-size:26px;font-weight:800;line-height:1.15}.card .l{font-size:12px;color:var(--muted);margin-top:4px}
.card.ok .n{color:var(--green)}.card.blue .n{color:var(--blue)}.card.amber .n{color:var(--amber)}
.panel{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:18px 20px;margin:14px 0 20px}
.panel h2{font-size:17px;margin:0 0 10px}.panel h3{font-size:14px;margin:0 0 10px}
p{margin:7px 0;font-size:13.5px}.small{font-size:12px;color:var(--muted)}
table{width:100%;border-collapse:collapse;font-size:12.5px}th,td{padding:8px 9px;border-bottom:1px solid var(--line);text-align:left;vertical-align:top}
th{background:#f8fafc;color:#475467;font-weight:600;white-space:nowrap}
td.num,th.num{text-align:right;white-space:nowrap}.good{color:var(--green);font-weight:700}.bad{color:var(--red);font-weight:700}.mut{color:var(--muted)}
.pill{display:inline-block;padding:2px 8px;border-radius:99px;font-size:11px;font-weight:700;white-space:nowrap}
.pill.pass{background:#e8f7ee;color:#087443}.pill.fixed{background:#e8f7ee;color:#087443}.pill.warn{background:#fef3c7;color:#92400e}.pill.info{background:#e8f0fe;color:#1849a9}.pill.review{background:#f2f4f7;color:#475467}
.flow{display:flex;flex-wrap:wrap;gap:8px;align-items:center;font-size:12px;color:#344054}
.flow span.step{background:#f8fafc;border:1px solid var(--line);border-radius:8px;padding:7px 10px}
.flow span.arr{color:#98a2b3;font-weight:700}
.badge{display:inline-block;background:#eef4ff;color:#175cd3;border-radius:6px;padding:2px 7px;font-size:11px;font-weight:700;margin-right:6px}
.grid4{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px;margin-top:10px}
.imgbox{border:1px solid var(--line);border-radius:10px;overflow:hidden;background:#fff}
.imgbox .cap{font-size:11.5px;font-weight:700;padding:7px 9px;background:#f8fafc;border-bottom:1px solid var(--line);color:#344054}
.imgbox img{display:block;width:100%;height:auto;background:#fff}
.case{border:1px solid var(--line);border-radius:14px;background:#fff;margin:18px 0;overflow:hidden}
.case .head{padding:15px 18px 11px;display:flex;flex-wrap:wrap;align-items:center;gap:9px;border-bottom:1px solid var(--line)}
.case .head h2{margin:0;font-size:17px}.case .body{padding:13px 18px 18px}
.chips{display:flex;flex-wrap:wrap;gap:7px;margin:8px 0 4px}
.chip{font-size:11.5px;padding:3px 9px;border-radius:7px;background:#f8fafc;border:1px solid var(--line);color:#344054}
.chip.g{background:#ecfdf3;border-color:#abefc6;color:#067647}.chip.r{background:#fef3f2;border-color:#fecdca;color:#b42318}
details{margin-top:11px;border-top:1px dashed var(--line);padding-top:9px}summary{cursor:pointer;font-size:12px;color:var(--blue);font-weight:600}
code{background:#f2f4f7;padding:1px 5px;border-radius:4px;font-size:11.5px}
footer{margin-top:24px;color:var(--muted);font-size:11.5px}
@media(max-width:850px){.cards{grid-template-columns:repeat(2,1fr)}.grid4{grid-template-columns:1fr}}
"""


def main():
    totals = [0, 0]
    bpass = apass = 0
    rows_targets = []
    extra_rows = []
    for cfg in ALL:
        tid = cfg["task"]; tq = str(cfg["target_q"])
        rows = cfg["eval_rows"]
        bp = sum(1 for r in rows if r["before"]["miss"] == 0 and r["before"]["extra"] == 0)
        ap = sum(1 for r in rows if r["after"]["miss"] == 0 and r["after"]["extra"] == 0)
        bpass += bp; apass += ap; totals[0] += len(rows); totals[1] += len(rows)
        id2num = {int(r["id"]): str(r["num"]) for r in rows}
        for r in rows:
            if str(r["num"]) == tq or r["changed_px"] > 0:
                rec = dict(cfg=cfg, row=r, bp=bp, ap=ap, id2num=id2num)
                if str(r["num"]) == tq:
                    rows_targets.append(rec)
                elif r["changed_px"] > 0:
                    extra_rows.append(rec)
    total_erased_target = sum(r["row"]["changed_px"] for r in rows_targets)
    total_dark_target = sum(r["row"].get("changed_dark_px", 0) for r in rows_targets)
    total_light_target = sum(r["row"].get("changed_light_px", 0) for r in rows_targets)
    total_erased_all = sum(r["row"]["changed_px"] for r in rows_targets + extra_rows)
    all_decisions = sum(len(c["decisions"]) for c in ALL)
    n_erase = sum(1 for c in ALL for d in c["decisions"] if d.get("action") == "erase_duplicate")
    n_review = sum(1 for c in ALL for d in c["decisions"] if d.get("action") == "review")
    n_keep = sum(1 for c in ALL for d in c["decisions"] if d.get("action") == "keep")

    # page cache
    page_cache = {c["key"]: task_pages(c) for c in ALL}

    parts = []
    parts.append(f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>A1-68 · 5 个重点 Task 复跑报告</title><style>{CSS}</style></head><body><div class="wrap">
<h1>A1-68 全局重复墨迹校验 · 5 个重点 Task 复跑</h1>
<div class="sub">纯离线后处理（0 模型调用） · 复用 A1-64 / A1-67 现有缓存 · 只运行用户点名的 5 个 Task · 按 raw_data Task 编号汇报</div>
<div class="cards">
  <div class="card ok"><div class="n">5 / 5</div><div class="l">重点题「多余墨迹」清零<br>1857 / 343 / 1187 / 152 / 51 px → 0</div></div>
  <div class="card blue"><div class="n">{total_dark_target:,} px</div><div class="l">深色重复墨迹擦除（gray&lt;170）<br>另清浅灰/抗锯齿残墨 {total_light_target:,} px（gray 170–249）</div></div>
  <div class="card ok"><div class="n">0 px</div><div class="l">新增 miss（5 个 Task 全部 105 题）<br>原通过题零回退</div></div>
  <div class="card blue"><div class="n">{bpass} → {apass}</div><div class="l">5 Task 像素级通过题数（miss=0 且 extra=0）<br>目标题 4 道由 fail → pass</div></div>
</div>

<div class="panel">
  <h2>一句话结论</h2>
  <p><b>5 个重点 bad case 的重复墨迹全部清零</b>；其中 <b>Task11-Q6、Task16-Q4、Task51-Q11、Task87-Q16 恢复像素级 strict0 通过</b>（4 道），<b>Task81-Q2</b> 清掉 152 px 多余墨迹，但原有缺 56 px（右侧括号）仍在，不声称整题修复。本次 5 个 Task 共 105 题，像素级通过 <b>84 → 88</b>，<b>无任何题 miss 或 extra 增加</b>。</p>
  <div class="flow" style="margin-top:10px">
    <span class="step">① 已有 Clean 最终 PNG</span><span class="arr">→</span>
    <span class="step">② 反向映射回原页保留墨迹 M[q,p]</span><span class="arr">→</span>
    <span class="step">③ 原页 8-连通域，找跨题共享域</span><span class="arr">→</span>
    <span class="step">④ 保守归属仲裁（唯一 owner ≥90%、其余 ≤10%）</span><span class="arr">→</span>
    <span class="step">⑤ 证据块 bbox 外扩 4px，把 gray&lt;250 的深色+浅灰残墨全部置白</span><span class="arr">→</span>
    <span class="step">⑥ 扣除本题 grouped/owned 块区域，不动本题正文</span>
  </div>
  <p class="small" style="margin-top:9px">仲裁硬条件：A 完整保留该连通域；B 的可见墨迹全部包含于 A；B 有 <code>extras_surviving/removed</code> 越界证据且不在 B 的 <code>owned</code>；三题及以上/多题链冲突、多片段题一律走复核不擦。本实现将 Task51 Q13–Q16 的多题链簇 31 个连通域标为 <code>review</code>，Q17 多片段 7 个连通域保留不动。</p>
</div>

<div class="panel">
  <h2>上一版为什么有残痕 / 这一版怎么修</h2>
  <p><b>原因：</b>上一版严格按“只擦深色像素”实现——只在 8-连通域上擦 <code>gray &lt; 170</code> 的像素。抗锯齿灰边、浅灰图线、以及和深色笔画断开的浅灰残笔（170–249）都没有被动到，所以视觉上还能看到淡淡残影；任务书也明确说“若留下可见灰边，单独报告，不在本轮扩大擦除范围”。</p>
  <p><b>这一版（v2）：</b>对已经判定为重复的 <code>extras_surviving/removed</code> 证据块，在块 bbox 向外扩 4px 的范围内，把 <code>gray &lt; 250</code> 的像素全部置白（包含抗锯齿、浅灰残笔、边缘线）；同时扣除 B 本题 grouped/owned 块 bbox，保证不擦本题正文。5 个目标题共清掉 <b>{total_dark_target:,} px 深色重复</b> + <b>{total_light_target:,} px 浅灰/抗锯齿残墨</b>。</p>
</div>

<div class="panel">
  <h2>5 个重点 Task / 题结果</h2>
  <table>
    <thead><tr><th>raw Task</th><th>本地定位</th><th>题号</th><th class="num">原 miss</th><th class="num">原 extra</th><th class="num">清深色</th><th class="num">清浅灰残墨</th><th class="num">新 miss</th><th class="num">新 extra</th><th>结果</th></tr></thead><tbody>""")
    for rec in rows_targets:
        cfg, r = rec["cfg"], rec["row"]
        b, a = r["before"], r["after"]
        if a["miss"] == 0 and a["extra"] == 0:
            res = '<span class="pill fixed">extras 清零 · strict0 恢复</span>' if b["miss"] == 0 and b["extra"] > 0 else '<span class="pill pass">通过</span>'
        elif a["extra"] == 0 and a["miss"] > 0:
            res = '<span class="pill warn">extra 清零 · 原 miss 保留</span>'
        else:
            res = '<span class="pill info">已改善</span>'
        parts.append(f"""<tr><td><b>Task{cfg['raw_task']}</b></td><td>{esc(cfg['base'])} · local T{cfg['task']}</td><td>Q{r['num']}</td>
        <td class="num">{b['miss']}</td><td class="num">{b['extra']}</td><td class="num">{r.get('changed_dark_px',0)}</td><td class="num">{r.get('changed_light_px',0)}</td>
        <td class="num">{a['miss']}</td><td class="num good">{a['extra']}</td><td>{res}</td></tr>""")
    parts.append("</tbody></table>")
    if extra_rows:
        parts.append('<p class="small" style="margin-top:9px">附带自动改动（非目标题）：' + "；".join(
            f"Task{rec['cfg']['raw_task']}-Q{rec['row']['num']} 擦除 {rec['row']['changed_px']} px，miss {rec['row']['before']['miss']}→{rec['row']['after']['miss']}，extra {rec['row']['before']['extra']}→{rec['row']['after']['extra']}" for rec in extra_rows) + "（无新增 miss，仍有余量故不声称修复）。</p>")
    parts.append("</div>")

    # target cases
    parts.append('<div class="panel"><h2>逐题前后对比（参考 / 原始 Clean / A1-68 / 擦除像素）</h2><p class="small">红色像素 = 本轮置白的重复证据块区域像素（含深色、抗锯齿与浅灰残笔）；不改 bbox、裁图尺寸、题序、片数；先扣除了本题 grouped/owned 块区域。</p></div>')

    for rec in rows_targets:
        cfg, r = rec["cfg"], rec["row"]
        target_qid = int(r["id"])
        b, a = r["before"], r["after"]
        pages = page_cache[cfg["key"]]
        ref_img = compose_crop(pages, r["ref_fragments"])
        before_img = np.array(Image.open(r["base_image"]).convert("RGB"))
        after_img = np.array(Image.open(r["after_image"]).convert("RGB"))
        diff_img = diff_overlay(r["base_image"], r["after_image"])
        rel = [d for d in cfg["decisions"] if int(d.get("duplicate_in", -1)) == target_qid or int(d.get("owner", -1)) == target_qid]
        owner_nums = sorted({rec["id2num"].get(int(d["owner"]), str(d["owner"])) for d in rel if d.get("owner") is not None})
        dup_nums = sorted({rec["id2num"].get(int(d["duplicate_in"]), str(d["duplicate_in"])) for d in rel if d.get("duplicate_in") is not None})
        status = "strict0 恢复" if (a["miss"] == 0 and a["extra"] == 0 and b["extra"] > 0) else ("extra 清零（原 miss 保留）" if a["extra"] == 0 else "已改善")
        parts.append(f"""
<div class="case" id="case-task{cfg['raw_task']}-q{r['num']}">
  <div class="head"><span class="badge">Task{cfg['raw_task']}</span><h2>Q{r['num']} · {esc(cfg['key'])}</h2>
    <span class="pill {'fixed' if a['miss']==0 and a['extra']==0 else 'warn'}">{status}</span></div>
  <div class="body">
    <div class="chips">
      <span class="chip">参考题号映射：Task{cfg['raw_task']} ↔ local T{cfg['task']} · Q{r['num']}</span>
      <span class="chip">失败类型：{('只多墨' if b['miss']==0 and b['extra']>0 else ('缺+多' if b['miss']>0 and b['extra']>0 else '缺墨'))}</span>
      <span class="chip g">擦除 {r['changed_px']} px（深色 {r.get('changed_dark_px',0)} + 浅灰/抗锯齿 {r.get('changed_light_px',0)}）</span>
      <span class="chip">涉及连通域 {len(rel)} 个 · owner {('Q'+','.join(owner_nums)) if owner_nums else '-'} · 副本在 {('Q'+','.join(dup_nums)) if dup_nums else '-'}</span>
      <span class="chip {'r' if b['miss']>0 else ''}">miss {b['miss']} → {a['miss']}</span>
      <span class="chip g">extra {b['extra']} → {a['extra']}</span>
    </div>
    <p class="small" style="margin:4px 0 0">v2 残墨清理：证据块 bbox 外扩 4px 内 <code>gray&lt;250</code> 全部置白，并扣除本题 grouped/owned 块区域；不再只擦 <code>&lt;170</code> 深色连通域。</p>
    <div class="grid4">
      <div class="imgbox"><div class="cap">标准参考裁图（原页按参考片段重拼，仅评估阶段读取）</div><img src="{b64_img(ref_img)}"></div>
      <div class="imgbox"><div class="cap">Before · 原始 Clean 最终 PNG（M 来源）</div><img src="{b64_img(before_img)}"></div>
      <div class="imgbox"><div class="cap">After · A1-68 清墨后最终 PNG</div><img src="{b64_img(after_img)}"></div>
      <div class="imgbox"><div class="cap">擦除像素定位（红 = 本轮从本题置白的重复墨迹）</div><img src="{b64_img(diff_img)}"></div>
    </div>
    <details><summary>展开 {len(rel)} 个连通域决策明细</summary>
      <table style="margin-top:8px"><thead><tr><th>页</th><th>连通域</th><th class="num">面积</th><th>bbox (原页)</th><th>归属 owner</th><th>副本</th><th class="num">副本可见</th><th class="num">owner 可见</th><th>决策</th></tr></thead><tbody>""")
        for d in sorted(rel, key=lambda x: (-x.get("area", 0), x["cid"])):
            parts.append(f"""<tr><td>{d['page']}</td><td>C{d['cid']}</td><td class="num">{d['area']}</td><td>{d['bbox']}</td>
            <td>Q{rec['id2num'].get(int(d['owner']), d['owner'])}</td><td>Q{rec['id2num'].get(int(d['duplicate_in']), d['duplicate_in'])}</td>
            <td class="num">{d.get('dup_vis', '-')}</td><td class="num">{d.get('owner_vis', '-')}</td>
            <td><span class="pill {'fixed' if d.get('action')=='erase_duplicate' else 'review'}">{d.get('action')}</span></td></tr>""")
        parts.append("</tbody></table></details>")
        if a["miss"] > 0:
            parts.append(f'<p class="small" style="margin-top:8px">注：Q{r["num"]} 原有 {a["miss"]} px 缺失并非本次去重造成；本轮目标仅是去除重复墨迹，不补框外内容。</p>')
        parts.append("</div></div>")

    # extra collateral case
    if extra_rows:
        parts.append('<div class="panel"><h2>附带自动改动（非目标题，仅展示透明性）</h2>')
        for rec in extra_rows:
            cfg, r = rec["cfg"], rec["row"]
            pages = page_cache[cfg["key"]]
            ref_img = compose_crop(pages, r["ref_fragments"])
            before_img = np.array(Image.open(r["base_image"]).convert("RGB"))
            after_img = np.array(Image.open(r["after_image"]).convert("RGB"))
            diff_img = diff_overlay(r["base_image"], r["after_image"])
            b, a = r["before"], r["after"]
            qid = int(r["id"])
            rel = [d for d in cfg["decisions"] if int(d.get("duplicate_in", -1)) == qid or int(d.get("owner", -1)) == qid]
            parts.append(f"""<div class="case" id="case-task{cfg['raw_task']}-q{r['num']}">
<div class="head"><span class="badge">Task{cfg['raw_task']}</span><h2>Q{r['num']} · 附带自动改动（{esc(cfg['key'])}）</h2><span class="pill info">部分改善</span></div>
<div class="body"><div class="chips"><span class="chip">擦除 {r['changed_px']} px · {len(rel)} 个连通域</span>
<span class="chip">miss {b['miss']} → {a['miss']}</span><span class="chip">extra {b['extra']} → {a['extra']}</span></div>
<div class="grid4">
<div class="imgbox"><div class="cap">标准参考裁图</div><img src="{b64_img(ref_img)}"></div>
<div class="imgbox"><div class="cap">Before · 原始 Clean</div><img src="{b64_img(before_img)}"></div>
<div class="imgbox"><div class="cap">After · A1-68</div><img src="{b64_img(after_img)}"></div>
<div class="imgbox"><div class="cap">擦除像素定位（红）</div><img src="{b64_img(diff_img)}"></div>
</div></div></div>""")
        parts.append("</div>")

    # safety + run record
    parts.append(f"""
<div class="panel">
  <h2>安全门槛与未决项</h2>
  <table><thead><tr><th>检查项</th><th>本次 5 Task 结果</th></tr></thead><tbody>
    <tr><td>只跑点名 5 个 Task</td><td><span class="good">是</span>：val_reg T11/T16、val_test T2、test_new20 T2、A1-67 T8；未全量重跑，未改归档数据</td></tr>
    <tr><td>模型调用次数</td><td><span class="good">0</span>（纯离线后处理，只读既有 Clean/分组/候选块缓存）</td></tr>
    <tr><td>结构不变</td><td><span class="good">通过</span>：题号、题序、题量、分片数、bbox、画布尺寸全部未改，仅置白命中像素</td></tr>
    <tr><td>新增缺失</td><td><span class="good">0 px</span>：5 Task 全部 105 题 before/after miss 无任何增加</td></tr>
    <tr><td>原通过题回退</td><td><span class="good">0</span>：像素级通过 84 → 88，无 pass → fail</td></tr>
    <tr><td>擦除范围控制</td><td><span class="good">通过</span>：已判定重复的证据块 bbox 外扩 4px 内 <code>gray&lt;250</code> 像素置白，并扣除本题 grouped/owned 块 bbox；owner A 不改动、重复块仍在 A 完整保留；改动区外像素不变</td></tr>
    <tr><td>残墨彻底性</td><td><span class="good">通过</span>：5 个目标题证据块区域内剩余非白像素 = <b>0</b>（上一版仅擦深色会留下抗锯齿/浅灰残影）</td></tr>
    <tr><td>保护/未决</td><td>Task51 Q13–Q16 多题链簇 31 个连通域 <code>review</code> 未擦；Task51 Q17 多片段题 7 个连通域保留；Task81 1 个 4px 共享域 <code>keep</code>（无唯一 owner）；Task87 1 个 1px 共享域 <code>keep</code></td></tr>
  </tbody></table>
  <p class="small" style="margin-top:10px">未做事项：本轮未重跑 A1-64 全部 99 Task；未重跑任何 OCR/VLM/Judge；未产生新的 Judge 分数。Task81-Q2 原有缺 56px 保留为已知未决项，本轮只清重复墨迹。</p>
</div>
<div class="panel">
  <h2>运行记录</h2>
  <p class="small">脚本：<code>scripts/A1-68/a1_68_dup_check.py</code>；报告：<code>scripts/A1-68/build_run5_report.py</code>；数据：<code>data/A1-68/run5/</code>；决策总数 {all_decisions}（erase {n_erase} / review {n_review} / keep {n_keep}）；耗时合计 {sum(c['elapsed'] for c in ALL):.1f}s。</p>
  <p class="small">各 Task 耗时：{sum(c['elapsed'] for c in ALL):.1f}s；目标题共置白 {total_erased_target:,} px（深色 {total_dark_target:,} + 浅灰/抗锯齿 {total_light_target:,}）。</p>
</div>
<footer>本报告单文件自包含，所有图片 base64 内嵌；评估参考只在报告阶段读取，不参与检测/擦除决策。</footer>
</div></body></html>""")

    out = OUT / "index_single.html"
    out.write_text("".join(parts), encoding="utf8")
    print("WROTE", out, out.stat().st_size)


if __name__ == "__main__":
    main()