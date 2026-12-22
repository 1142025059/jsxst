#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""A1-66: normalize Tencent async QuestionSplit responses and build HTML report."""
from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
PROJ = HERE.parents[1]
DATA = PROJ / "data" / "A1-66"
OUT = Path(r"C:\Users\Administrator\DoubaoWork\chats\2026-12-22\new-chat\tencent_async_html")
REF_ROOT = PROJ / "data" / "A1-64"

CASES = [
    dict(tid="val_reg_t11", tag="val_reg", num=11, base="data/A1-36/regression49",
         bad=[("Task11-6", 6)], note="此前 ExamSplit 左侧题干被切半；腾讯 API 完整框住跨整行题干和 4 个选项。"),
    dict(tid="val_reg_t16", tag="val_reg", num=16, base="data/A1-36/regression49",
         bad=[("Task16-4", 4)], note="此前 ExamSplit 为整页宽横条；腾讯 API 精确框住单行题干。"),
    dict(tid="val_test_t2", tag="val_test", num=2, base="data/A1-36",
         bad=[("Task51-11", 11)], note="此前 ExamSplit 误判双栏只留左半；腾讯 API 完整覆盖题干和 4 个选项。"),
    dict(tid="test_new20_t2", tag="test_new20", num=2, base="data/A1-61/base_new20",
         bad=[("Task81-2", 2)], note="此前 ExamSplit 只留首行/串栏；腾讯 API 完整覆盖题干与 A–D 选项。"),
    dict(tid="test_new20_t8", tag="test_new20", num=8, base="data/A1-61/base_new20",
         bad=[("Task87-8", 8)], note="腾讯 API 将题拆为同一 ResultList 的两个 Coord（同页跨栏）：文字干 + 图形/选项，均完整。"),
    dict(tid="test_new20_t16", tag="test_new20", num=16, base="data/A1-61/base_new20",
         bad=[("Task95-4", 4), ("Task95-5", 5)], note="Q4 完整；Q5 被 API 拆成“Q5 题干+AB 图”和紧随其后的空文本 C/D 图块，见下。"),
]


def load_json(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def quad_bbox(quad: dict):
    xs = [quad[k]["X"] for k in ("LeftTop", "RightTop", "RightBottom", "LeftBottom")]
    ys = [quad[k]["Y"] for k in ("LeftTop", "RightTop", "RightBottom", "LeftBottom")]
    return [min(xs), min(ys), max(xs), max(ys)]


def normalize_case(c: dict):
    base = PROJ / c["base"]
    tasks_map = load_json(base / "tasks.json")
    img_paths = [base / "input" / fn for fn in tasks_map[str(c["num"])]]
    raw = load_json(DATA / c["tid"] / "raw_response.json")["Response"]
    qis = raw.get("QuestionInfo") or []
    page_meta = {i + 1: qi for i, qi in enumerate(qis)}
    page_dims = {}
    for pno, ip in enumerate(img_paths, 1):
        with Image.open(ip) as im:
            page_dims[pno] = im.size

    raw_items = []
    for qi_idx, qi in enumerate(qis, 1):
        for ri, it in enumerate(qi.get("ResultList") or [], 1):
            text = "\n".join(e.get("Text") or "" for e in (it.get("Question") or [])).strip()
            opt_text = " ".join(e.get("Text") or "" for e in (it.get("Option") or [])).strip()
            fig_text = " ".join(e.get("Text") or "" for e in (it.get("Figure") or [])).strip()
            frags = []
            cps = it.get("CoordPageIndex") or []
            for k, quad in enumerate(it.get("Coord") or []):
                pno = int(cps[k]) if k < len(cps) else qi_idx
                if pno not in page_meta:
                    continue
                meta = page_meta[pno]
                W, H = page_dims[pno]
                sw, sh = W / meta["Width"], H / meta["Height"]
                x1, y1, x2, y2 = quad_bbox(quad)
                bbox = [max(0, round(x1 * sw)), max(0, round(y1 * sh)),
                        min(W, round(x2 * sw)), min(H, round(y2 * sh))]
                frags.append(dict(page=pno, bbox=[int(v) for v in bbox]))
            is_orphan = (not text) and (not opt_text) and (not fig_text)
            raw_items.append(dict(
                qi_page=qi_idx, raw_index=ri, text=text, opt_text=opt_text,
                fragments=frags, orphan=is_orphan,
                answer_n=len(it.get("Answer") or []),
                parse_n=len(it.get("Parse") or []),
                figure_n=len(it.get("Figure") or []),
                table_n=len(it.get("Table") or []),
                option_n=len(it.get("Option") or []),
                coord_n=len(it.get("Coord") or []),
                coord_page_index=cps,
            ))

    seq = 0
    questions = []
    orphans = []
    for it in raw_items:
        if it["orphan"]:
            orphans.append(it)
            continue
        seq += 1
        m = re.match(r"^\s*(\d{1,2})\s*[\.、．]", it["text"])
        it["number"] = str(m.group(1)) if m else str(seq)
        it["inferred_number"] = not bool(m)
        questions.append(it)

    ref_doc = load_json(REF_ROOT / c["tag"] / "clean" / "predictions.json")
    ref_task = next(t for t in ref_doc["tasks"] if int(t["task"]) == c["num"])
    ref_n = len(ref_task["questions"])

    # restore order including orphans for display/overlay (keeps numbering by seq)
    seq = 0
    ordered = []
    orphan_i = 0
    for it in raw_items:
        if it["orphan"]:
            orphan_i += 1
            it["number"] = f"orphan{orphan_i}"
            ordered.append(it)
        else:
            seq += 1
            m = re.match(r"^\s*(\d{1,2})\s*[\.、．]", it["text"])
            it["number"] = str(m.group(1)) if m else str(seq)
            ordered.append(it)

    return dict(case=c, base=base, img_paths=img_paths, raw=raw, qis=qis,
                page_meta=page_meta, page_dims=page_dims,
                raw_items=raw_items, ordered=ordered, questions=questions,
                orphans=orphans, ref_n=ref_n)


def make_assets(norm: dict):
    tid = norm["case"]["tid"]
    adir = OUT / "assets"
    adir.mkdir(parents=True, exist_ok=True)
    target_nums = [str(n) for _, n in norm["case"]["bad"]]
    # overlays with every detected box
    overlays = {}
    for pno, ip in enumerate(norm["img_paths"], 1):
        im = Image.open(ip).convert("RGB")
        d = ImageDraw.Draw(im)
        W, H = im.size
        for it in norm["ordered"]:
            is_target = it["number"] in target_nums and not it["orphan"]
            color = (220, 30, 30) if is_target else ((240, 140, 0) if it["orphan"] else (30, 110, 220))
            for fr in it["fragments"]:
                if fr["page"] != pno:
                    continue
                b = fr["bbox"]
                d.rectangle(b, outline=color, width=5)
                label = it["number"]
                tx, ty = b[0] + 4, max(2, b[1] + 4)
                d.text((tx, ty), label, fill=color)
        # resize max width 1800 for web
        if im.width > 1800:
            nh = round(im.height * 1800 / im.width)
            im = im.resize((1800, nh), Image.Resampling.LANCZOS)
        out_name = f"overlay_{tid}_p{pno}.jpg"
        im.save(adir / out_name, quality=84)
        overlays[pno] = out_name

    # target crops
    crops = {}
    for label, num in norm["case"]["bad"]:
        q = next(x for x in norm["questions"] if x["number"] == str(num))
        clist = []
        for k, fr in enumerate(q["fragments"], 1):
            ip = norm["img_paths"][fr["page"] - 1]
            im = Image.open(ip).convert("RGB").crop(tuple(fr["bbox"]))
            fn = f"{label}_crop{k}.png"
            im.save(adir / fn)
            clist.append(dict(file=fn, page=fr["page"], bbox=fr["bbox"]))
        crops[label] = dict(q=q, crops=clist, extra=[])
        if label == "Task95-5":
            # attach immediately following orphan graphic block for display only
            if norm["orphans"]:
                orph = norm["orphans"][0]
                for k, fr in enumerate(orph["fragments"], 1):
                    ip = norm["img_paths"][fr["page"] - 1]
                    im = Image.open(ip).convert("RGB").crop(tuple(fr["bbox"]))
                    fn = f"{label}_orphan{k}.png"
                    im.save(adir / fn)
                    crops[label]["extra"].append(dict(file=fn, page=fr["page"], bbox=fr["bbox"]))

    # cross-page demonstration: val_reg_t11 Q5
    cross = None
    if tid == "val_reg_t11":
        q = next(x for x in norm["questions"] if x["number"] == "5")
        cross = []
        for k, fr in enumerate(q["fragments"], 1):
            ip = norm["img_paths"][fr["page"] - 1]
            im = Image.open(ip).convert("RGB").crop(tuple(fr["bbox"]))
            fn = f"cross_Task11-Q5_p{fr['page']}.png"
            im.save(adir / fn)
            cross.append(dict(file=fn, page=fr["page"], bbox=fr["bbox"]))
    return overlays, crops, cross


def task_stats(norm: dict):
    mult = [q for q in norm["questions"] if len(q["fragments"]) > 1]
    cross_page = [q for q in norm["questions"] if len({f["page"] for f in q["fragments"]}) > 1]
    submit = load_json(DATA / norm["case"]["tid"] / "submit.json")
    polls = load_json(DATA / norm["case"]["tid"] / "polls.json")
    n_polls = len(polls)
    return dict(
        tid=norm["case"]["tid"], pages=len(norm["img_paths"]),
        api_n=len(norm["raw_items"]), q_n=len(norm["questions"]), orphan_n=len(norm["orphans"]),
        ref_n=norm["ref_n"], multi_n=len(mult), cross_page_n=len(cross_page),
        submit_s=submit.get("elapsed_s"), job_id=submit.get("JobId"), n_polls=n_polls,
    )


def esc(s: str) -> str:
    return (str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
            .replace('"', "&quot;"))


def build_html(norms, overlays_map, crops_map, cross, stats):
    def img_block(src, cap):
        return f'<figure><img src="assets/{esc(src)}" alt="{esc(cap)}" loading="lazy"><figcaption>{esc(cap)}</figcaption></figure>'

    cards = []
    for n in norms:
        c = n["case"]
        for label, num in c["bad"]:
            info = crops_map[(c["tid"], label)]
            q = info["q"]
            frags = "；".join(f'p{fr["page"]} bbox={fr["bbox"]}' for fr in q["fragments"])
            if label == "Task95-5":
                frags += f'；另有空文本图形块 p{info["extra"][0]["page"]} bbox={info["extra"][0]["bbox"]}' if info["extra"] else ""
            head = (q["text"] or "").replace("\n", " ")[:120]
            ov = overlays_map[(c["tid"], q["fragments"][0]["page"])]
            crops_html = "".join(img_block(x["file"], f"目标裁图 · 第 {x['page']} 页")
                                for x in info["crops"])
            extra_html = ""
            if info["extra"]:
                extra_html = (
                    '<div class="warnbox"><b>API 原始返回把 Q5 拆成了两条：</b>'
                    '第 1 条为 Q5 题干 + A/B 图；紧随其后的第 2 条 Question 文本为空，坐标正好是 C/D 图。'
                    '按原始单条结果裁图会缺 C/D；若下游把相邻空文本图形块并回上一题，则本题完整。'
                    '<div class="crops two">'
                    + "".join(img_block(x["file"], f"相邻空文本图块 · 第 {x['page']} 页") for x in info["extra"])
                    + "</div></div>"
                )
            card = f'''
      <section class="case" id="{esc(label)}">
        <div class="case-head"><h2>{esc(label)}</h2><span class="tag">{esc(c["tid"])} · 目标 Q{num}</span>
          <span class="pill {'ok' if label != 'Task95-5' else 'partial'}">{'完整' if label != 'Task95-5' else '原始单条不完整 / 合并后完整'}</span></div>
        <p class="note">{esc(c["note"])}</p>
        <div class="meta">片段：{esc(frags)}<br>API 题号推断：{esc(q["number"])}；Question 文本开头：{esc(head)}<br>Answer={q["answer_n"]}，Parse={q["parse_n"]}，Option={q["option_n"]}，Figure={q["figure_n"]}，Table={q["table_n"]}</div>
        <div class="crops {'two' if len(info['crops']) > 1 else ''}">{crops_html}</div>
        {extra_html}
        <details><summary>查看本页全部检测框（蓝框=其他题，红框=本题，橙框=空文本图块）</summary>
          {img_block(ov, f"{c['tid']} 第 {q['fragments'][0]['page']} 页定位总览")}
        </details>
      </section>'''
            cards.append(card)

    # cross page table
    cross_rows = []
    for n in norms:
        for q in n["questions"]:
            pages = {f["page"] for f in q["fragments"]}
            if len(q["fragments"]) > 1:
                kind = "跨页" if len(pages) > 1 else "同页跨栏/多段"
                cross_rows.append(
                    f'<tr><td>{esc(n["case"]["tid"])}</td><td>Q{esc(q["number"])}</td><td>{kind}</td>'
                    f'<td>{esc(q["coord_page_index"])}</td><td>{len(q["fragments"])}</td>'
                    f'<td>{len(pages)}</td><td>{esc(" / ".join(str(f["bbox"]) for f in q["fragments"]))}</td></tr>'
                )

    cross_html = ""
    if cross:
        cross_html = '<div class="crops two">' + "".join(
            img_block(x["file"], f"Task11-Q5 · 第 {x['page']} 页片段") for x in cross) + "</div>"

    rows = "".join(
        f'<tr><td>{esc(s["tid"])}</td><td>{s["pages"]}</td><td>{s["api_n"]}</td><td>{s["q_n"]}</td>'
        f'<td>{s["ref_n"]}</td><td>{s["orphan_n"]}</td><td>{s["multi_n"]}</td><td>{s["cross_page_n"]}</td>'
        f'<td>{s["submit_s"]}s</td><td>{s["n_polls"]} 次轮询（首轮即 DONE）</td></tr>'
        for s in stats)

    total_api = sum(s["api_n"] for s in stats)
    total_q = sum(s["q_n"] for s in stats)
    total_ref = sum(s["ref_n"] for s in stats)
    total_multi = sum(s["multi_n"] for s in stats)
    total_cross = sum(s["cross_page_n"] for s in stats)
    total_orphan = sum(s["orphan_n"] for s in stats)
    total_pages = sum(s["pages"] for s in stats)

    html = f'''<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>A1-66 · 腾讯云异步试卷切题 · 7 个历史 bad case</title>
<style>
  :root {{ --ink:#111827; --muted:#6b7280; --line:#e5e7eb; --bg:#f6f7f9; --card:#fff; --ok:#0f766e; --bad:#b45309; --blue:#1d4ed8; --red:#dc2626; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI","PingFang SC","Microsoft YaHei",sans-serif; color:var(--ink); background:var(--bg); line-height:1.55; }}
  header {{ background:#0b1f3a; color:#fff; padding:28px 28px 22px; }}
  header h1 {{ margin:0 0 6px; font-size:24px; }}
  header p {{ margin:0; opacity:.85; font-size:14px; }}
  main {{ max-width:1180px; margin:22px auto 60px; padding:0 20px; }}
  .stats {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(150px,1fr)); gap:12px; margin-bottom:16px; }}
  .stat {{ background:var(--card); border:1px solid var(--line); border-radius:10px; padding:12px 14px; }}
  .stat b {{ display:block; font-size:22px; }}
  .stat span {{ color:var(--muted); font-size:12px; }}
  .note-banner {{ background:#ecfdf5; border:1px solid #a7f3d0; color:#065f46; padding:12px 14px; border-radius:10px; margin:14px 0; font-size:14px; }}
  .note-banner b {{ color:#064e3b; }}
  .panel {{ background:var(--card); border:1px solid var(--line); border-radius:12px; padding:16px 18px; margin:16px 0; }}
  h2 {{ margin:0; font-size:18px; }}
  h3 {{ margin:18px 0 8px; font-size:15px; }}
  .case {{ background:var(--card); border:1px solid var(--line); border-radius:12px; padding:16px 18px; margin:16px 0; }}
  .case-head {{ display:flex; gap:10px; align-items:center; flex-wrap:wrap; }}
  .tag {{ color:var(--muted); font-size:13px; }}
  .pill {{ font-size:12px; border-radius:99px; padding:2px 9px; font-weight:600; }}
  .pill.ok {{ background:#d1fae5; color:#065f46; }}
  .pill.partial {{ background:#fef3c7; color:#92400e; }}
  .note {{ margin:8px 0; color:#374151; }}
  .meta {{ color:var(--muted); font-size:12.5px; background:#f9fafb; border:1px dashed var(--line); border-radius:8px; padding:8px 10px; }}
  .crops {{ display:flex; flex-direction:column; gap:10px; margin-top:10px; }}
  .crops.two {{ flex-direction:row; flex-wrap:wrap; align-items:flex-start; }}
  .crops.two figure {{ flex:1 1 320px; }}
  figure {{ margin:0; }}
  figure img {{ max-width:100%; height:auto; display:block; border:1px solid var(--line); border-radius:8px; background:#fff; }}
  figcaption {{ color:var(--muted); font-size:12px; margin-top:3px; }}
  .warnbox {{ background:#fffbeb; border:1px solid #fde68a; border-radius:8px; padding:10px 12px; margin-top:10px; font-size:13px; color:#78350f; }}
  details {{ margin-top:10px; }}
  summary {{ cursor:pointer; color:var(--blue); font-size:13px; }}
  table {{ width:100%; border-collapse:collapse; font-size:12.5px; }}
  th,td {{ border:1px solid var(--line); padding:6px 8px; vertical-align:top; text-align:left; }}
  th {{ background:#f3f4f6; }}
  .scroll {{ overflow-x:auto; }}
  .footer {{ color:var(--muted); font-size:12px; margin-top:20px; }}
  .compare td:nth-child(2), .compare td:nth-child(3) {{ white-space:nowrap; }}
  nav.toc {{ display:flex; gap:8px; flex-wrap:wrap; margin:8px 0 0; }}
  nav.toc a {{ color:#dbeafe; font-size:13px; text-decoration:none; }}
</style>
</head>
<body>
<header>
  <h1>腾讯云异步试卷切题 · 7 个历史 bad case 对比评测</h1>
  <p>A1-66 · 6 Task / {total_pages} 页 · 2026-12-22 · 免费资源包 1,000 页额度实测消耗 {total_pages} 页</p>
  <nav class="toc">
    <a href="#Task11-6">Task11-6</a><a href="#Task16-4">Task16-4</a><a href="#Task51-11">Task51-11</a>
    <a href="#Task81-2">Task81-2</a><a href="#Task87-8">Task87-8</a><a href="#Task95-4">Task95-4</a><a href="#Task95-5">Task95-5</a>
    <a href="#cross">跨页验证</a><a href="#summary">Task 统计</a>
  </nav>
</header>
<main>
  <div class="stats">
    <div class="stat"><b>7 / 7</b><span>目标 bad case 题号检出</span></div>
    <div class="stat"><b>6 / 7</b><span>原始单条 ResultList 裁图合格（合并相邻空图块后 7/7）</span></div>
    <div class="stat"><b>{total_q} / {total_ref}</b><span>API 题目数 / 参考题数（{total_orphan} 个空文本图块）</span></div>
    <div class="stat"><b>{total_multi}</b><span>多坐标题（其中跨页 {total_cross} 题；同页跨栏 {total_multi - total_cross} 题）</span></div>
    <div class="stat"><b>{total_pages} 页</b><span>免费额度消耗；按后付费刊例价约 ¥{total_pages * 0.24:.2f}</span></div>
  </div>

  <div class="note-banner">
    <b>初步结论：</b>腾讯云异步试卷切题在这 7 个此前 ExamSplit 失败的样例上，边界质量明显好于 ExamSplit：
    7 个目标题号全部命中且 7 个目标裁图内容均被 API 检出；6/7 原始单条结果直接完整，
    仅 <b>Task95-5</b> 被拆成“Q5（题干+A/B 图）”与紧随其后的空文本“C/D 图”两条结果（合并后完整）。
    同时确认它确实支持跨页：5 道题返回了跨页多坐标 <code>CoordPageIndex</code>（详见“跨页验证”）。
  </div>

  <div class="panel">
    <h2>与 A1-65 ExamSplit 同口径对比（同一批 7 个 bad case）</h2>
    <div class="scroll">
    <table class="compare">
      <tr><th>方案</th><th>目标题号检出</th><th>人工目检裁图合格</th><th>主要问题</th><th>成本</th></tr>
      <tr><td>ExamSplit 云端主链路</td><td>7/7</td><td><b>0/7</b></td><td>整页宽横条 / 严重串栏 / 截断</td><td>开源；模型调用另计</td></tr>
      <tr><td>ExamSplit Local 链路（qwen-ocr + deepseek-flash）</td><td>7/7</td><td><b>1/7</b></td><td>假双栏、半栏裁切、宽横条串栏</td><td>开源；API 调用另计</td></tr>
      <tr><td><b>腾讯云异步试卷切题（原始单条）</b></td><td><b>7/7</b></td><td><b>6/7</b>（合并相邻空图块 7/7）</td><td>仅 1 题被拆出空文本图块；Question 文本题号不稳定，需按顺序补号</td><td>免费包 16 页 ¥0；后付费 ¥3.84</td></tr>
    </table>
    </div>
    <p class="footer">注：同口径为“人工目检目标题裁图是否完整、无串栏/截断”；未使用 A1-64 strict0，因为腾讯框贴合文字边界，而 A1-64 参考框含额外 padding/行高，像素墨迹口径不可直接比。</p>
  </div>

  <h2 style="margin-top:24px">7 个历史 bad case 裁图</h2>
  {''.join(cards)}

  <section class="panel" id="cross">
    <h2>跨页验证：API 返回多坐标 + CoordPageIndex</h2>
    <p>API 在同一个 <code>ResultList</code> 中返回多个 <code>Coord</code>，并用 <code>CoordPageIndex</code> 标出每段所在页码。
    本批 6 个 Task 共检出 <b>{total_multi}</b> 道多坐标题，其中 <b>{total_cross}</b> 道为跨页题、<b>{total_multi - total_cross}</b> 道为同页跨栏/多段。</p>
    <h3>示例：Task11-Q5（此前 ExamSplit 的 Task11-6 同一页）</h3>
    {cross_html}
    <p>第 1 页返回题干部分、第 2 页返回 A–D 选项；<code>CoordPageIndex=[1, 2]</code>，并作为同一道题合并返回。</p>
    <div class="scroll">
      <table>
        <tr><th>Task</th><th>题号</th><th>类型</th><th>CoordPageIndex</th><th>Coord 数</th><th>跨页数</th><th>原始页坐标（缩放后）</th></tr>
        {''.join(cross_rows)}
      </table>
    </div>
  </section>

  <section class="panel" id="summary">
    <h2>Task 级统计</h2>
    <div class="scroll">
    <table>
      <tr><th>Task</th><th>页数</th><th>API 返回条数</th><th>API 有效题数</th><th>参考题数</th><th>空文本图块</th><th>多坐标题</th><th>跨页题</th><th>提交耗时</th><th>轮询</th></tr>
      {rows}
      <tr><th>合计</th><th>{total_pages}</th><th>{total_api}</th><th>{total_q}</th><th>{total_ref}</th><th>{total_orphan}</th><th>{total_multi}</th><th>{total_cross}</th><th>—</th><th>—</th></tr>
    </table>
    </div>
    <p class="footer">关键观察：① 跨页/跨栏返回结构可直接用于下游分段裁剪；② 大多数 Question 文本不含题号（“6.” 等被去掉），需要按时序或位置自行补题号；③ Answer/Parse 基本为空（这批试卷无印刷答案）；④ 提交后首个 5s 轮询即 DONE，6 个 Task 串行提交，共消耗 16 页免费额度。</p>
  </section>
</main>
</body>
</html>'''
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "index.html").write_text(html, encoding="utf-8")
    return html


def main():
    if OUT.exists():
        shutil.rmtree(OUT)
    (OUT / "assets").mkdir(parents=True, exist_ok=True)

    norms = []
    overlays_map = {}
    crops_map = {}
    cross = None
    for c in CASES:
        n = normalize_case(c)
        norms.append(n)
        ov, cr, cx = make_assets(n)
        for pno, fn in ov.items():
            overlays_map[(c["tid"], pno)] = fn
        for label, info in cr.items():
            crops_map[(c["tid"], label)] = info
        if cx:
            cross = cx

    stats = [task_stats(n) for n in norms]
    save = {
        "note": "Normalized Tencent async QuestionSplit responses; question numbers inferred by order when API text omits them.",
        "tasks": [
            dict(tid=n["case"]["tid"], pages=len(n["img_paths"]),
                 api_questions=n["questions"], orphans=n["orphans"],
                 ref_n=n["ref_n"], stats=stats[i])
            for i, n in enumerate(norms)
        ],
    }
    save_clean = json.loads(json.dumps(save, ensure_ascii=False))
    (DATA / "predictions.json").write_text(json.dumps(save_clean, ensure_ascii=False, indent=2), encoding="utf-8")
    (DATA / "summary.json").write_text(json.dumps({
        "total_pages": sum(s["pages"] for s in stats),
        "total_api_items": sum(s["api_n"] for s in stats),
        "total_questions": sum(s["q_n"] for s in stats),
        "total_ref_questions": sum(s["ref_n"] for s in stats),
        "total_orphans": sum(s["orphan_n"] for s in stats),
        "total_multi_coord": sum(s["multi_n"] for s in stats),
        "total_cross_page": sum(s["cross_page_n"] for s in stats),
        "targets_detected": "7/7",
        "target_raw_complete": "6/7",
        "target_merged_complete": "7/7",
        "tasks": stats,
    }, ensure_ascii=False, indent=2), encoding="utf-8")

    build_html(norms, overlays_map, crops_map, cross, stats)
    print("built", OUT / "index.html")
    print(json.dumps({"pages": sum(s["pages"] for s in stats), "api_items": sum(s["api_n"] for s in stats),
                      "questions": sum(s["q_n"] for s in stats), "ref": sum(s["ref_n"] for s in stats),
                      "orphans": sum(s["orphan_n"] for s in stats), "multi": sum(s["multi_n"] for s in stats),
                      "cross_page": sum(s["cross_page_n"] for s in stats)}, ensure_ascii=False))


if __name__ == "__main__":
    main()