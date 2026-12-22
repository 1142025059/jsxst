"""A1-23 first-3 bad-case fix report: T2 Q17, T2 Q19, T3 Q1.

Format follows results/A1-23/t3_q1_compare.html: per case standard vs predicted
crops (same-page fragments composed in absolute coordinates) + OCR line overlay
and OCR table. Predicted page images have rule-filtered page furniture blanked.
"""
import base64
import io
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
PROJ = HERE.parents[1]
sys.path.insert(0, str(HERE))
from crop_compose import compose_fragments

D = PROJ / "data/A1-23"
OUT = PROJ / "results/A1-23"


def b64(im, q=88):
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=q, optimize=True)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode(), im.size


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
    font = load_font(17)
    for ln in lines:
        lx0, ly0, lx1, ly1 = ln["bbox_px"]
        cx, cy = (lx0 + lx1) / 2, (ly0 + ly1) / 2
        if not (x0 <= cx <= x1 and y0 <= cy <= y1):
            continue
        txt = ln["text"].strip()
        kind = highlight(ln)
        col = (210, 40, 40) if kind == "hl" else ((200, 110, 0) if kind == "warn" else (30, 90, 200))
        rx0, ry0 = (lx0 - x0) * scale, (ly0 - y0) * scale
        rx1, ry1 = (lx1 - x0) * scale, (ly1 - y0) * scale
        w = 3 if kind == "hl" else 2
        for k in range(w):
            dr.rectangle([rx0 - k, ry0 - k, rx1 + k, ry1 + k], outline=col)
        tag = txt[:18]
        dr.text((rx0, max(0, ry0 - 21)), tag, fill=col, font=font)
    return crop


def ocr_rows(lines, roi):
    x0, y0, x1, y1 = roi
    rows = []
    for ln in lines:
        lx0, ly0, lx1, ly1 = ln["bbox_px"]
        cx, cy = (lx0 + lx1) / 2, (ly0 + ly1) / 2
        if x0 <= cx <= x1 and y0 <= cy <= y1:
            rows.append(ln)
    rows.sort(key=lambda l: (round(l["bbox_px"][1] / 8), l["bbox_px"][0]))
    return rows


def html_rows(rows, highlight, page_no):
    out = []
    for ln in rows:
        x0, y0, x1, y1 = [round(v, 1) for v in ln["bbox_px"]]
        kind = highlight(ln)
        cls = ' class="hl"' if kind == "hl" else (' class="warn"' if kind == "warn" else "")
        note = "（页脚，规则删除并涂白）" if kind == "hl" else ""
        out.append(f'<tr{cls}><td>p{page_no}</td><td>{ln["text"]}{note}</td>'
                   f'<td>[{x0}, {y0}, {x1}, {y1}]</td><td>{x1-x0:.1f} × {y1-y0:.1f}</td></tr>')
    return "".join(out)


def blank_furniture(pages, furn):
    out = []
    for pi, p in enumerate(pages, 1):
        q = p.copy()
        px = q.load()
        for f in furn:
            if f["page"] == pi:
                x0, y0, x1, y1 = f["bbox"]
                for yy in range(max(0, y0 - 2), min(q.height, y1 + 2)):
                    for xx in range(max(0, x0 - 2), min(q.width, x1 + 2)):
                        px[xx, yy] = (255, 255, 255)
        out.append(q)
    return out


def union_metrics(mask, ref_frags, pred_frags):
    H, W = mask.shape
    R = np.zeros((H, W), bool)
    P = np.zeros((H, W), bool)
    for f in ref_frags:
        x0, y0, x1, y1 = [int(round(v)) for v in f["bbox"]]
        R[max(0, y0):min(H, y1), max(0, x0):min(W, x1)] = True
    for f in pred_frags:
        x0, y0, x1, y1 = [int(round(v)) for v in f["bbox"]]
        P[max(0, y0):min(H, y1), max(0, x0):min(W, x1)] = True
    return int((mask & R & ~P).sum()), int((mask & P & ~R).sum())


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "orig_pages").mkdir(exist_ok=True)
    tasks = json.loads((D / "tasks.json").read_text(encoding="utf8"))
    for ti in ("2", "3"):
        for fn in tasks[ti]:
            dst = OUT / "orig_pages" / fn
            if not dst.exists():
                dst.write_bytes((D / "input" / fn).read_bytes())
    ref = json.loads((D / "reference_source.json").read_text(encoding="utf8"))
    t2_pred = json.loads((D / "_dev/t2cur/post/predictions.json").read_text(encoding="utf8"))
    t3_pred = json.loads((D / "_dev/t3fix/post/predictions.json").read_text(encoding="utf8"))
    t2_chk = json.loads((D / "_dev/t2cur/check.json").read_text(encoding="utf8"))
    t3_chk = json.loads((D / "_dev/t3fix/check.json").read_text(encoding="utf8"))
    t2_blocks = json.loads((D / "candidates/t2/blocks.json").read_text(encoding="utf8"))

    pages2 = [Image.open(D / "input" / fn).convert("RGB") for fn in tasks["2"]]
    pages2_pred = blank_furniture(pages2, t2_blocks.get("furniture", []))
    pages3 = [Image.open(D / "input" / fn).convert("RGB") for fn in tasks["3"]]

    def get_ref(ti, num):
        t = [x for x in ref["tasks"] if x["task"] == ti][0]
        return [q for q in t["questions"] if str(q["number"]) == num][0]

    def get_pred(doc, ti, num):
        t = [x for x in doc["tasks"] if x["task"] == ti][0]
        return [q for q in t["questions"] if str(q["number"]) == num][0]

    def get_chk(chk, num):
        return [r for r in chk["results"] if r["key"][0] == num][0]

    def page_links(ti, active):
        parts = []
        for i, fn in enumerate(tasks[str(ti)], 1):
            on = i in active
            parts.append(f'<a class="repo{" on" if on else ""}" href="orig_pages/{fn}" target="_blank">'
                         f'第 {i} 页{"（本题页）" if on else ""}</a>')
        return " ".join(parts)

    def ocr_block(page_img, ocr_file, roi, highlight, page_no):
        ocr = json.loads((D / "ocr_qwen35" / ocr_file).read_text(encoding="utf8"))["lines"]
        overlay = ocr_overlay(page_img, ocr, roi, highlight)
        ob, osz = b64(overlay)
        rows = html_rows(ocr_rows(ocr, roi), highlight, page_no)
        return (f'<div class="ocrrow"><div class="plabel ocr">OCR 识别结果 · 第 {page_no} 页'
                f'（Qwen3.5-OCR 行框 + 文字；红框 = 规则删除的页脚行）'
                f'<span class="dims">{osz[0]}×{osz[1]}</span></div>'
                f'<a href="{ob}" target="_blank"><img src="{ob}"></a>'
                f'<table><thead><tr><th>页</th><th>OCR 文字</th><th>行框 [x0, y0, x1, y1]</th>'
                f'<th>尺寸</th></tr></thead><tbody>{rows}</tbody></table></div>')

    cards = []

    # ---------------- T2 Q17 ----------------
    rq = get_ref(2, "17"); pq = get_pred(t2_pred, 2, "17")
    c = get_chk(t2_chk, "17")
    rimg = compose_fragments(pages2, rq["fragments"])
    pimg = compose_fragments(pages2_pred, pq["fragments"])
    rb, rs = b64(rimg); pb, ps = b64(pimg)
    metrics = "；".join(
        f"片{i+1} p{m['page']} miss={m['miss']} extra={m['extra']} IoU={m['iou']}"
        for i, m in enumerate(c["metrics"]))
    frags_txt = "；".join(
        f"片{i+1} p{f['page']} {f['bbox']}" for i, f in enumerate(pq["fragments"]))
    is_furn = lambda ln: "hl" if ("第" in ln["text"] and "页" in ln["text"]) else ""
    is_ab = lambda ln: "warn" if ln["text"].strip() in ("A", "B") else ""
    hl17 = lambda ln: is_furn(ln) if is_furn(ln) == "hl" else is_ab(ln)
    ocr17_p3 = ocr_block(pages2[2], "t2_p3_loc.json", (150, 1820, 1680, 2290), hl17, 3)
    ocr17_p4 = ocr_block(pages2[3], "t2_p4_loc.json", (150, 170, 1450, 400), lambda ln: "", 4)
    cards.append(f"""
<section class="case">
  <div class="title">Task 2 · 第 17 题　<span class="st">通过（修复后）</span></div>
  <div class="sub">标准 {len(rq['fragments'])} 片 → 预测 {len(pq['fragments'])} 片　|　{metrics}</div>
  <div class="sub">修复前（A1-22）：预测 2 片，第 3 页文字 + 配图 + 页脚被并成一个大框 [183,1833,1615,2270]（页序/片数不符、带入页脚）。</div>
  <div class="sub">修复：候选阶段用页脚规则（匹配“第 N 页 / 共 N 页”）拆出页脚文本块并丢弃，记录到 <code>blocks.json.furniture</code>；<code>line_merge</code> 增加横向间距约束，页脚不再与图标签 A/B 合并；后处理在原页图与 ink mask 上把 furniture 区域涂白后再裁图。预测 3 片：{frags_txt}。</div>
  <div class="orig">原图链接（Task 2 完整页，新标签打开）：{page_links(2, (3, 4))}</div>
  <div class="pair">
    <div class="pane"><div class="plabel std">标准标注（参考裁图，同页绝对坐标合成）<span class="dims">{rs[0]}×{rs[1]}</span></div><a href="{rb}" target="_blank"><img src="{rb}"></a></div>
    <div class="pane"><div class="plabel prd">识别结果（预测裁图，页脚已涂白）<span class="dims">{ps[0]}×{ps[1]}</span></div><a href="{pb}" target="_blank"><img src="{pb}"></a></div>
  </div>
  {ocr17_p3}
  {ocr17_p4}
</section>""")

    # ---------------- T2 Q19 ----------------
    rq = get_ref(2, "19"); pq = get_pred(t2_pred, 2, "19")
    c = get_chk(t2_chk, "19")
    rimg = compose_fragments(pages2, rq["fragments"])
    pimg = compose_fragments(pages2_pred, pq["fragments"])
    rb, rs = b64(rimg); pb, ps = b64(pimg)
    mask_raw = np.array(pages2[3].convert("L")) < 170
    mask_blank = np.array(pages2_pred[3].convert("L")) < 170
    miss_raw, extra_raw = union_metrics(mask_raw, rq["fragments"], pq["fragments"])
    miss_blk, extra_blk = union_metrics(mask_blank, rq["fragments"], pq["fragments"])
    furn = [f for f in t2_blocks.get("furniture", []) if f["page"] == 4]
    fx0, fy0, fx1, fy1 = furn[0]["bbox"]
    foot_px = int(mask_raw[fy0:fy1, fx0:fx1].sum())
    m0 = c["metrics"][0]
    is_furn = lambda ln: "hl" if ("第" in ln["text"] and "页" in ln["text"]) else ""
    ocr19 = ocr_block(pages2[3], "t2_p4_loc.json", (150, 1040, 1700, 2290), is_furn, 4)
    cards.append(f"""
<section class="case">
  <div class="title">Task 2 · 第 19 题　<span class="st2">内容完整（片数 1 vs 4，参考标注粒度问题）</span></div>
  <div class="sub">标准 {len(rq['fragments'])} 片 → 预测 {len(pq['fragments'])} 片　|　预测单框 {pq['fragments'][0]['bbox']}；严格口径按首片配对 miss={m0['miss']} extra={m0['extra']} IoU={m0['iou']}（片数不一致标 bad）。</div>
  <div class="sub">按参考 4 片并集复核：原始图 miss={miss_raw}、extra={extra_raw}（其中 {foot_px} 为页脚“高二数学试题 第 4 页 共 4 页”墨迹）；页脚涂白后 miss={miss_blk}、extra={extra_blk}。参考框把一整题拆成 4 个重叠框（主体文字、小问(ii)、配图局部、配图），预测单框完整覆盖全部内容。</div>
  <div class="sub">修复：同页多片段改为按原页绝对坐标贴到白底画布（间隙保持纯白，不带入原页其他内容），跨页片段再竖排；后处理读取 <code>furniture</code>，把预测框内页脚区域在原页图与 ink mask 上涂白，裁图不再显示页脚。</div>
  <div class="orig">原图链接（Task 2 完整页，新标签打开）：{page_links(2, (4,))}</div>
  <div class="pair">
    <div class="pane"><div class="plabel std">标准标注（4 片按绝对坐标合成）<span class="dims">{rs[0]}×{rs[1]}</span></div><a href="{rb}" target="_blank"><img src="{rb}"></a></div>
    <div class="pane"><div class="plabel prd">识别结果（单框，页脚已涂白）<span class="dims">{ps[0]}×{ps[1]}</span></div><a href="{pb}" target="_blank"><img src="{pb}"></a></div>
  </div>
  {ocr19}
</section>""")

    # ---------------- T3 Q1 ----------------
    rq = get_ref(3, "1"); pq = get_pred(t3_pred, 3, "1")
    c = get_chk(t3_chk, "1")
    rimg = compose_fragments(pages3, rq["fragments"])
    pimg = compose_fragments(pages3, pq["fragments"])
    rb, rs = b64(rimg); pb, ps = b64(pimg)
    metrics = "；".join(
        f"片{i+1} p{m['page']} miss={m['miss']} extra={m['extra']} IoU={m['iou']}"
        for i, m in enumerate(c["metrics"]))
    hl1 = lambda ln: "hl" if ln["text"].strip() == "y" else ""
    ocr1 = ocr_block(pages3[0], "t3_p1_loc.json", (180, 920, 1420, 1140), hl1, 1)
    cards.append(f"""
<section class="case">
  <div class="title">Task 3 · 第 1 题　<span class="st">通过（修复后）</span></div>
  <div class="sub">标准 {len(rq['fragments'])} 片 → 预测 {len(pq['fragments'])} 片　|　{metrics}</div>
  <div class="sub">修复前（A1-22）：预测 2 片，除主片 [217,952,1174,1108] 外多出 y 小片 [1321,1075,1347,1103]。</div>
  <div class="sub">根因：OCR 把坐标轴标签 y 单独识别为一行 [1319.8,1072.8,1343.0,1101.6]；旧 <code>line_merge</code> 只看纵向重叠，把它与同行 C/D 选项行合并成 B16，分组选中后后处理再切成第二片。</div>
  <div class="sub">修复：<code>line_merge</code> 增加横向间距约束（仅纵向重叠 &gt;55% 且横向间距 ≤ 2×行高才合并），y 不再并入选项行；后处理 <code>major_split</code> 增加图文并排拆分守卫（图侧高度比例 ≥0.9 且显著 figure 只在单侧），避免误拆。修复后预测 1 片 {pq['fragments'][0]['bbox']}，与标准对齐。</div>
  <div class="orig">原图链接（Task 3 完整页，新标签打开）：{page_links(3, (1,))}</div>
  <div class="pair">
    <div class="pane"><div class="plabel std">标准标注（参考裁图）<span class="dims">{rs[0]}×{rs[1]}</span></div><a href="{rb}" target="_blank"><img src="{rb}"></a></div>
    <div class="pane"><div class="plabel prd">识别结果（预测裁图）<span class="dims">{ps[0]}×{ps[1]}</span></div><a href="{pb}" target="_blank"><img src="{pb}"></a></div>
  </div>
  {ocr1}
</section>""")

    html = f'''<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>A1-23 · 前 3 个 bad case 修复报告（T2 Q17 / T2 Q19 / T3 Q1）</title>
<style>
*{{box-sizing:border-box}} body{{margin:0;background:#f3f5f8;color:#1c2430;font-family:"Segoe UI","Microsoft YaHei",system-ui,sans-serif}}
.wrap{{max-width:1240px;margin:0 auto;padding:28px 20px 60px}} h1{{font-size:22px;margin:0 0 6px}} .top{{color:#5a6678;font-size:14px;line-height:1.7;margin-bottom:22px}}
.sum{{background:#fff;border:1px solid #dfe4ec;border-radius:12px;padding:12px 16px;margin-bottom:8px}}
.sum table{{margin-top:0}} .case{{background:#fff;border:1px solid #dfe4ec;border-radius:14px;padding:16px 18px 18px;margin:20px 0 26px;box-shadow:0 1px 3px rgba(20,30,50,.06)}}
.title{{font-size:19px;font-weight:700}} .st{{font-size:13px;font-weight:600;color:#0b6b3a;margin-left:8px}} .st2{{font-size:13px;font-weight:600;color:#8a5a00;margin-left:8px}}
.sub{{font-size:13.5px;color:#4a5668;margin-top:4px;line-height:1.65}} code{{background:#f1f4f9;border-radius:4px;padding:1px 5px;font-size:12.5px}}
.pair{{display:grid;grid-template-columns:1fr 1fr;gap:16px;margin-top:12px}} @media(max-width:860px){{.pair{{grid-template-columns:1fr}}}}
.pane{{border:1px solid #e2e7ee;border-radius:10px;padding:10px;background:#fff}} .plabel{{font-size:12.5px;font-weight:600;margin-bottom:8px;display:flex;justify-content:space-between;align-items:center}} .plabel.std{{color:#0b6b3a}} .plabel.prd{{color:#a01d1d}} .plabel.ocr{{color:#1f4e9c}} .dims{{font-weight:400;color:#8893a5;font-size:11.5px}}
.pane img{{display:block;width:100%;height:auto;border:1px solid #eef1f5;border-radius:6px}} .orig{{margin-top:9px;font-size:13px;color:#5a6678}}
.repo{{display:inline-block;padding:3px 10px;margin:2px 4px 2px 0;border:1px solid #cbd5e4;border-radius:999px;text-decoration:none;color:#1f4e9c;background:#f7faff}} .repo.on{{border-color:#1f4e9c;background:#e8f1ff;font-weight:700}}
.ocrrow{{margin-top:16px}} .ocrrow img{{display:block;width:100%;height:auto;border:1px solid #eef1f5;border-radius:6px}}
table{{width:100%;border-collapse:collapse;margin-top:10px;font-size:13px}} th,td{{border:1px solid #e2e7ee;padding:6px 8px;text-align:left;vertical-align:top}} th{{background:#f3f6fb;color:#33415c;font-weight:600}}
tr.hl td{{background:#fff1f1;color:#a01d1d;font-weight:700}} tr.warn td{{background:#fff8e8;color:#8a5a00}}
</style></head><body><div class="wrap">
<h1>A1-23 · 前 3 个 bad case 修复报告（T2 Q17 / T2 Q19 / T3 Q1）</h1>
<div class="top">逐题修复、改一题测一题：每题左 = 标准标注裁图，右 = 当前 A1-23 识别结果裁图（同页多片段按原页绝对坐标贴同一画布、间隙留白；预测页页脚按规则涂白）；下方 = Qwen3.5-OCR 原始行框与识别文字。评测为快速单题口径：片数/页序一致且逐片墨迹 miss≤30、extra≤30 判过。</div>
<div class="sum"><table><thead><tr><th>Case</th><th>修复前（A1-22）</th><th>修复后（A1-23）</th><th>严格口径结果</th></tr></thead><tbody>
<tr><td>T2 Q17</td><td>2 片（文字+配图+页脚合并大框）</td><td>3 片，页脚已删除/涂白</td><td>通过：3 片 miss=0 / extra=0</td></tr>
<tr><td>T2 Q19</td><td>1 片，框内带页脚；同页多片竖排错位</td><td>1 片，页脚涂白；同页按绝对坐标合成</td><td>内容完整（并集 miss=0）；片数 1 vs 4 仍标 bad</td></tr>
<tr><td>T3 Q1</td><td>2 片（多出 y 小片）</td><td>1 片，与标准对齐</td><td>通过：miss=0 / extra=0，IoU=0.9808</td></tr>
</tbody></table></div>
{''.join(cards)}
</div></body></html>'''
    out_path = OUT / "first3_fix_report.html"
    out_path.write_text(html, encoding="utf8")
    print("wrote", out_path, round(out_path.stat().st_size / 1024, 1), "KB")


if __name__ == "__main__":
    main()
