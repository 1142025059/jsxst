"""A1-23 T3 Q2 final report + 8 bad-case regression summary (rule -> judge)."""
import base64
import io
import json
import sys
from pathlib import Path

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
        col = (210, 40, 40) if highlight(ln) else (30, 90, 200)
        rx0, ry0 = (lx0 - x0) * scale, (ly0 - y0) * scale
        rx1, ry1 = (lx1 - x0) * scale, (ly1 - y0) * scale
        w = 3 if highlight(ln) else 2
        for k in range(w):
            dr.rectangle([rx0 - k, ry0 - k, rx1 + k, ry1 + k], outline=col)
        dr.text((rx0, max(0, ry0 - 21)), txt[:18], fill=col, font=font)
    return crop


def main():
    tasks = json.loads((D / "tasks.json").read_text(encoding="utf8"))
    pages = [Image.open(D / "input" / fn).convert("RGB") for fn in tasks["3"]]
    ref = json.loads((D / "reference_source.json").read_text(encoding="utf8"))
    rq = [q for t in ref["tasks"] if t["task"] == 3 for q in t["questions"] if q["number"] == "2"][0]
    e10 = D / "regression/e10"
    pred = json.loads((e10 / "group_prompt_v3_post_multi/predictions.json").read_text(encoding="utf8"))
    pq = [q for t in pred["tasks"] if t["task"] == 3 for q in t["questions"] if q["number"] == "2"][0]
    flags = json.loads((e10 / "flags.json").read_text(encoding="utf8"))
    judge = {r["case_id"]: r for r in json.loads((e10 / "judge/predictions.json").read_text(encoding="utf8"))["rows"]}
    fl2 = next(f for f in flags["flags"] if f["task"] == 3 and f["key"][0] == "2")
    j2 = judge["T3-Q2-0"]

    rimg = compose_fragments(pages, rq["fragments"])
    pimg = compose_fragments(pages, pq["fragments"])
    rb, rs = b64(rimg)
    pb, ps = b64(pimg)

    p22 = json.loads((PROJ / "data/A1-22/group_prompt_v3_post_multi/predictions.json").read_text(encoding="utf8"))
    q22 = [q for t in p22["tasks"] if t["task"] == 3 for q in t["questions"] if q["number"] == "2"][0]
    fig22 = [f for f in q22["fragments"] if f["bbox"][0] >= 1200][-1]
    fig_new = [f for f in pq["fragments"] if f["bbox"][0] >= 1200][-1]
    fig_ref = rq["fragments"][1]

    def crop(b):
        return pages[0].crop(tuple(b))
    lb_ref, ls_ref = b64(crop(fig_ref["bbox"]))
    lb_22, ls_22 = b64(crop(fig22["bbox"]))
    lb_new, ls_new = b64(crop(fig_new["bbox"]))

    ocr = json.loads((D / "ocr_qwen35/t3_p1_loc.json").read_text(encoding="utf8"))["lines"]
    roi = (180, 1040, 1760, 1440)
    is_frac = lambda ln: ln["text"].strip().startswith("$\\frac{1}{\\sigma")
    overlay = ocr_overlay(pages[0], ocr, roi, is_frac)
    ob, osz = b64(overlay)
    rows = [ln for ln in ocr if roi[0] <= (ln["bbox_px"][0] + ln["bbox_px"][2]) / 2 <= roi[2]
            and roi[1] <= (ln["bbox_px"][1] + ln["bbox_px"][3]) / 2 <= roi[3]]
    rows.sort(key=lambda l: (round(l["bbox_px"][1] / 8), l["bbox_px"][0]))
    trs = []
    for ln in rows:
        x0, y0, x1, y1 = [round(v, 1) for v in ln["bbox_px"]]
        hl = is_frac(ln)
        cls = ' class="hl"' if hl else ""
        note = "（分式标签，参考左框截断在 x=1266；预测归完整配图片段）" if hl else ""
        trs.append(f'<tr{cls}><td>{ln["text"]}{note}</td><td>[{x0}, {y0}, {x1}, {y1}]</td>'
                   f'<td>{x1-x0:.1f} × {y1-y0:.1f}</td></tr>')

    bad = [("T2 Q17", 2, "17"), ("T2 Q19", 2, "19"), ("T3 Q1", 3, "1"), ("T3 Q2", 3, "2"),
           ("T8 Q19", 8, "19"), ("T8 Q20", 8, "20"), ("T10 Q5", 10, "5"), ("T10 Q6", 10, "6")]
    sum_rows = []
    for label, ti, num in bad:
        cid = f"T{ti}-Q{num}-0"
        fl = next((f for f in flags["flags"] if f["task"] == ti and str(f["key"][0]) == num), None)
        if fl is None:
            sum_rows.append(f"<tr><td>{label}</td><td><span class='ok'>通过（规则）</span></td><td>miss=0 extra=0</td><td>-</td></tr>")
        else:
            j = judge.get(cid, {})
            fr = max(fl.get("fragments", []) or [{}], key=lambda x: x.get("miss_px", 0) + x.get("extra_px", 0))
            sum_rows.append(
                f"<tr><td>{label}</td><td><span class='{'ok' if j.get('verdict') == 'pass' else 'bad'}'>"
                f"规则 flag → judge {j.get('verdict')}</span></td>"
                f"<td>miss={fr.get('miss_px')} extra={fr.get('extra_px')}</td>"
                f"<td>{j.get('category')}：{j.get('reason')}</td></tr>")

    links = " ".join(
        f'<a class="repo{" on" if i == 1 else ""}" href="orig_pages/{fn}" target="_blank">'
        f'第 {i} 页{"（本题页）" if i == 1 else ""}</a>'
        for i, fn in enumerate(tasks["3"], 1))
    fr0 = fl2["fragments"][0]
    html = f'''<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>A1-23 · T3 Q2 修复对照 + 8 个 bad case 回归</title>
<style>
*{{box-sizing:border-box}} body{{margin:0;background:#f3f5f8;color:#1c2430;font-family:"Segoe UI","Microsoft YaHei",system-ui,sans-serif}}
.wrap{{max-width:1240px;margin:0 auto;padding:28px 20px 60px}} h1{{font-size:22px;margin:0 0 6px}} .top{{color:#5a6678;font-size:14px;line-height:1.7;margin-bottom:18px}}
.case{{background:#fff;border:1px solid #dfe4ec;border-radius:14px;padding:16px 18px 18px;margin:18px 0 24px;box-shadow:0 1px 3px rgba(20,30,50,.06)}}
.title{{font-size:19px;font-weight:700}} .st{{font-size:13px;font-weight:600;color:#0b6b3a;margin-left:8px}}
.sub{{font-size:13.5px;color:#4a5668;margin-top:4px;line-height:1.65}} code{{background:#f1f4f9;border-radius:4px;padding:1px 5px;font-size:12.5px}}
.pair{{display:grid;grid-template-columns:1fr 1fr;gap:16px;margin-top:12px}} .trio{{display:grid;grid-template-columns:1fr 1fr 1fr;gap:14px;margin-top:12px}} @media(max-width:900px){{.pair,.trio{{grid-template-columns:1fr}}}}
.pane{{border:1px solid #e2e7ee;border-radius:10px;padding:10px;background:#fff}} .plabel{{font-size:12.5px;font-weight:600;margin-bottom:8px;display:flex;justify-content:space-between;align-items:center}} .plabel.std{{color:#0b6b3a}} .plabel.prd{{color:#a01d1d}} .plabel.ocr{{color:#1f4e9c}} .plabel.before{{color:#8a5a00}} .dims{{font-weight:400;color:#8893a5;font-size:11.5px}}
.pane img{{display:block;width:100%;height:auto;border:1px solid #eef1f5;border-radius:6px}} .orig{{margin-top:9px;font-size:13px;color:#5a6678}}
.repo{{display:inline-block;padding:3px 10px;margin:2px 4px 2px 0;border:1px solid #cbd5e4;border-radius:999px;text-decoration:none;color:#1f4e9c;background:#f7faff}} .repo.on{{border-color:#1f4e9c;background:#e8f1ff;font-weight:700}}
.ocrrow{{margin-top:16px}} .ocrrow img{{display:block;width:100%;height:auto;border:1px solid #eef1f5;border-radius:6px}}
table{{width:100%;border-collapse:collapse;margin-top:10px;font-size:13px}} th,td{{border:1px solid #e2e7ee;padding:6px 8px;text-align:left;vertical-align:top}} th{{background:#f3f6fb;color:#33415c;font-weight:600}}
tr.hl td{{background:#fff1f1;color:#a01d1d;font-weight:700}} .ok{{color:#0b6b3a;font-weight:700}} .bad{{color:#a01d1d;font-weight:700}}
</style></head><body><div class="wrap">
<h1>A1-23 · Task 3 第 2 题修复对照 + 8 个 bad case 回归</h1>
<div class="top">评测口径：先规则 0 容差（逐片 miss/extra 与片数/页序），flag 交 deepseek-flash VLM judge。每题左 = 标准标注裁图，右 = 识别结果裁图（同页多片段按原页绝对坐标重叠合成）。</div>

<section class="case">
  <div class="title">Task 3 · 第 2 题　<span class="st">已修复：2 片对齐；严格 flag 仅因参考左框截断分式，judge pass</span></div>
  <div class="sub">标准 2 片 → 预测 2 片（A1-22 为 3 片：左片 + y 小片 [1303,1080,1325,1099] + 缺顶配图 [1230,1099,1725,1432]）。A1-23 预测：左片 {pq['fragments'][0]['bbox']}、右片（完整配图+分式）{pq['fragments'][1]['bbox']}。</div>
  <div class="sub">严格口径：左片 miss={fr0['miss_px']} / extra={fr0['extra_px']}，右片 miss=0 / extra=0。miss=317 全部是参考左框 [205,1116,1266,1426] 里的分式左半（x 1234–1265）：参考左框把分式标签截断在 x=1266，且参考右框 [1224,1073,1736,1429] 从 x=1224 开始，两框在 x 1224–1266 重叠（标注重叠问题）。预测把完整分式保留在完整配图片段中，左片正文/选项完整无截断。</div>
  <div class="sub">VLM judge：<b>{j2['verdict']}</b>（{j2['category']} / {j2['confidence']}）—— {j2['reason']}。</div>
  <div class="sub">修复要点：A1-22 中图文并排 run 被误拆成 y 小片 + 缺顶配图；A1-23 的 <code>major_split</code> 图文拆分守卫（显著图块只在单侧、图侧高度 ≥1.15× 文本侧、缝隙贴近图块边缘）与 <code>only_vertical</code> 混合 run 约束使配图保持完整 1 片。另尝试过把分式并回左片（attach_text_owned_ink），会把图边墨迹带入左片且右缘贴字，judge 判 truncation，已回退。</div>
  <div class="orig">原图链接（Task 3 完整页，新标签打开）：{links}</div>
  <div class="pair">
    <div class="pane"><div class="plabel std">标准标注（2 片按原页绝对坐标重叠合成）<span class="dims">{rs[0]}×{rs[1]}</span></div><a href="{rb}" target="_blank"><img src="{rb}"></a></div>
    <div class="pane"><div class="plabel prd">识别结果（修复后，2 片按原页绝对坐标重叠合成）<span class="dims">{ps[0]}×{ps[1]}</span></div><a href="{pb}" target="_blank"><img src="{pb}"></a></div>
  </div>
  <div class="trio">
    <div class="pane"><div class="plabel std">标准右片（完整配图+分式）<span class="dims">{ls_ref[0]}×{ls_ref[1]}</span></div><a href="{lb_ref}" target="_blank"><img src="{lb_ref}"></a></div>
    <div class="pane"><div class="plabel before">修复前 A1-22 右片（缺顶 + 多出 y 小片）<span class="dims">{ls_22[0]}×{ls_22[1]}</span></div><a href="{lb_22}" target="_blank"><img src="{lb_22}"></a></div>
    <div class="pane"><div class="plabel prd">修复后 A1-23 右片（完整）<span class="dims">{ls_new[0]}×{ls_new[1]}</span></div><a href="{lb_new}" target="_blank"><img src="{lb_new}"></a></div>
  </div>
  <div class="ocrrow">
    <div class="plabel ocr">OCR 识别结果（Qwen3.5-OCR 行框 + 文字；红框 = 分式标签行）<span class="dims">{osz[0]}×{osz[1]}</span></div>
    <a href="{ob}" target="_blank"><img src="{ob}"></a>
    <table><thead><tr><th>OCR 文字</th><th>行框 [x0, y0, x1, y1]</th><th>尺寸</th></tr></thead><tbody>{''.join(trs)}</tbody></table>
  </div>
</section>

<section class="case">
  <div class="title">8 个 bad case 最终状态（规则 0 容差 → judge）</div>
  <table><thead><tr><th>Case</th><th>状态</th><th>规则指标</th><th>judge</th></tr></thead><tbody>{''.join(sum_rows)}</tbody></table>
  <div class="sub">8 / 8 全部通过（6 题规则直接通过，2 题规则 flag → judge pass）；19 Task 全量回归见 <code>regression19_report.html</code>。</div>
</section>
</div></body></html>'''
    out = OUT / "t3_q2_fix_compare.html"
    out.write_text(html, encoding="utf8")
    print("wrote", out, round(out.stat().st_size / 1024, 1), "KB")


if __name__ == "__main__":
    main()
