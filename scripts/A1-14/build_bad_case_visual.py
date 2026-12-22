"""Visual report for the final 2 bad cases of A1-14 (T4 Q5/Q6: residual block B25 spans both)."""
import base64
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
PROJ = HERE.parents[1]
D14 = PROJ / "data/A1-14"
OUT = PROJ / "results/A1-14"
IMG = D14 / "input/t4-page1.jpg"
IGN = 170

GREEN = (20, 200, 90)
RED = (245, 60, 60)
ORANGE = (255, 165, 0)
BLUE = (60, 150, 255)
MAGENTA = (255, 0, 200)
CYAN = (0, 220, 235)
BLANK = (255, 225, 40)


def font(size, bold=True):
    cands = ["C:/Windows/Fonts/msyhbd.ttc", "C:/Windows/Fonts/msyh.ttc"] if bold else ["C:/Windows/Fonts/msyh.ttc"]
    cands += ["C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf"]
    for p in cands:
        try:
            return ImageFont.truetype(p, size)
        except Exception:
            pass
    return ImageFont.load_default()


def chip(d, xy, text, color, fsize=17):
    f = font(fsize)
    tw = d.textlength(text, font=f)
    x, y = xy
    d.rectangle([x, y, x + tw + 12, y + fsize + 8], fill=(10, 14, 22, 238), outline=color + (255,), width=2)
    d.text((x + 6, y + 2), text, fill=color + (255,), font=f)


def build_view(base, ink, crop, scale, boxes_ref, boxes_pred, blocks, q5_ids, q6_ids, b25_id, extra_mask, miss_mask):
    x0, y0, x1, y1 = crop
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(base.width, x1), min(base.height, y1)
    im = base.crop((x0, y0, x1, y1)).resize(((x1 - x0) * scale, (y1 - y0) * scale), Image.LANCZOS).convert("RGBA")
    arr = np.array(im).astype(np.float32)

    # highlight blank band y883-900 inside B25 x240-814 (behind boxes)
    by0, by1 = 883, 901
    bx0, bx1 = 240, 814
    ov = Image.new("RGBA", im.size, (0, 0, 0, 0))
    od = ImageDraw.Draw(ov)
    od.rectangle([(bx0 - x0) * scale, (by0 - y0) * scale, (bx1 - x0) * scale, (by1 - y0) * scale],
                 fill=BLANK + (55,))
    im = Image.alpha_composite(im, ov)
    arr = np.array(im).astype(np.float32)

    for m, col in [(miss_mask, CYAN), (extra_mask, MAGENTA)]:
        sub = m[y0:y1, x0:x1]
        if sub.any():
            up = np.kron(sub, np.ones((scale, scale), dtype=bool))
            arr[up] = arr[up] * 0.15 + np.array(col + (255,), dtype=np.float32) * 0.85
    base_im = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).convert("RGBA")
    ov2 = Image.new("RGBA", base_im.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov2)

    def rect(b, col, w):
        rx0, ry0, rx1, ry1 = [(v - o) * scale for v, o in zip(b, (x0, y0, x0, y0))]
        if rx1 < 0 or ry1 < 0 or rx0 > base_im.width or ry0 > base_im.height:
            return
        d.rectangle([rx0, ry0, rx1, ry1], outline=col + (255,), width=w)

    # blocks: ignored dashed-ish blue; Q5/Q6 kept light boxes; B25 thick orange
    for b in blocks:
        bid = b["id"]
        if bid == b25_id:
            rect([b["x0"], b["y0"], b["x1"], b["y1"]], ORANGE, max(4, scale + 1))
        elif bid in q5_ids or bid in q6_ids:
            col = (255, 200, 80) if bid in q5_ids else (150, 220, 255)
            rect([b["x0"], b["y0"], b["x1"], b["y1"]], col, 2)
        elif b["kind"] == "text" or bid in ("B1", "B2"):
            pass
    # ref/pred boxes
    for b in boxes_ref:
        rect(b, GREEN, 3)
    for b in boxes_pred:
        rect(b, RED, 3)

    # labels
    xw, yw = base_im.width, base_im.height
    chip(d, (8, 6), "ref Q5", GREEN, 16)
    chip(d, (100, 6), "ref Q6", GREEN, 16)
    chip(d, (192, 6), "pred Q5", RED, 16)
    chip(d, (288, 6), "pred Q6", RED, 16)
    b = next(x for x in blocks if x["id"] == b25_id)
    chip(d, ((b["x0"] - x0) * scale + 6, (b["y0"] - y0) * scale + 6), f"{b25_id} 残差图块 跨 Q5/Q6", ORANGE, 17)
    if y1 > 890 and y0 < 900:
        chip(d, ((bx0 - x0) * scale + 6, (by0 - y0) * scale - 26 if (by0 - y0) * scale > 30 else (by1 - y0) * scale + 4),
             "空白带 y883–900（18px，被膨胀桥接）", (255, 225, 40), 15)
    return Image.alpha_composite(base_im, ov2).convert("RGB")


def b64(im):
    buf = io.BytesIO(); im.save(buf, "JPEG", quality=88, optimize=True)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def main():
    page = Image.open(IMG).convert("RGB")
    gray = np.array(Image.open(IMG).convert("L"))
    ink = gray < IGN
    blocks = json.loads((D14 / "candidates/t4/blocks.json").read_text(encoding="utf8"))["blocks"]
    post = json.loads((D14 / "group_prompt_v3_post_addfix/predictions.json").read_text(encoding="utf8"))
    t4 = [t for t in post["tasks"] if t["task"] == 4][0]
    g = t4["grouping"]
    qmap = {}
    for q in g["questions"]:
        if str(q["number"]) in ("5", "6"):
            qmap[str(q["number"])] = q
    q5 = qmap["5"]; q6 = qmap["6"]
    q5_ids = set(q5["block_ids"]); q6_ids = set(q6["block_ids"])
    bad = json.loads((D14 / "group_prompt_v3_post_addfix/bad_cases.json").read_text(encoding="utf8"))
    bc = {c["case_id"]: c for c in bad["cases"]}
    c5, c6 = bc["T4-5-0"], bc["T4-6-0"]
    ref5, pred5 = c5["reference"]["fragments"][0]["bbox"], c5["prediction"]["fragments"][0]["bbox"]
    ref6, pred6 = c6["reference"]["fragments"][0]["bbox"], c6["prediction"]["fragments"][0]["bbox"]

    def mask_of(b, shape):
        m = np.zeros(shape, bool); m[b[1]:b[3], b[0]:b[2]] = True; return m
    rm5, pm5 = mask_of(ref5, ink.shape), mask_of(pred5, ink.shape)
    rm6, pm6 = mask_of(ref6, ink.shape), mask_of(pred6, ink.shape)
    extra = ink & pm5 & ~rm5
    miss = ink & rm6 & ~pm6

    ov = build_view(page, ink, (78, 700, 850, 1045), 2, [ref5, ref6], [pred5, pred6],
                    blocks, q5_ids, q6_ids, "B25", extra, miss)
    zm = build_view(page, ink, (95, 805, 845, 1015), 2, [ref5, ref6], [pred5, pred6],
                    blocks, q5_ids, q6_ids, "B25", extra, miss)
    vdir = OUT / "visual"; vdir.mkdir(parents=True, exist_ok=True)
    ov.save(vdir / "T4-56_overview.png"); zm.save(vdir / "T4-56_zoom.png")

    cdir = D14 / "group_prompt_v3_post/crops"
    crops = {}
    for k, rel in [("r5", "reference/t4-ref-05.png"), ("p5", "predicted/t4-post-05.png"),
                   ("r6", "reference/t4-ref-06.png"), ("p6", "predicted/t4-post-06.png")]:
        crops[k] = b64(Image.open(cdir / rel).convert("RGB"))

    blk_rows = []
    for bid in q5["block_ids"] + q6["block_ids"]:
        b = next(x for x in blocks if x["id"] == bid)
        who = "Q5" if bid in q5_ids else "Q6"
        blk_rows.append(f"<tr class='{'hl' if bid == 'B25' else ''}'><td><code>{bid}</code></td><td>{who}</td>"
                        f"<td>{[b['x0'], b['y0'], b['x1'], b['y1']]}</td><td>{b['kind']}</td>"
                        f"<td>{b['text'][:70]}</td></tr>")
    html = f"""<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>A1-14 5 Task 剩余 Bad Case 可视化 · T4 Q5/Q6</title>
<style>
:root {{ --bg:#0b0f17; --panel:#121826; --line:#253046; --text:#e7ecf5; --muted:#93a1b8; }}
* {{ box-sizing:border-box; }} body {{ margin:0; background:var(--bg); color:var(--text); font-family:"Segoe UI","Microsoft YaHei",system-ui,sans-serif; }}
.wrap {{ max-width:1280px; margin:0 auto; padding:26px 20px 60px; }}
h1 {{ font-size:23px; margin:0 0 8px; }} h2 {{ font-size:18px; margin:4px 0 0; }}
.sub {{ color:var(--muted); font-size:14px; line-height:1.65; }}
.eyebrow {{ font-size:11px; letter-spacing:.12em; color:var(--muted); }}
.stats {{ display:flex; flex-wrap:wrap; gap:10px; margin:16px 0 22px; }}
.stat {{ background:var(--panel); border:1px solid var(--line); border-radius:10px; padding:10px 14px; font-size:13px; }}
.stat b {{ color:#fff; font-size:16px; display:block; }}
.card {{ background:var(--panel); border:1px solid var(--line); border-radius:14px; padding:18px; margin:18px 0 26px; }}
.chips {{ display:flex; flex-wrap:wrap; gap:6px; margin-top:8px; }}
.chip {{ font-size:12px; background:#0e1422; border:1px solid var(--line); border-radius:999px; padding:4px 10px; }}
.chip.ref {{ border-color:#14c85a; color:#7ef2a8; }} .chip.pred {{ border-color:#f53c3c; color:#ff9a9a; }}
.chip.bad {{ border-color:#ff00c8; color:#ff9ee6; }} .chip.warn {{ border-color:#ffa500; color:#ffd28a; }}
.legend {{ display:flex; flex-wrap:wrap; gap:14px; margin:12px 0 14px; font-size:12px; color:#c7d2e5; }}
.legend i {{ display:inline-block; width:14px; height:10px; border:2px solid; vertical-align:middle; margin-right:5px; }}
.grid2 {{ display:grid; grid-template-columns:1.15fr 1fr; gap:14px; }}
.grid2.small {{ grid-template-columns:1fr 1fr; margin-top:12px; }}
@media (max-width:900px) {{ .grid2 {{ grid-template-columns:1fr; }} }}
figure {{ margin:0; background:#0a0e16; border:1px solid var(--line); border-radius:10px; overflow:hidden; }}
figcaption {{ font-size:12px; color:var(--muted); padding:8px 10px; border-bottom:1px solid var(--line); }}
figure img {{ display:block; width:100%; height:auto; }}
table {{ width:100%; border-collapse:collapse; margin-top:12px; font-size:12.5px; }}
th,td {{ border:1px solid var(--line); padding:6px 8px; text-align:left; }}
th {{ background:#0e1422; color:#aebbd0; }} tr.hl td {{ background:#2a1e08; color:#ffd28a; }}
code {{ color:#ffd28a; }} .note {{ background:#0e1422; border:1px solid var(--line); border-radius:10px; padding:12px 14px; font-size:13px; line-height:1.7; margin-top:14px; }}
</style></head><body><div class="wrap">
<h1>A1-14 · 5 Task dev 剩余 Bad Case 可视化：T4 Q5 / Q6</h1>
<div class="sub">候选块 + VLM 分组（prompt_v3）+ 连通域后处理：<b>93/95（97.89%）</b>、Task 4/5（T1/T2/T3/T5 全对）；剩余 2 题同在 T4，且是<b>同一个根因</b>：残差图块 B25 跨 Q5 选项与 Q6 题干公式合并。<br>
注：T5 的 Q1/Q8 与 3 Task 同型边界问题已被后处理修复（此处未列，见 A1-14 报告）。</div>
<div class="stats">
  <div class="stat"><b>93 / 95</b>严格正确（97.89%）</div>
  <div class="stat"><b>Task 4 / 5</b>T1 19/19 · T2 19/19 · T3 15/15 · T4 20/22 · T5 20/20</div>
  <div class="stat"><b>T4 Q5</b>extra 2294px（IoU 0.6145）</div>
  <div class="stat"><b>T4 Q6</b>miss 197px（IoU 0.7645）</div>
  <div class="stat"><b>同一根因</b>残差块 B25 跨题合并</div>
</div>
<section class="card">
  <div class="eyebrow">CASE T4-5-0 + T4-6-0</div>
  <h2>T4 Q5 / Q6 · B25 一个残差块同时覆盖两道题</h2>
  <div class="chips">
    <span class="chip ref">Q5 ref [105,733,820,887]</span>
    <span class="chip pred">Q5 pred [101,730,819,979]</span>
    <span class="chip bad">Q5 extra 2294px</span>
    <span class="chip ref">Q6 ref [105,881,820,1019]</span>
    <span class="chip pred">Q6 pred [103,909,807,1022]</span>
    <span class="chip bad">Q6 miss 197px</span>
    <span class="chip warn">B25 [240,832,814,975]</span>
  </div>
  <div class="legend">
    <span><i style="border-color:#14c85a"></i>参考框 ref（Q5/Q6）</span>
    <span><i style="border-color:#f53c3c"></i>预测框 pred（Q5/Q6）</span>
    <span><i style="border-color:#ffa500"></i>B25 残差图块</span>
    <span><i style="border-color:#ffc850"></i>Q5 保留块</span>
    <span><i style="border-color:#96dcff"></i>Q6 保留块</span>
    <span><b style="color:#ff00c8">■</b> extra 墨迹（Q5）</span>
    <span><b style="color:#00dceb">■</b> miss 墨迹（Q6）</span>
    <span><b style="color:#ffe128">■</b> 空白带 y883–900（18px）</span>
  </div>
  <div class="grid2">
    <figure><figcaption>局部放大：B25 覆盖 Q5 选项 C/D（y832–882）+ Q6 集合公式（y901–975），中间 18px 空白被膨胀桥接</figcaption><img src="{b64(zm)}"></figure>
    <figure><figcaption>整题范围：Q5/Q6 参考框、预测框与 B25 位置</figcaption><img src="{b64(ov)}"></figure>
  </div>
  <div class="grid2 small">
    <figure><figcaption>Q5 参考裁图（ref）</figcaption><img src="{crops['r5']}"></figure>
    <figure><figcaption>Q5 预测裁图（pred：底部多出 B25 带入的 Q6 公式区，extra 2294px）</figcaption><img src="{crops['p5']}"></figure>
    <figure><figcaption>Q6 参考裁图（ref）</figcaption><img src="{crops['r6']}"></figure>
    <figure><figcaption>Q6 预测裁图（pred：顶部缺集合公式区，miss 197px）</figcaption><img src="{crops['p6']}"></figure>
  </div>
  <table><thead><tr><th>块</th><th>归属</th><th>bbox</th><th>类型</th><th>OCR 文本</th></tr></thead>
  <tbody>{''.join(blk_rows)}</tbody></table>
  <div class="note"><b>根因：</b>RapidOCR 没识别出 Q5 选项 C/D 与 Q6 的集合公式区；残差墨迹膨胀时把 B25 内部 y883–900 的 18px 空白行桥接起来，合并成一个 742×143px 的大 figure 块 B25；VLM 只能整块归给 Q5。<br>
  <b>修复方向（候选生成层）：</b>残差图块合并后按块内全宽空白行拆分（块高 &gt; 3–4 字号必查）；残差块不得跨越已知题号锚点行（按锚点上方空白行截断）；或减小膨胀核再聚类。修后预期 T4 Q5/Q6 拆对归属、5 Task 达 95/95。</div>
</section>
<div class="sub">生成脚本：scripts/A1-14/build_bad_case_visual.py ｜ 数据：data/A1-14/candidates/t4/blocks.json、group_prompt_v3_post_addfix/{{predictions,bad_cases}}.json</div>
</div></body></html>"""
    (OUT / "bad_case_visual.html").write_text(html, encoding="utf8")
    print("wrote", OUT / "bad_case_visual.html", len(html) // 1024, "KB")


if __name__ == "__main__":
    main()
