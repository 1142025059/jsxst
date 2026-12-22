"""Build focused visual report for A1-11 v3's 3 remaining bad cases (T3 Q1/Q8/Q14)."""
import base64
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
PROJ = HERE.parents[1]
A11 = PROJ / "data/A1-11"
OUT = PROJ / "results/A1-12"
IMG = A11 / "input/t3-page1.jpg"
INK = 170

GREEN = (20, 200, 90)
RED = (245, 60, 60)
BLUE = (40, 140, 255)
ORANGE = (255, 160, 20)
MAGENTA = (255, 0, 200)
CYAN = (0, 220, 235)

CASE_CFG = {
    "T3-1-0": dict(num="1", title="T3 Q1", zoom=(78, 266, 430, 365), scale=4,
                   note="B3 保留块框与已 ignored 标题 B2 重叠 8px"),
    "T3-8-0": dict(num="8", title="T3 Q8", zoom=(820, 250, 1020, 345), scale=4,
                   note="B53 末块框底边与已 ignored 标题 B54 重叠 3px"),
    "T3-14-0": dict(num="14", title="T3 Q14", zoom=(840, 1540, 1340, 1670), scale=3,
                    note="孤立杂块 B79「777」被 VLM 误归入 Q14"),
}


def font(size, bold=True):
    for p in ["C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf"]:
        try:
            return ImageFont.truetype(p, size)
        except Exception:
            pass
    return ImageFont.load_default()


def draw_chip(d, xy, text, color, fsize=22):
    f = font(fsize)
    x, y = xy
    tw = d.textlength(text, font=f)
    d.rectangle([x, y, x + tw + 14, y + fsize + 10], fill=(10, 14, 22, 235), outline=color, width=2)
    d.text((x + 7, y + 3), text, fill=color, font=f)


def make_view(base_rgb, base_mask, ref, pred, blocks, kept_ids, ignored_ids, crop, scale, highlight_extra=True):
    x0, y0, x1, y1 = crop
    W, H = base_rgb.size
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
    crop_im = base_rgb.crop((x0, y0, x1, y1)).resize(((x1 - x0) * scale, (y1 - y0) * scale), Image.LANCZOS).convert("RGB")
    arr = np.array(crop_im).astype(np.float32)

    # ink masks at original resolution
    Hp, Wp = base_mask.shape
    rm = np.zeros((Hp, Wp), bool); pm = np.zeros((Hp, Wp), bool)
    rm[ref[1]:ref[3], ref[0]:ref[2]] = True
    pm[pred[1]:pred[3], pred[0]:pred[2]] = True
    ink = base_mask
    extra = ink & pm & ~rm
    miss = ink & rm & ~pm
    for m, col, alpha in [(miss, CYAN, 0.85), (extra, MAGENTA, 0.85)]:
        sub = m[y0:y1, x0:x1]
        if sub.any():
            up = np.kron(sub, np.ones((scale, scale), dtype=bool))
            col_arr = np.array(col, dtype=np.float32)
            arr[up] = arr[up] * (1 - alpha) + col_arr * alpha
    crop_im = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).convert("RGBA")
    ov = Image.new("RGBA", crop_im.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)

    def rect_px(b, col, width, dash=False):
        rx0, ry0, rx1, ry1 = b
        rx0 = (rx0 - x0) * scale; ry0 = (ry0 - y0) * scale
        rx1 = (rx1 - x0) * scale; ry1 = (ry1 - y0) * scale
        if rx1 < 0 or ry1 < 0 or rx0 > crop_im.width or ry0 > crop_im.height:
            return
        if dash:
            # draw dashed outline
            for seg in ((rx0, ry0, rx1, ry0), (rx1, ry0, rx1, ry1), (rx1, ry1, rx0, ry1), (rx0, ry1, rx0, ry0)):
                xa, ya, xb, yb = seg
                L = max(abs(xb - xa), abs(yb - ya))
                n = max(1, int(L // 14))
                for i in range(0, n, 2):
                    t0, t1 = i / n, min(1, (i + 1) / n)
                    d.line([xa + (xb - xa) * t0, ya + (yb - ya) * t0, xa + (xb - xa) * t1, ya + (yb - ya) * t1],
                           fill=col + (255,), width=width)
        else:
            d.rectangle([rx0, ry0, rx1, ry1], outline=col + (255,), width=width)

    # blocks
    for b in blocks:
        if b["id"] in ignored_ids:
            rect_px([b["x0"], b["y0"], b["x1"], b["y1"]], BLUE, max(2, scale), dash=True)
            chip_at = ((b["x0"] - x0) * scale, (b["y0"] - y0) * scale - 26)
            if -40 < chip_at[0] < crop_im.width - 90 and -10 < chip_at[1] < crop_im.height:
                draw_chip(d, chip_at, f"{b['id']} ignored", BLUE, 18)
        elif b["id"] in kept_ids:
            rect_px([b["x0"], b["y0"], b["x1"], b["y1"]], ORANGE, max(2, scale - 1))
            chip_at = ((b["x0"] - x0) * scale, (b["y1"] - y0) * scale + 4)
            if -10 < chip_at[0] < crop_im.width - 110 and chip_at[1] < crop_im.height - 26:
                draw_chip(d, chip_at, f"{b['id']} kept", ORANGE, 18)
    # ref/pred
    rect_px(ref, GREEN, max(3, scale + 1))
    rect_px(pred, RED, max(3, scale + 1))
    draw_chip(d, (crop_im.width - 88, 8), "ref", GREEN, 20)
    draw_chip(d, (crop_im.width - 88, 44), "pred", RED, 20)
    out = Image.alpha_composite(crop_im, ov).convert("RGB")
    return out


def b64(im, fmt="PNG"):
    buf = io.BytesIO()
    im.save(buf, fmt, quality=88, optimize=True)
    mime = "image/png" if fmt == "PNG" else "image/jpeg"
    return f"data:{mime};base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def main():
    page = Image.open(IMG).convert("RGB")
    gray = np.array(Image.open(IMG).convert("L"))
    ink = gray < INK
    blocks = json.loads((A11 / "candidates/t3/blocks.json").read_text(encoding="utf8"))["blocks"]
    by_id = {b["id"]: b for b in blocks}
    pred = json.loads((A11 / "vlm_group/predictions.json").read_text(encoding="utf8"))
    t3 = [t for t in pred["tasks"] if t["task"] == 3][0]
    groups = {q["number"]: q for q in t3["grouping"]["questions"]}
    ignored = set(t3["grouping"]["ignored_blocks"])
    bad = json.loads((A11 / "vlm_group/bad_cases.json").read_text(encoding="utf8"))
    bad_by_id = {c["case_id"]: c for c in bad["cases"]}

    cards = []
    for cid, cfg in CASE_CFG.items():
        c = bad_by_id[cid]
        ref = c["reference"]["fragments"][0]["bbox"]
        predb = c["prediction"]["fragments"][0]["bbox"]
        m = c["metrics"][0]
        num = cfg["num"]
        kept_ids = set(groups[num]["block_ids"])
        # relevant ignored blocks on page near the case region
        ux0, uy0 = min(ref[0], predb[0]) - 20, min(ref[1], predb[1]) - 20
        ux1, uy1 = max(ref[2], predb[2]) + 20, max(ref[3], predb[3]) + 20
        rel_ign = set()
        for bid in ignored:
            b = by_id[bid]
            if b["page"] == 1 and not (b["x1"] < ux0 or b["x0"] > ux1 or b["y1"] < uy0 or b["y0"] > uy1):
                rel_ign.add(bid)
        rel_blocks = [b for b in blocks if b["page"] == 1 and (b["id"] in kept_ids or b["id"] in rel_ign)]
        overview_crop = (int(ux0), int(uy0), int(ux1), int(uy1))
        ov_im = make_view(page, ink, ref, predb, rel_blocks, kept_ids, rel_ign, overview_crop, 2)
        zm_im = make_view(page, ink, ref, predb, rel_blocks, kept_ids, rel_ign, cfg["zoom"], cfg["scale"])
        ref_crop = Image.open(A11 / f"vlm_group/crops/reference/t3-ref-{int(num):02d}.png").convert("RGB")
        pr_crop = Image.open(A11 / f"vlm_group/crops/predicted/t3-grp-{int(num):02d}.png").convert("RGB")
        vdir = OUT / "visual"; vdir.mkdir(parents=True, exist_ok=True)
        ov_im.save(vdir / f"{cid}_overview.png")
        zm_im.save(vdir / f"{cid}_zoom.png")
        cards.append(dict(
            id=cid, num=num, title=cfg["title"], note=cfg["note"],
            ref=ref, pred=predb, miss=m["miss_px"], extra=m["extra_px"], iou=m["iou"],
            kept=sorted(kept_ids, key=lambda x: int(x[1:])),
            ignored_near=sorted(rel_ign, key=lambda x: int(x[1:])),
            blocks=[dict(id=b["id"], bbox=[b["x0"], b["y0"], b["x1"], b["y1"]], kind=b["kind"],
                         text=b["text"][:40]) for b in rel_blocks],
            imgs=dict(overview=b64(ov_im, "JPEG"), zoom=b64(zm_im, "JPEG"), ref=b64(ref_crop, "JPEG"), pred=b64(pr_crop, "JPEG")),
        ))

    html_cards = []
    for cd in cards:
        blk_rows = "".join(
            f"<tr><td><code>{b['id']}</code> {'ignored' if b['id'] in cd['ignored_near'] else 'kept'}</td>"
            f"<td>{b['bbox']}</td><td>{b['kind']}</td><td>{b['text']}</td></tr>" for b in cd["blocks"])
        html_cards.append(f"""
<section class="card">
  <div class="head">
    <div>
      <div class="eyebrow">CASE {cd['id']}</div>
      <h2>{cd['title']} · {cd['note']}</h2>
    </div>
    <div class="chips">
      <span class="chip ref">ref {cd['ref']}</span>
      <span class="chip pred">pred {cd['pred']}</span>
      <span class="chip bad">miss {cd['miss']}px</span>
      <span class="chip bad">extra {cd['extra']}px</span>
      <span class="chip">IoU {cd['iou']}</span>
    </div>
  </div>
  <div class="legend">
    <span><i style="border-color:#14c85a"></i>参考框 ref</span>
    <span><i style="border-color:#f53c3c"></i>预测框 pred</span>
    <span><i style="border-color:#ffa014"></i>保留候选块 kept</span>
    <span><i class="dash" style="border-color:#288cff"></i>ignored 候选块</span>
    <span><b style="color:#ff00c8">■</b> extra 多余墨迹</span>
    <span><b style="color:#00dceb">■</b> miss 缺失墨迹</span>
  </div>
  <div class="grid2">
    <figure><figcaption>局部放大（边界/杂块细节）</figcaption><img src="{cd['imgs']['zoom']}"></figure>
    <figure><figcaption>整题范围（框与命中）</figcaption><img src="{cd['imgs']['overview']}"></figure>
  </div>
  <div class="grid2 small">
    <figure><figcaption>参考裁图（reference crop）</figcaption><img src="{cd['imgs']['ref']}"></figure>
    <figure><figcaption>预测裁图（prediction crop）</figcaption><img src="{cd['imgs']['pred']}"></figure>
  </div>
  <details><summary>候选块与分组（kept: {", ".join(cd['kept'])}；附近 ignored: {", ".join(cd['ignored_near']) or "无"}）</summary>
    <table><thead><tr><th>块</th><th>bbox</th><th>类型</th><th>OCR 文本</th></tr></thead><tbody>{blk_rows}</tbody></table>
  </details>
</section>""")

    html = f"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>A1-11 v3 剩余 3 个 Bad Case 可视化</title>
<style>
:root {{ --bg:#0b0f17; --panel:#121826; --line:#253046; --text:#e7ecf5; --muted:#93a1b8; }}
* {{ box-sizing:border-box; }}
body {{ margin:0; background:var(--bg); color:var(--text); font-family:"Segoe UI","Microsoft YaHei",system-ui,sans-serif; }}
.wrap {{ max-width:1280px; margin:0 auto; padding:28px 20px 60px; }}
h1 {{ font-size:24px; margin:0 0 6px; }}
.sub {{ color:var(--muted); font-size:14px; line-height:1.6; margin-bottom:8px; }}
.stats {{ display:flex; flex-wrap:wrap; gap:10px; margin:16px 0 22px; }}
.stat {{ background:var(--panel); border:1px solid var(--line); border-radius:10px; padding:10px 14px; font-size:13px; }}
.stat b {{ color:#fff; font-size:16px; display:block; }}
.card {{ background:var(--panel); border:1px solid var(--line); border-radius:14px; padding:18px; margin:18px 0 26px; }}
.head {{ display:flex; justify-content:space-between; gap:16px; flex-wrap:wrap; align-items:flex-start; }}
.eyebrow {{ font-size:11px; letter-spacing:.12em; color:var(--muted); }}
h2 {{ font-size:18px; margin:4px 0 0; }}
.chips {{ display:flex; flex-wrap:wrap; gap:6px; }}
.chip {{ font-size:12px; background:#0e1422; border:1px solid var(--line); border-radius:999px; padding:4px 10px; color:#cfd8e8; }}
.chip.ref {{ border-color:#14c85a; color:#7ef2a8; }}
.chip.pred {{ border-color:#f53c3c; color:#ff9a9a; }}
.chip.bad {{ border-color:#ff00c8; color:#ff9ee6; }}
.legend {{ display:flex; flex-wrap:wrap; gap:14px; margin:12px 0 14px; font-size:12px; color:#c7d2e5; }}
.legend i {{ display:inline-block; width:14px; height:10px; border:2px solid; vertical-align:middle; margin-right:5px; }}
.legend i.dash {{ border-style:dashed; }}
.grid2 {{ display:grid; grid-template-columns:1.15fr 1fr; gap:14px; }}
.grid2.small {{ margin-top:12px; grid-template-columns:1fr 1fr; }}
@media (max-width:900px) {{ .grid2 {{ grid-template-columns:1fr; }} }}
figure {{ margin:0; background:#0a0e16; border:1px solid var(--line); border-radius:10px; overflow:hidden; }}
figcaption {{ font-size:12px; color:var(--muted); padding:8px 10px; border-bottom:1px solid var(--line); }}
figure img {{ display:block; width:100%; height:auto; }}
details {{ margin-top:12px; font-size:13px; color:#cdd7e8; }}
summary {{ cursor:pointer; color:#9fc3ff; padding:6px 0; }}
table {{ width:100%; border-collapse:collapse; margin-top:8px; font-size:12px; }}
th,td {{ border:1px solid var(--line); padding:6px 8px; text-align:left; vertical-align:top; }}
th {{ background:#0e1422; color:#aebbd0; }}
code {{ color:#ffd28a; }}
.tip {{ color:var(--muted); font-size:12px; margin-top:6px; }}
</style></head><body><div class="wrap">
<h1>A1-11 v3 · 剩余 3 个 Bad Case 可视化</h1>
<div class="sub">3 Task 验证档（pilot4_v3）· Task 3 · 35 题中 32 题严格正确，剩余 3 题全部为小范围多余墨迹（内容主体完整）。<br>
两类根因：<b>几何重叠</b>（Q1/Q8：VLM 已正确 ignored 标题块，但保留块框与标题框重叠，并集+padding 带入标题笔画）与<b>语义误归</b>（Q14：孤立杂块 B79「777」被归入题目）。</div>
<div class="stats">
  <div class="stat"><b>32 / 35</b>严格正确（91.43%）</div>
  <div class="stat"><b>Task 2 / 3</b>T1 8/8 · T2 11/11 · T3 13/16</div>
  <div class="stat"><b>0 漏题 / 0 多题</b>预测 35 题 / 37 片</div>
  <div class="stat"><b>Q1 / Q8 = 几何</b>extra 215px / 91px</div>
  <div class="stat"><b>Q14 = 语义</b>extra 113px（B79「777」）</div>
</div>
{''.join(html_cards)}
<div class="tip">生成脚本：scripts/A1-12/build_bad_cases_visual.py；数据来源：data/A1-11/candidates/t3/blocks.json、data/A1-11/vlm_group/{{predictions,bad_cases}}.json。洋红色块为预测框内、参考框外的墨迹像素（extra）；青色为参考框内、预测框外的墨迹（miss）。</div>
</div></body></html>"""
    (OUT / "bad_cases_visual.html").write_text(html, encoding="utf8")
    print("wrote", OUT / "bad_cases_visual.html", len(html) // 1024, "KB")


if __name__ == "__main__":
    main()
