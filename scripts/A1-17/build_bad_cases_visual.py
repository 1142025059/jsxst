"""Visual report for A1-17 (9 Task V1) remaining 3 bad cases: T7 Q13/Q14 multi-region, T8 Q2 39px threshold."""
import base64, io, json
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
PROJ = HERE.parents[1]
D = PROJ / "data/A1-17"
OUT = PROJ / "results/A1-17"
GREEN = (20, 200, 90); RED = (245, 60, 60); ORANGE = (255, 160, 20); MAGENTA = (255, 0, 200); CYAN = (0, 220, 235); BLUE = (60, 150, 255)
INK = 170


def font(size, bold=True):
    for p in (["C:/Windows/Fonts/msyhbd.ttc", "C:/Windows/Fonts/msyh.ttc"] if bold else ["C:/Windows/Fonts/msyh.ttc"]) + ["C:/Windows/Fonts/arialbd.ttf"]:
        try:
            return ImageFont.truetype(p, size)
        except Exception:
            pass
    return ImageFont.load_default()


def chip(d, xy, text, color, fsize=16):
    f = font(fsize)
    tw = d.textlength(text, font=f)
    x, y = xy
    d.rectangle([x, y, x + tw + 12, y + fsize + 8], fill=(10, 14, 22, 238), outline=color + (255,), width=2)
    d.text((x + 6, y + 2), text, fill=color + (255,), font=f)


def render(page_path, crop, scale, refs, preds, extra_masks, blocks=(), label_chips=()):
    base = Image.open(page_path).convert("RGB")
    gray = np.array(Image.open(page_path).convert("L"))
    ink = gray < INK
    x0, y0, x1, y1 = crop
    x0, y0 = max(0, x0), max(0, y0); x1, y1 = min(base.width, x1), min(base.height, y1)
    im = base.crop((x0, y0, x1, y1)).resize((int(round((x1 - x0) * scale)), int(round((y1 - y0) * scale))), Image.LANCZOS).convert("RGBA")
    arr = np.array(im).astype(np.float32)
    for m, col in extra_masks:
        sub = m[y0:y1, x0:x1]
        if sub.any():
            up = np.kron(sub, np.ones((scale, scale), dtype=bool))
            arr[up] = arr[up] * 0.12 + np.array(col + (255,), dtype=np.float32) * 0.88
    base_im = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).convert("RGBA")
    ov = Image.new("RGBA", base_im.size, (0, 0, 0, 0)); d = ImageDraw.Draw(ov)

    def rect(b, col, w, fill=None):
        rx0, ry0, rx1, ry1 = [(v - o) * scale for v, o in zip(b, (x0, y0, x0, y0))]
        if fill:
            d.rectangle([rx0, ry0, rx1, ry1], fill=col + (fill,))
        d.rectangle([rx0, ry0, rx1, ry1], outline=col + (255,), width=w)

    for b, color in blocks:
        rect([b["x0"], b["y0"], b["x1"], b["y1"]], color, 3)
    for b in refs:
        rect(b, GREEN, 3)
    for b in preds:
        rect(b, RED, 3, fill=35)
    for txt, col, xy in label_chips:
        chip(d, xy, txt, col, 16)
    return Image.alpha_composite(base_im, ov).convert("RGB")


def mask_union(shape, boxes):
    m = np.zeros(shape, bool)
    for b in boxes:
        m[max(0, int(b[1])):max(0, int(b[3])), max(0, int(b[0])):max(0, int(b[2]))] = True
    return m


def b64(im):
    buf = io.BytesIO(); im.save(buf, "JPEG", quality=87, optimize=True)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def main():
    gray7 = np.array(Image.open(D / "input/t7-page2.jpg").convert("L")); ink7 = gray7 < INK
    gray8 = np.array(Image.open(D / "input/t8-page1.jpg").convert("L")); ink8 = gray8 < INK
    ref13 = [[153, 1821, 1509, 1904], [153, 1904, 1087, 1921]]
    pred13 = [[152, 1819, 1500, 1917]]
    ref14 = [[153, 1929, 1088, 2139], [1129, 1905, 1514, 2213]]
    pred14 = [[152, 1912, 1506, 2207]]
    rm13, pm13 = mask_union(ink7.shape, ref13), mask_union(ink7.shape, pred13)
    rm14, pm14 = mask_union(ink7.shape, ref14), mask_union(ink7.shape, pred14)
    ex13 = ink7 & pm13 & ~rm13
    ex14 = ink7 & pm14 & ~rm14
    miss13 = ink7 & rm13 & ~pm13
    miss14 = ink7 & rm14 & ~pm14
    print("T7 Q13 extra", int(ex13.sum()), "miss", int(miss13.sum()), "Q14 extra", int(ex14.sum()), "miss", int(miss14.sum()))
    # T8 Q2
    ref82, pred82 = [105, 407, 820, 557], [102, 410, 821, 566]
    rm, pm = mask_union(ink8.shape, [ref82]), mask_union(ink8.shape, [pred82])
    ex8 = ink8 & pm & ~rm
    print("T8 Q2 extra", int(ex8.sum()))

    blocks = json.loads((D / "candidates/t7/blocks.json").read_text(encoding="utf8"))["blocks"]
    by = {b["id"]: b for b in blocks}
    b66 = by["B66"]
    q14_ids = ["B67", "B68", "B69", "B70", "B71", "B72", "B73", "B66"]
    block_ov = [(b66, ORANGE)] + [(by[i], (255, 200, 90)) for i in q14_ids if i != "B66"] + [(by["B65"], (255, 200, 90))]

    ov7 = render(D / "input/t7-page2.jpg", (110, 1785, 1545, 2235), 1, ref13 + ref14, pred13 + pred14,
                 [(ex13, MAGENTA), (ex14, MAGENTA), (miss13, CYAN), (miss14, CYAN)], block_ov,
                 [("Q14 左文字 ref/预测框", GREEN, (10, 6)), ("B66 电路图", ORANGE, (150, 6)),
                  ("pred 合并成一个大框", RED, (270, 6)), ("洋红=extra 墨迹", MAGENTA, (455, 6))])
    zm14 = render(D / "input/t7-page2.jpg", (980, 1880, 1555, 2240), 2, ref14, pred14,
                  [(ex14, MAGENTA), (miss14, CYAN)], block_ov,
                  [("Q14 右图 ref [1129,1905]", GREEN, (8, 6)), ("pred 一框罩左右", RED, (220, 6)),
                   ("B66", ORANGE, (410, 6))])
    zm13 = render(D / "input/t7-page2.jpg", (120, 1790, 1545, 1935), 1, ref13, pred13,
                  [(ex13, MAGENTA), (miss13, CYAN)], [],
                  [("Q13 ref 2 片（上宽 + 左下窄）", GREEN, (8, 6)), ("pred 单框", RED, (300, 6))])
    ov8 = render(D / "input/t8-page1.jpg", (85, 385, 845, 595), 2, [ref82], [pred82],
                 [(ex8, MAGENTA)], [],
                 [("ref Q2 (绿) vs pred (红)", GREEN, (8, 6)), ("extra 39px 在底边", MAGENTA, (240, 6))])
    zm8 = render(D / "input/t8-page1.jpg", (160, 535, 800, 575), 3, [ref82], [pred82],
                 [(ex8, MAGENTA)], [],
                 [("底部 3 行 y557–559, x188–783", MAGENTA, (8, 4))])

    vdir = OUT / "visual"; vdir.mkdir(parents=True, exist_ok=True)
    for name, im in [("T7_overview", ov7), ("T7_Q14_zoom", zm14), ("T7_Q13_zoom", zm13),
                     ("T8_Q2_overview", ov8), ("T8_Q2_zoom", zm8)]:
        im.save(vdir / f"{name}.png")

    def crop_b64(rel):
        base_dir = D / ("group_prompt_v3_post_addfix/crops" if rel.startswith("reference/") else "group_prompt_v3_post/crops")
        return b64(Image.open(base_dir / rel).convert("RGB"))
    cr = {k: crop_b64(v) for k, v in {
        "r13": "reference/t7-ref-13.png", "p13": "predicted/t7-post-13.png",
        "r14": "reference/t7-ref-14.png", "p14": "predicted/t7-post-14.png",
        "r82": "reference/t8-ref-02.png", "p82": "predicted/t8-post-02.png"}.items()}

    rows14 = "".join(
        f"<tr class='{'hl' if bid == 'B66' else ''}'><td>{bid}</td><td>{[by[bid]['x0'], by[bid]['y0'], by[bid]['x1'], by[bid]['y1']]}</td>"
        f"<td>{by[bid]['kind']}</td><td>{by[bid]['text'][:70]}</td></tr>" for bid in q14_ids)

    html = f"""<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>A1-17 9 Task 剩余 Bad Case 可视化</title>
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
<h1>A1-17 · 9 Task V1 剩余 Bad Case 可视化（3 题 / 2 类根因）</h1>
<div class="sub">当前 OCR+VLM 方案（qwen3.5-ocr 行识别 + deepseek 分组 prompt_v3 + 墨迹归属后处理）：<b>174/177（98.31%）、Task 7/9</b>。<br>
剩余：<b>T7 Q13/Q14 = 多区域未拆 fragment（同一个根因，pred 1 片 vs ref 2 片）</b>；<b>T8 Q2 = 已知 39px 阈值边界（BC-15 同型，内容完整）</b>。</div>
<div class="stats">
  <div class="stat"><b>174 / 177</b>严格正确（98.31%）</div>
  <div class="stat"><b>Task 7 / 9</b>T1–T6、T9 全对</div>
  <div class="stat"><b>T7 Q13 / Q14</b>pred 1 片 vs ref 2 片；pairwise extra 608 / 10,543px</div>
  <div class="stat"><b>T8 Q2</b>extra 39px &gt; 30px 阈值，IoU 0.9195</div>
</div>

<section class="card">
  <div class="eyebrow">CASE T7-13-0 + T7-14-0（test Task7 · p2）</div>
  <h2>T7 Q13 / Q14 · 同栏内多区域（L 形 / 左右并列）没有拆多个 fragment</h2>
  <div class="chips">
    <span class="chip ref">Q13 ref: [153,1821,1509,1904] + [153,1904,1087,1921]</span>
    <span class="chip pred">Q13 pred: [152,1819,1500,1917]</span>
    <span class="chip bad">Q13 fragment 1 vs 2 · 指标 extra 608px（并集 extra 207）</span>
    <span class="chip ref">Q14 ref: [153,1929,1088,2139] + [1129,1905,1514,2213]</span>
    <span class="chip pred">Q14 pred: [152,1912,1506,2207]</span>
    <span class="chip bad">Q14 fragment 1 vs 2 · 指标 extra 10,543px（并集 miss 99 / extra 3）</span>
    <span class="chip warn">VLM 分组正确：Q14 含 B66（电路图）+ B67–B73</span>
  </div>
  <div class="legend">
    <span><i style="border-color:#14c85a"></i>参考 fragments（绿，可多片）</span>
    <span><i style="border-color:#f53c3c"></i>预测 fragment（红）</span>
    <span><i style="border-color:#ffa500"></i>B66 右侧电路图块（已归 Q14）</span>
    <span><i style="border-color:#ffc85a"></i>Q14 其它保留块 / Q13 B65</span>
    <span><b style="color:#ff00c8">■</b> extra 墨迹（洋红）</span>
  </div>
  <figure><figcaption>整页区域：Q13 是 L 形（上面宽、左下窄）；Q14 是左右并列（左文字 + 右电路图），参考各拆 2 个 fragment；程序按 (page,column) 分组把同栏块并成一个矩形</figcaption><img src="{b64(ov7)}"></figure>
  <div class="grid2" style="margin-top:14px">
    <figure><figcaption>Q14 局部放大：左文字到 x1088，右侧电路图 B66 从 x1129 开始；预测单框（红）覆盖两者之间的空白与图形；对参考并集实际 extra 仅 3px、miss 99px，但 fragment_count=2 直接判错</figcaption><img src="{b64(zm14)}"></figure>
    <figure><figcaption>Q13 局部放大：参考 2 片（上宽 + 左下窄，避开右下方 Q14 电路图上沿），预测 1 片（对并集 extra 207px；程序指标 608px）</figcaption><img src="{b64(zm13)}"></figure>
  </div>
  <div class="grid2 small">
    <figure><figcaption>Q13 参考裁图（2 片拼接）</figcaption><img src="{cr['r13']}"></figure>
    <figure><figcaption>Q13 预测裁图（1 片，右侧多出区域）</figcaption><img src="{cr['p13']}"></figure>
    <figure><figcaption>Q14 参考裁图（左文字 + 右电路图）</figcaption><img src="{cr['r14']}"></figure>
    <figure><figcaption>Q14 预测裁图（一个 bbox 同时罩左右，含大片空白/异区域）</figcaption><img src="{cr['p14']}"></figure>
  </div>
  <table><thead><tr><th>Q14 block</th><th>bbox</th><th>类型</th><th>OCR 文本</th></tr></thead><tbody>{rows14}</tbody></table>
  <div class="note"><b>根因：</b>该页 layout 判定为单栏，左右并列的文字与电路图同属 (page,column)= (2,1)；fragment 生成只按 (page,column) 聚成 1 个矩形，没有按空间空白带拆多片。<br>
<b>指标说明：</b>程序按参考第 1 片与预测唯一片配对，所以 pairwise extra 显示 608 / 10,543px；按参考两片并集算，Q13 miss 0 / extra 207、Q14 miss 99 / extra 3。但 fragment_count_mismatch（1 vs 2）与 page_sequence_mismatch 已足以判错，核心是缺多区域拆分。<br>
  <b>修复方向：</b>同一 (page,column) 内对保留块做 x/y 大空白带聚类（x 间隙 &gt; 2–3×字号或页面宽 2–4% 即左右拆开；L 形用横向空白 + 纵向重叠切多矩形），v6/其余正常换行不受影响。</div>
</section>

<section class="card">
  <div class="eyebrow">CASE T8-2-0（test Task8 · p1）</div>
  <h2>T8 Q2 · 39px 阈值边界（内容完整，同 BC-15）</h2>
  <div class="chips">
    <span class="chip ref">ref [105,407,820,557]</span>
    <span class="chip pred">pred [102,410,821,566]</span>
    <span class="chip bad">miss 0 · extra 39px（&gt;30px 阈值）</span>
    <span class="chip">IoU 0.9195</span>
    <span class="chip warn">同 V1 T3-2 BC-15：人工此前判正确</span>
  </div>
  <div class="legend">
    <span><i style="border-color:#14c85a"></i>ref</span><span><i style="border-color:#f53c3c"></i>pred</span>
    <span><b style="color:#ff00c8">■</b> extra 39px：y557–559, x188–783（仅底部 3 行像素）</span>
  </div>
  <div class="grid2">
    <figure><figcaption>整题范围（绿=ref，红=pred，预测框底边多 3px）</figcaption><img src="{b64(ov8)}"></figure>
    <figure><figcaption>底边放大：extra 39px 集中在 y557–559 的 3 行像素（洋红）；题目内容不缺（miss 0）</figcaption><img src="{b64(zm8)}"></figure>
  </div>
  <div class="grid2 small">
    <figure><figcaption>参考裁图</figcaption><img src="{cr['r82']}"></figure>
    <figure><figcaption>预测裁图（内容完整，仅底边 3px 微差）</figcaption><img src="{cr['p82']}"></figure>
  </div>
  <div class="note">保留程序原始严格分（39px &gt; 30px 判 content_mismatch）；该题与 V1 早期 T3-2（BC-15）为同位置同型微差，人工终裁口径下可判正确 → 175/177（98.87%）；不调整 30px 阈值。</div>
</section>

<div class="sub">生成脚本：scripts/A1-17/build_bad_cases_visual.py ｜ 数据：data/A1-17/group_prompt_v3_post_addfix/bad_cases.json、candidates/t7/blocks.json、group_prompt_v3_post/crops</div>
</div></body></html>"""
    (OUT / "bad_cases_visual.html").write_text(html, encoding="utf8")
    print("wrote", OUT / "bad_cases_visual.html", len(html) // 1024, "KB")


if __name__ == "__main__":
    main()
