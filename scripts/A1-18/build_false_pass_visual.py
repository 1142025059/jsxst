"""Visual report for A1-18 false-pass audit: T2 Q16 (real false pass, page-edge artifact),
T8 Q8 (9px tolerance clip), T6 Q13/Q14 (6px dust swap)."""
import base64, io, json
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
PROJ = HERE.parents[1]
INP = PROJ / "data/A1-17/input"
D18 = PROJ / "data/A1-18"
POST = D18 / "group_prompt_v3_post_multi"
ADD = D18 / "group_prompt_v3_post_multi_addfix"
OUT = PROJ / "results/A1-18"
INK = 170

GREEN = (20, 200, 90); RED = (245, 60, 60); ORANGE = (255, 160, 20)
MAGENTA = (255, 0, 200); CYAN = (0, 220, 235); BLUE = (60, 150, 255); YELLOW = (255, 225, 40)

def font(size, bold=True):
    for p in (["C:/Windows/Fonts/msyhbd.ttc", "C:/Windows/Fonts/msyh.ttc"] if bold
              else ["C:/Windows/Fonts/msyh.ttc"]) + ["C:/Windows/Fonts/arialbd.ttf"]:
        try:
            return ImageFont.truetype(p, size)
        except Exception:
            pass
    return ImageFont.load_default()

def chip(d, xy, text, color, fs=15):
    f = font(fs)
    tw = d.textlength(text, font=f)
    x, y = xy
    d.rectangle([x, y, x + tw + 12, y + fs + 9], fill=(10, 14, 22, 240), outline=color + (255,), width=2)
    d.text((x + 6, y + 2), text, fill=color + (255,), font=f)

def render(page_name, crop, scale, refs, preds, extra=(), miss=(), blocks=(), labels=()):
    base = Image.open(INP / page_name).convert("RGB")
    gray = np.array(Image.open(INP / page_name).convert("L"))
    ink = gray < INK
    x0, y0, x1, y1 = crop
    W, H = base.size
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
    im = base.crop((x0, y0, x1, y1)).resize(((x1 - x0) * scale, (y1 - y0) * scale), Image.LANCZOS).convert("RGBA")
    arr = np.array(im).astype(np.float32)
    for m, col in [(miss, CYAN), (extra, MAGENTA)]:
        sub = m[y0:y1, x0:x1]
        if sub.any():
            up = np.kron(sub, np.ones((scale, scale), dtype=bool))
            arr[up] = arr[up] * 0.12 + np.array(col + (255,), dtype=np.float32) * 0.88
    base_im = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).convert("RGBA")
    ov = Image.new("RGBA", base_im.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    def rect(b, col, w, fill=None):
        rx0, ry0, rx1, ry1 = [(v - o) * scale for v, o in zip(b, (x0, y0, x0, y0))]
        if fill:
            d.rectangle([rx0, ry0, rx1, ry1], fill=col + (fill,))
        d.rectangle([rx0, ry0, rx1, ry1], outline=col + (255,), width=w)
    for item in blocks:
        b, col = item[0], item[1]
        w = item[2] if len(item) > 2 else max(2, scale - 1)
        rect([b["x0"], b["y0"], b["x1"], b["y1"]], col, w)
    for b in refs:
        rect(b, GREEN, max(3, scale))
    for b in preds:
        rect(b, RED, max(3, scale), fill=28)
    for text, col, xy in labels:
        chip(d, xy, text, col, 15)
    return Image.alpha_composite(base_im, ov).convert("RGB")

def b64(im):
    buf = io.BytesIO(); im.save(buf, "JPEG", quality=86, optimize=True)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

def mask_of(shape, boxes):
    m = np.zeros(shape, bool)
    for b in boxes:
        m[max(0, int(b[1])):max(0, int(b[3])), max(0, int(b[0])):max(0, int(b[2]))] = True
    return m

def main():
    pred = json.loads((ADD / "predictions.json").read_text(encoding="utf8"))
    ref = json.loads((PROJ / "data/A1-17/reference_source.json").read_text(encoding="utf8"))
    def qmap(tasks, ti):
        t = [x for x in tasks if x["task"] == ti][0]
        out = {}; cnt = {}
        for q in t["questions"]:
            n = str(q["number"]); k = (n, cnt.get(n, 0)); cnt[n] = cnt.get(n, 0) + 1; out[k] = q
        return out
    vdir = OUT / "visual"; vdir.mkdir(parents=True, exist_ok=True)

    # ---------- Case 1: T2 Q16 ----------
    pg = np.array(Image.open(INP / "t2-page3.jpg").convert("L")); ink = pg < INK; H, W = ink.shape
    r16 = [172, 1481, 1565, 1921]; p16 = [176, 1480, 1696, 1917]
    rm = mask_of(ink.shape, [r16]); pm = mask_of(ink.shape, [p16])
    ex = ink & pm & ~rm; ms = ink & rm & ~pm
    blocks = json.loads((PROJ / "data/A1-17/candidates/t2/blocks.json").read_text(encoding="utf8"))["blocks"]
    by = {b["id"]: b for b in blocks}
    post_pred = json.loads((POST / "predictions.json").read_text(encoding="utf8"))
    t2post = [x for x in post_pred["tasks"] if x["task"] == 2][0]
    q16 = [q for q in t2post["grouping"]["questions"] if str(q["number"]) == "16"][0]
    ids16 = q16["block_ids"]
    blk_ov = [(by[bid], ORANGE if bid == "B84" else (255, 205, 100)) for bid in ids16 if by[bid]["page"] == 3]
    ov1 = render("t2-page3.jpg", (150, 1450, 1696, 1950), 1, [r16], [p16], ex, ms, blk_ov,
                 [("ref [172,1481,1565,1921]", GREEN, (8, 6)), ("pred [176,1480,1696,1917] 右扩到页边 x=1696", RED, (8, 40)),
                  ("B84 页边残痕 4×19px", ORANGE, (8, 74)), ("洋红 = extra 26px", MAGENTA, (8, 108))])
    zm1 = render("t2-page3.jpg", (1540, 1500, 1696, 1625), 4, [r16], [p16], ex, ms,
                 [(by["B84"], ORANGE)], [("B84 [1692,1547,1696,1566]", ORANGE, (6, 6)),
                                         ("pred 右边 = 页边界 x1696", RED, (6, 42)),
                                         ("extra 墨迹 26px（洋红）", MAGENTA, (6, 78))])
    zm1b = render("t2-page3.jpg", (1560, 1520, 1696, 1590), 6, [r16], [p16], ex, ms,
                  [(by["B84"], ORANGE)], [("页右边缘残痕（洋红），4 列宽 × 19 行", MAGENTA, (6, 4))])
    for nm, im in [("FP_T2Q16_overview", ov1), ("FP_T2Q16_zoom", zm1)]:
        im.save(vdir / f"{nm}.png")
    ref_c1 = Image.open(ADD / "crops/reference/t2-ref-16.png").convert("RGB")
    pred_c1 = Image.open(POST / "crops/predicted/t2-multi-16.png").convert("RGB")

    # ---------- Case 2: T8 Q8 ----------
    pg8 = np.array(Image.open(INP / "t8-page1.jpg").convert("L")); ink8 = pg8 < INK
    r8 = [105, 1201, 820, 1341]; p8 = [102, 1209, 818, 1340]
    rm8 = mask_of(ink8.shape, [r8]); pm8 = mask_of(ink8.shape, [p8])
    ex8 = ink8 & pm8 & ~rm8; ms8 = ink8 & rm8 & ~pm8
    ov2 = render("t8-page1.jpg", (85, 1175, 840, 1360), 2, [r8], [p8], ex8, ms8, [],
                 [("ref [105,1201,820,1341]", GREEN, (8, 6)), ("pred [102,1209,818,1340]", RED, (8, 44)),
                  ("miss 9px = 分子 1 顶部 3 行（青）", CYAN, (8, 82))])
    zm2 = render("t8-page1.jpg", (430, 1195, 560, 1260), 6, [r8], [p8], ex8, ms8, [],
                 [("pred 顶 y1209（红）切掉 y1206–1208 的 9px", CYAN, (6, 4))])
    for nm, im in [("FP_T8Q8_overview", ov2), ("FP_T8Q8_zoom", zm2)]:
        im.save(vdir / f"{nm}.png")
    ref_c2 = Image.open(ADD / "crops/reference/t8-ref-08.png").convert("RGB")
    pred_c2 = Image.open(POST / "crops/predicted/t8-multi-08.png").convert("RGB")

    # ---------- Case 3: T6 Q13/Q14 dust ----------
    pg6 = np.array(Image.open(INP / "t6-page3.jpg").convert("L")); ink6 = pg6 < INK
    r13 = [287, 468, 1589, 605]; p13 = [294, 471, 1573, 599]
    r14 = [287, 609, 1584, 704]; p14 = [286, 599, 1575, 698]
    rm13 = mask_of(ink6.shape, [r13]); pm13 = mask_of(ink6.shape, [p13])
    rm14 = mask_of(ink6.shape, [r14]); pm14 = mask_of(ink6.shape, [p14])
    ex13 = ink6 & pm13 & ~rm13; ms13 = ink6 & rm13 & ~pm13
    ex14 = ink6 & pm14 & ~rm14; ms14 = ink6 & rm14 & ~pm14
    zm3 = render("t6-page3.jpg", (430, 560, 600, 640), 5, [r13, r14], [p13, p14],
                 ex13 | ex14, ms13 | ms14, [],
                 [("Q13 ref 底 y605 / pred 底 y599", GREEN, (6, 4)), ("Q14 ref 顶 y609 / pred 顶 y599", RED, (6, 40)),
                  ("尘点 [498,601,500,604] 6px：Q13 miss 6 + Q14 extra 6", MAGENTA, (6, 76))])
    zm3.save(vdir / "FP_T6Q1314_zoom.png")

    # ---------- HTML ----------
    blk_rows = "".join(
        f"<tr class='{'hl' if bid == 'B84' else ''}'><td><code>{bid}</code></td>"
        f"<td>[{by[bid]['x0']},{by[bid]['y0']},{by[bid]['x1']},{by[bid]['y1']}]</td><td>{by[bid]['kind']}</td>"
        f"<td>{by[bid]['text'][:80]}</td></tr>" for bid in ids16)

    css = """
:root { --bg:#0b0f17; --panel:#121826; --line:#253046; --text:#e7ecf5; --muted:#93a1b8; }
* { box-sizing:border-box; }
body { margin:0; background:var(--bg); color:var(--text); font-family:"Segoe UI","Microsoft YaHei",system-ui,sans-serif; }
.wrap { max-width:1280px; margin:0 auto; padding:26px 20px 60px; }
h1 { font-size:23px; margin:0 0 8px; } h2 { font-size:18px; margin:4px 0 0; }
.sub { color:var(--muted); font-size:14px; line-height:1.65; }
.eyebrow { font-size:11px; letter-spacing:.12em; color:var(--muted); }
.stats { display:flex; flex-wrap:wrap; gap:10px; margin:16px 0 22px; }
.stat { background:var(--panel); border:1px solid var(--line); border-radius:10px; padding:10px 14px; font-size:13px; }
.stat b { color:#fff; font-size:16px; display:block; }
.card { background:var(--panel); border:1px solid var(--line); border-radius:14px; padding:18px; margin:18px 0 26px; }
.chips { display:flex; flex-wrap:wrap; gap:6px; margin-top:8px; }
.chip { font-size:12px; background:#0e1422; border:1px solid var(--line); border-radius:999px; padding:4px 10px; }
.chip.ref { border-color:#14c85a; color:#7ef2a8; } .chip.pred { border-color:#f53c3c; color:#ff9a9a; }
.chip.bad { border-color:#ff00c8; color:#ff9ee6; } .chip.warn { border-color:#ffa500; color:#ffd28a; }
.legend { display:flex; flex-wrap:wrap; gap:14px; margin:12px 0 14px; font-size:12px; color:#c7d2e5; }
.legend i { display:inline-block; width:14px; height:10px; border:2px solid; vertical-align:middle; margin-right:5px; }
.grid2 { display:grid; grid-template-columns:1.15fr 1fr; gap:14px; }
.grid2.small { grid-template-columns:1fr 1fr; margin-top:12px; }
@media (max-width:900px) { .grid2 { grid-template-columns:1fr; } }
figure { margin:0; background:#0a0e16; border:1px solid var(--line); border-radius:10px; overflow:hidden; }
figcaption { font-size:12px; color:var(--muted); padding:8px 10px; border-bottom:1px solid var(--line); }
figure img { display:block; width:100%; height:auto; }
table { width:100%; border-collapse:collapse; margin-top:12px; font-size:12.5px; }
th,td { border:1px solid var(--line); padding:6px 8px; text-align:left; vertical-align:top; }
th { background:#0e1422; color:#aebbd0; } tr.hl td { background:#2a1e08; color:#ffd28a; }
code { color:#ffd28a; }
.note { background:#0e1422; border:1px solid var(--line); border-radius:10px; padding:12px 14px; font-size:13px; line-height:1.7; margin-top:14px; }
.badge-real { display:inline-block; font-size:11px; background:#3a0d2a; color:#ff9ee6; border:1px solid #ff00c8; border-radius:6px; padding:2px 8px; margin-left:8px; vertical-align:middle; }
.badge-minor { display:inline-block; font-size:11px; background:#2a2308; color:#ffd28a; border:1px solid #ffa500; border-radius:6px; padding:2px 8px; margin-left:8px; vertical-align:middle; }
@media (max-width:900px) { .grid2 { grid-template-columns:1fr; } }
"""

    body = f"""
<div class="wrap">
<h1>A1-18 · 9 Task 验证集“假通过”审计可视化</h1>
<div class="sub">口径：严格通过 = 片数/页序一致 + 逐片深色墨迹（灰度&lt;170）miss、extra ≤30px。全量 177 题逐片重算：1 个实质假通过（T2 Q16）、1 个容差内切边（T8 Q8）、1 个尘点归属（T6 Q13/Q14）；其余通过题的 miss/extra 均为 0 或仅参考框松紧/1 行抗锯齿。<br>
程序原始分：176/177（99.44%）、Task 8/9；T8 Q2 为 39px 阈值边界（人工口径 177/177）。</div>
<div class="stats">
  <div class="stat"><b>1 实质假通过</b>T2 Q16 · 页边残痕入题</div>
  <div class="stat"><b>2 容差内小问题</b>T8 Q8（miss 9px）· T6 Q13/Q14（尘点 6px）</div>
  <div class="stat"><b>5 margin_only</b>IoU&lt;0.8 但墨迹差 0（框紧 vs 参考松）</div>
  <div class="stat"><b>164 题</b>miss=extra=0</div>
</div>

<section class="card">
  <div class="eyebrow">CASE 1 · 假通过（实质）</div>
  <h2>T2 Q16 · 页边残痕 B84 被归入题目，预测框拉到页面右边界</h2>
  <div class="chips">
    <span class="chip ref">ref [172,1481,1565,1921]</span>
    <span class="chip pred">pred [176,1480,1696,1917]（页面宽 1696）</span>
    <span class="chip bad">extra 26px（≤30 阈值 → 判过）</span>
    <span class="chip">miss 0 · IoU 0.9018</span>
    <span class="chip warn">B84 [1692,1547,1696,1566] 4×19px · figure</span>
    <span class="chip warn">右边界比参考多 131px</span>
  </div>
  <div class="legend">
    <span><i style="border-color:#14c85a"></i>参考框 ref</span>
    <span><i style="border-color:#f53c3c"></i>预测框 pred</span>
    <span><i style="border-color:#ffa500"></i>B84 页边残痕（figure）</span>
    <span><i style="border-color:#ffcd64"></i>Q16 其它保留块（均为正常文本/图）</span>
    <span><b style="color:#ff00c8">■</b> extra 墨迹（26px，x1692–1695, y1547–1565）</span>
  </div>
  <div class="grid2">
    <figure><figcaption>整题范围：红框预测右扩到页面右边界（x=1696）；绿框参考止于 x=1565</figcaption><img src="{b64(ov1)}"></figure>
    <figure><figcaption>右缘放大：洋红 = B84 残痕（4 列 × 19 行，26 墨迹像素，紧贴页边）</figcaption><img src="{b64(zm1b)}"></figure>
  </div>
  <div class="grid2 small">
    <figure><figcaption>参考裁图（reference crop，宽度到 x1565）</figcaption><img src="{b64(ref_c1)}"></figure>
    <figure><figcaption>预测裁图（pred crop，右侧多出约 131px 空白 + 页边残痕）</figcaption><img src="{b64(pred_c1)}"></figure>
  </div>
  <details open><summary>Q16 保留块清单（VLM 分组；B84 高亮）</summary>
    <table><thead><tr><th>块</th><th>bbox</th><th>类型</th><th>OCR 文本</th></tr></thead><tbody>{blk_rows}</tbody></table>
  </details>
  <div class="note"><b>为什么是假通过：</b>本地 OCR 未覆盖页右缘 4×19px 残痕 → 残差连通域把它变成 figure 候选块 B84 → VLM 分组时把它收进 Q16 → fragment 并集 x1=1696（页面右边界），右侧多 131px 空白 + 26px 页边墨迹。<br>
  extra 26px 恰好 ≤30px，strict 判为通过（IoU 0.90）；但从“框”的角度，预测框带进了一条页边噪点、并撑到页边，属于切错但判对。全 9 Task 仅此一处残差块贴页边。<br>
  <b>修复方向：</b>候选层过滤“贴页边（外缘约 0.5%W 内）+ 极窄/极小残差连通域”的页边噪声；修后 Q16 框回收内容区（仍判过，但不再假通过）。</div>
</section>

<section class="card">
  <div class="eyebrow">CASE 2 · 容差内切边</div>
  <h2>T8 Q8 · 分式 1/2 分子“1”顶部被切 3 行（miss 9px） <span class="badge-minor">mild</span></h2>
  <div class="chips">
    <span class="chip ref">ref [105,1201,820,1341]</span>
    <span class="chip pred">pred [102,1209,818,1340]</span>
    <span class="chip bad">miss 9px（≤30 → 判过）</span>
    <span class="chip">extra 0 · IoU 0.9294</span>
    <span class="chip warn">miss 位置：x472–477, y1206–1208</span>
    <span class="chip warn">Qwen 行块 B29 顶 y1212，墨迹顶 y1206</span>
  </div>
  <div class="legend">
    <span><i style="border-color:#14c85a"></i>ref</span>
    <span><i style="border-color:#f53c3c"></i>pred</span>
    <span><b style="color:#00dceb">■</b> miss 墨迹（分子 1 顶部 3 行）</span>
  </div>
  <div class="grid2">
    <figure><figcaption>整题范围：pred 顶边 y1209 比 ref y1201 低 8px</figcaption><img src="{b64(ov2)}"></figure>
    <figure><figcaption>分子放大：红色顶边 y1209 切在“1”的顶部，y1206–1208 三行墨迹（青）被裁掉</figcaption><img src="{b64(zm2)}"></figure>
  </div>
  <div class="grid2 small">
    <figure><figcaption>参考裁图</figcaption><img src="{b64(ref_c2)}"></figure>
    <figure><figcaption>预测裁图（1 的顶端略缺）</figcaption><img src="{b64(pred_c2)}"></figure>
  </div>
  <div class="note">根因在候选层：qwen3.5-ocr 行块 B29 的 bbox 顶 y=1212，比实际墨迹顶 y=1206 高 6px（行框偏紧），加 3px padding 后 pred y0=1209，切掉 y1206–1208 的 9 个墨迹像素。量极小、判过；但属于“边界切进墨迹”。</div>
</section>

<section class="card">
  <div class="eyebrow">CASE 3 · 尘点归属（非内容）</div>
  <h2>T6 Q13 / Q14 · 两题之间的 2×3px 孤立尘点被拆给 Q14</h2>
  <div class="chips">
    <span class="chip ref">Q13 ref [287,468,1589,605]</span>
    <span class="chip pred">Q13 pred [294,471,1573,599] · miss 6px</span>
    <span class="chip ref">Q14 ref [287,609,1584,704]</span>
    <span class="chip pred">Q14 pred [286,599,1575,698] · extra 6px</span>
    <span class="chip">尘点 [498,601,500,604]</span>
  </div>
  <figure><figcaption>局部放大：Q13 正文止于 y594，空白带 y595–608，中间 y601–603 有一个 2×3px 尘点（洋红），pred Q14 顶边 y599 把它收进去；两题 miss/extra 均 6px，均判过</figcaption><img src="{b64(zm3)}"></figure>
  <div class="note">不是题目内容，是扫描尘点；对交付无影响。若要做噪点清理，可在残差连通域阶段丢弃“面积 ≤ ~0.02×字号² 且孤立无邻行”的点。</div>
</section>

<div class="sub">生成脚本：scripts/A1-18/build_false_pass_visual.py ｜ 数据：data/A1-18/group_prompt_v3_post_multi_addfix/{{predictions,comparison}}.json、data/A1-17/candidates/t2/blocks.json ｜ 放大图：results/A1-18/visual/FP_*.png</div>
</div>"""

    html = "<!DOCTYPE html><html lang=\"zh-CN\"><head><meta charset=\"utf-8\">" \
           "<meta name=\"viewport\" content=\"width=device-width,initial-scale=1\">" \
           "<title>A1-18 假通过审计可视化</title><style>" + css + "</style></head><body>" + body + "</body></html>"
    (OUT / "false_pass_visual.html").write_text(html, encoding="utf8")
    print("wrote", OUT / "false_pass_visual.html", len(html) // 1024, "KB")

if __name__ == "__main__":
    main()
