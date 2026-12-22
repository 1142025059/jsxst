"""T3 Q1 compare page: standard vs predicted (absolute-coordinate blank-fill) + a separate OCR-lines row."""
import sys, json, base64, io, shutil
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

PROJ = Path(__file__).resolve().parents[2]
D = PROJ / "data/A1-23"
OUT = PROJ / "results/A1-23"
sys.path.insert(0, str(Path(__file__).resolve().parent))
from crop_compose import compose_fragments


def b64(im, q=88):
    buf = io.BytesIO(); im.save(buf, "JPEG", quality=q, optimize=True)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode(), im.size


def ocr_overlay(page, lines, box, scale=1.5):
    x0, y0, x1, y1 = box
    crop = page.crop((x0, y0, x1, y1))
    crop = crop.resize((int(crop.width * scale), int(crop.height * scale)), Image.LANCZOS)
    dr = ImageDraw.Draw(crop)
    try:
        font = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 18)
    except Exception:
        font = ImageFont.load_default()
    for ln in lines:
        lx0, ly0, lx1, ly1 = ln["bbox_px"]
        if lx1 < x0 or lx0 > x1 or ly1 < y0 or ly0 > y1:
            continue
        txt = ln["text"].strip()
        is_y = txt == "y"
        col = (210, 40, 40) if is_y else (30, 90, 200)
        rx0, ry0 = (lx0 - x0) * scale, (ly0 - y0) * scale
        rx1, ry1 = (lx1 - x0) * scale, (ly1 - y0) * scale
        for w in range(3 if is_y else 2):
            dr.rectangle([rx0 - w, ry0 - w, rx1 + w, ry1 + w], outline=col)
        tag = "y" if is_y else txt[:14]
        dr.text((rx0, max(0, ry0 - 20)), tag, fill=col, font=font)
    return crop


def main():
    (OUT / "orig_pages").mkdir(parents=True, exist_ok=True)
    tasks = json.loads((D / "tasks.json").read_text(encoding="utf8"))
    for fn in tasks["3"]:
        shutil.copy(D / "input" / fn, OUT / "orig_pages" / fn)
    pages = [Image.open(D / "input" / fn).convert("RGB") for fn in tasks["3"]]
    ref = json.loads((D / "reference_source.json").read_text(encoding="utf8"))
    rt = [x for x in ref["tasks"] if x["task"] == 3][0]
    rq = [x for x in rt["questions"] if str(x["number"]) == "1"][0]
    pred = json.loads((PROJ / "data/A1-22/group_prompt_v3_post_multi/predictions.json").read_text(encoding="utf8"))
    pt = [x for x in pred["tasks"] if x["task"] == 3][0]
    pq = [x for x in pt["questions"] if str(x["number"]) == "1"][0]
    rimg = compose_fragments(pages, rq["fragments"])
    pimg = compose_fragments(pages, pq["fragments"])
    rb, rs = b64(rimg); pb, ps = b64(pimg)

    ocr = json.loads((D / "ocr_qwen35/t3_p1_loc.json").read_text(encoding="utf8"))["lines"]
    roi = [ln for ln in ocr if 900 <= ln["bbox_px"][1] <= 1120 and ln["bbox_px"][0] < 1500]
    overlay = ocr_overlay(pages[0], ocr, (180, 920, 1420, 1140))
    ob, osz = b64(overlay)
    rows = []
    for ln in sorted(roi, key=lambda l: (round(l["bbox_px"][1]), l["bbox_px"][0])):
        x0, y0, x1, y1 = [round(v, 1) for v in ln["bbox_px"]]
        hl = ' class="hl"' if ln["text"].strip() == "y" else ""
        rows.append(f'<tr{hl}><td>{ln["text"]}</td><td>[{x0}, {y0}, {x1}, {y1}]</td><td>{x1-x0:.1f} × {y1-y0:.1f}</td></tr>')
    links = " ".join(
        f'<a class="repo{" on" if i == 1 else ""}" href="orig_pages/{fn}" target="_blank">第 {i} 页{"（本题页）" if i == 1 else ""}</a>'
        for i, fn in enumerate(tasks["3"], 1))
    html = f'''<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8"><title>A1-23 · T3 Q1 对照（标准 / 预测 / OCR）</title>
<style>
*{{box-sizing:border-box}} body{{margin:0;background:#f3f5f8;color:#1c2430;font-family:"Segoe UI","Microsoft YaHei",system-ui,sans-serif}}
.wrap{{max-width:1240px;margin:0 auto;padding:28px 20px 60px}} h1{{font-size:22px;margin:0 0 6px}} .top{{color:#5a6678;font-size:14px;line-height:1.7;margin-bottom:22px}}
.case{{background:#fff;border:1px solid #dfe4ec;border-radius:14px;padding:16px 18px 18px;margin:20px 0 26px;box-shadow:0 1px 3px rgba(20,30,50,.06)}}
.title{{font-size:19px;font-weight:700}} .sub{{font-size:13.5px;color:#4a5668;margin-top:4px;line-height:1.6}}
.pair{{display:grid;grid-template-columns:1fr 1fr;gap:16px;margin-top:12px}} @media(max-width:860px){{.pair{{grid-template-columns:1fr}}}}
.pane{{border:1px solid #e2e7ee;border-radius:10px;padding:10px;background:#fff}} .plabel{{font-size:12.5px;font-weight:600;margin-bottom:8px;display:flex;justify-content:space-between}} .plabel.std{{color:#0b6b3a}} .plabel.prd{{color:#a01d1d}} .plabel.ocr{{color:#1f4e9c}} .dims{{font-weight:400;color:#8893a5;font-size:11.5px}}
.pane img{{display:block;width:100%;height:auto;border:1px solid #eef1f5;border-radius:6px}} .orig{{margin-top:9px;font-size:13px;color:#5a6678}}
.repo{{display:inline-block;padding:3px 10px;margin:2px 4px 2px 0;border:1px solid #cbd5e4;border-radius:999px;text-decoration:none;color:#1f4e9c;background:#f7faff}} .repo.on{{border-color:#1f4e9c;background:#e8f1ff;font-weight:700}}
.ocrrow{{margin-top:16px}} .ocrrow img{{display:block;width:100%;height:auto;border:1px solid #eef1f5;border-radius:6px}}
table{{width:100%;border-collapse:collapse;margin-top:10px;font-size:13px}} th,td{{border:1px solid #e2e7ee;padding:6px 8px;text-align:left;vertical-align:top}} th{{background:#f3f6fb;color:#33415c;font-weight:600}}
tr.hl td{{background:#fff1f1;color:#a01d1d;font-weight:700}}
</style></head><body><div class="wrap">
<h1>A1-23 · Task 3 第 1 题：标准 vs 预测（同页绝对坐标 + 空白补齐）</h1>
<div class="top">第一行：左 = 标准标注，右 = 识别结果（2 片按原页绝对坐标贴同一画布、间隙留白）。第二行（新增）：Qwen3.5-OCR 的原始行框与识别文字，单独一行展示，保留上面两栏不变。</div>
<section class="case">
<div class="title">Task 3 · 第 1 题</div>
<div class="sub">标准 1 片 → 预测 2 片（多出 26×28px 的 "y"）；主片 [217,952,1174,1108]，y 片 [1321,1075,1347,1103]；OCR 行框显示 C/D 选项与 y 位于同一行带（y≈1068–1106），y 在 x≈1320–1343（配图区域内）。</div>
<div class="orig">原图链接（Task 3 完整页，新标签打开）：{links}</div>
<div class="pair">
<div class="pane"><div class="plabel std">标准标注（参考裁图）<span class="dims">{rs[0]}×{rs[1]}</span></div><a href="{rb}" target="_blank"><img src="{rb}"></a></div>
<div class="pane"><div class="plabel prd">识别结果（按绝对坐标空白补齐合成）<span class="dims">{ps[0]}×{ps[1]}</span></div><a href="{pb}" target="_blank"><img src="{pb}"></a></div>
</div>
<div class="ocrrow">
<div class="plabel ocr">OCR 识别结果（Qwen3.5-OCR 行框 + 文字；红框 = 被识别为独立一行的 "y"）<span class="dims">{osz[0]}×{osz[1]}</span></div>
<a href="{ob}" target="_blank"><img src="{ob}"></a>
<table><thead><tr><th>OCR 文字</th><th>行框 [x0, y0, x1, y1]</th><th>尺寸</th></tr></thead><tbody>{''.join(rows)}</tbody></table>
</div>
</section></div></body></html>'''
    (OUT / "t3_q1_compare.html").write_text(html, encoding="utf8")
    print("wrote", OUT / "t3_q1_compare.html")


if __name__ == "__main__":
    main()
