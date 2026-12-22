"""A1-23 compare page (T2 Q17, Q19): reference vs predicted, same-page fragments composed in absolute coordinates."""
import base64, io, json, shutil, sys
from pathlib import Path
from PIL import Image
import numpy as np

HERE = Path(__file__).resolve().parent
PROJ = HERE.parents[1]
sys.path.insert(0, str(HERE))
from crop_compose import compose_fragments

D = PROJ / "data/A1-23"
OUT = PROJ / "results/A1-23"


def b64_img(im, q=88):
    buf = io.BytesIO(); im.save(buf, "JPEG", quality=q, optimize=True)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii"), im.size


def pixel_metrics(mask, ref_frags, pred_frags):
    H, W = mask.shape
    R = np.zeros((H, W), bool); P = np.zeros((H, W), bool)
    for f in ref_frags:
        x0, y0, x1, y1 = [int(round(v)) for v in f["bbox"]]; R[y0:y1, x0:x1] = True
    for f in pred_frags:
        x0, y0, x1, y1 = [int(round(v)) for v in f["bbox"]]; P[y0:y1, x0:x1] = True
    return int((mask & R & ~P).sum()), int((mask & P & ~R).sum())


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "orig_pages").mkdir(exist_ok=True)
    tasks = json.loads((D / "tasks.json").read_text(encoding="utf8"))
    for fn in tasks["2"]:
        shutil.copy(D / "input" / fn, OUT / "orig_pages" / fn)
    pages = [Image.open(D / "input" / fn).convert("RGB") for fn in tasks["2"]]
    grays = [np.array(p.convert("L")) < 170 for p in pages]
    # predicted pane: blank out rule-filtered page furniture rects (same as postprocess render)
    cdoc = json.loads((D / "candidates/t2/blocks.json").read_text(encoding="utf8"))
    pages_pred = []
    for pi, p in enumerate(pages, 1):
        q = p.copy(); px = q.load()
        for f in cdoc.get("furniture", []):
            if f["page"] == pi:
                x0, y0, x1, y1 = f["bbox"]
                for yy in range(max(0, y0 - 2), min(q.height, y1 + 2)):
                    for xx in range(max(0, x0 - 2), min(q.width, x1 + 2)):
                        px[xx, yy] = (255, 255, 255)
        pages_pred.append(q)
    ref = json.loads((D / "reference_source.json").read_text(encoding="utf8"))
    rt = [x for x in ref["tasks"] if x["task"] == 2][0]
    pred = json.loads((D / "_dev/t2q17/post/predictions.json").read_text(encoding="utf8"))
    pt = [x for x in pred["tasks"] if x["task"] == 2][0]

    cases = [
        dict(num="17", status="通过（修复后）",
             note="标准 3 片、预测 3 片；第3页上文字与配图左右并排，同页按绝对坐标合成后位置一致；三片 miss/extra 均为 0。"),
        dict(num="19", status="内容完整（差异仅为多区域切分）",
             note="标准 4 片、预测 1 片；预测框完整覆盖 Q19 全部内容（miss=0）。预测框内页脚已按规则留白过滤（删掉的页脚块区域在输出图上涂白），因此裁图不再显示页脚；框坐标仍为单框。"),
    ]
    links = []
    for fn, pi in zip(tasks["2"], range(1, 5)):
        cls = "repo on" if pi in (3, 4) else "repo"
        mark = "（本题页）" if pi in (3, 4) else ""
        links.append(f'<a class="{cls}" href="orig_pages/{fn}" target="_blank">第 {pi} 页{mark}</a>')
    cards = []
    for c in cases:
        rq = [x for x in rt["questions"] if str(x["number"]) == c["num"]][0]
        pq = [x for x in pt["questions"] if str(x["number"]) == c["num"]][0]
        rimg = compose_fragments(pages, rq["fragments"])
        pimg = compose_fragments(pages_pred, pq["fragments"])
        rb, rs = b64_img(rimg); pb, ps = b64_img(pimg)
        # global pixel diff vs reference region union (all corresponding pages)
        miss = extra = 0
        for pi in sorted({f["page"] for f in rq["fragments"]}):
            m, e = pixel_metrics(grays[pi - 1],
                                 [f for f in rq["fragments"] if f["page"] == pi],
                                 [f for f in pq["fragments"] if f["page"] == pi])
            miss += m; extra += e
        detail = []
        if len(rq["fragments"]) == len(pq["fragments"]):
            for i, (a, b) in enumerate(zip(rq["fragments"], pq["fragments"]), 1):
                m, e = pixel_metrics(grays[a["page"] - 1], [a], [b])
                detail.append(f"片{i} p{a['page']} miss={m} extra={e}")
        info = "；".join(detail) if detail else f"按页内容并集：miss={miss} extra={extra}（页脚墨迹）"
        cards.append(f"""
<section class="case">
  <div class="title">Task 2 · 第 {c['num']} 题　<span class="st">{c['status']}</span></div>
  <div class="sub">标准 {len(rq['fragments'])} 片 → 预测 {len(pq['fragments'])} 片　|　{info}</div>
  <div class="sub">{c['note']}</div>
  <div class="orig">原图链接（Task 2 完整页，新标签打开）：{' '.join(links)}</div>
  <div class="pair">
    <div class="pane"><div class="plabel std">标准标注（按绝对坐标合成）<span class="dims">{rs[0]}×{rs[1]}</span></div>
      <a href="{rb}" target="_blank"><img src="{rb}"></a></div>
    <div class="pane"><div class="plabel prd">识别结果（按绝对坐标合成）<span class="dims">{ps[0]}×{ps[1]}</span></div>
      <a href="{pb}" target="_blank"><img src="{pb}"></a></div>
  </div>
</section>""")
    html = f"""<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>A1-23 · T2 Q17/Q19 对照（绝对坐标合成）</title>
<style>
*{{box-sizing:border-box}}
body{{margin:0;background:#f3f5f8;color:#1c2430;font-family:"Segoe UI","Microsoft YaHei",system-ui,sans-serif}}
.wrap{{max-width:1240px;margin:0 auto;padding:28px 20px 60px}}
h1{{font-size:22px;margin:0 0 6px}}
.top{{color:#5a6678;font-size:14px;line-height:1.7;margin-bottom:22px}}
.case{{background:#fff;border:1px solid #dfe4ec;border-radius:14px;padding:16px 18px 18px;margin:20px 0 26px;box-shadow:0 1px 3px rgba(20,30,50,.06)}}
.title{{font-size:19px;font-weight:700}}
.st{{font-size:13px;font-weight:600;color:#0b6b3a;margin-left:8px}}
.sub{{font-size:13.5px;color:#4a5668;margin-top:4px;line-height:1.6}}
.pair{{display:grid;grid-template-columns:1fr 1fr;gap:16px;margin-top:12px}}
@media(max-width:860px){{.pair{{grid-template-columns:1fr}}}}
.pane{{border:1px solid #e2e7ee;border-radius:10px;padding:10px;background:#fff}}
.plabel{{font-size:12.5px;font-weight:600;margin-bottom:8px;display:flex;justify-content:space-between;align-items:center}}
.plabel.std{{color:#0b6b3a}} .plabel.prd{{color:#a01d1d}}
.dims{{font-weight:400;color:#8893a5;font-size:11.5px}}
.pane img{{display:block;width:100%;height:auto;border:1px solid #eef1f5;border-radius:6px;background:#fff}}
.orig{{margin-top:9px;font-size:13px;color:#5a6678}}
.repo{{display:inline-block;padding:3px 10px;margin:2px 4px 2px 0;border:1px solid #cbd5e4;border-radius:999px;text-decoration:none;color:#1f4e9c;background:#f7faff}}
.repo.on{{border-color:#1f4e9c;background:#e8f1ff;font-weight:700}}
.repo:hover{{background:#dce9ff}}
</style></head><body><div class="wrap">
<h1>A1-23 · T2 第 17 / 19 题：标准 vs 预测（同页多片段按绝对坐标合成）</h1>
<div class="top">左 = 标准标注裁图，右 = 识别结果裁图。同一页上的多个片段按原图绝对坐标合成（保持文字/配图相对位置），不再逐片左对齐竖排，解决下方位置错位的问题。</div>
{''.join(cards)}
</div></body></html>"""
    (OUT / "t2_q17_q19_compare.html").write_text(html, encoding="utf8")
    print("wrote", OUT / "t2_q17_q19_compare.html")


if __name__ == "__main__":
    main()
