"""A1-23 Q17 fix: reference (annotated) crop vs predicted crop comparison page."""
import base64, io, json, shutil, sys
from pathlib import Path
from PIL import Image

HERE = Path(__file__).resolve().parent
PROJ = HERE.parents[1]
sys.path.insert(0, str(HERE))
from crop_compose import compose_fragments

OUT = PROJ / "results/A1-23"
PRED = PROJ / "data/A1-23/_dev/t2q17/post/crops/predicted/t2-multi-17.png"


def b64(path, q=88):
    im = Image.open(path).convert("RGB")
    buf = io.BytesIO(); im.save(buf, "JPEG", quality=q, optimize=True)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii"), im.size


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "orig_pages").mkdir(exist_ok=True)
    tasks = json.loads((PROJ / "data/A1-23/tasks.json").read_text(encoding="utf8"))
    links = []
    for fn in tasks["2"]:
        shutil.copy(PROJ / "data/A1-23/input" / fn, OUT / "orig_pages" / fn)
        pi = int(fn.split("page")[1].split(".")[0])
        cls = "repo on" if pi in (3, 4) else "repo"
        mark = "（本题页）" if pi in (3, 4) else ""
        links.append(f'<a class="{cls}" href="orig_pages/{fn}" target="_blank">第 {pi} 页{mark}</a>')
    ref = json.loads((PROJ / "data/A1-23/reference_source.json").read_text(encoding="utf8"))
    rt = [x for x in ref["tasks"] if x["task"] == 2][0]
    rq = [q for q in rt["questions"] if str(q["number"]) == "17"][0]
    pages = [Image.open(PROJ / "data/A1-23/input" / fn).convert("RGB") for fn in tasks["2"]]
    rimg = compose_fragments(pages, rq["fragments"])
    buf = io.BytesIO(); rimg.save(buf, "JPEG", quality=88, optimize=True)
    rb, rs = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii"), rimg.size
    pb, ps = b64(PRED)
    check = json.loads((PROJ / "data/A1-23/_dev/t2q17/check.json").read_text(encoding="utf8"))
    q17 = [r for r in check["results"] if r["key"][0] == "17"][0]
    metrics = "；".join(
        f"片{i+1} p{m['page']} miss={m['miss']} extra={m['extra']} IoU={m['iou']}"
        for i, m in enumerate(q17["metrics"]))
    html = f"""<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>A1-23 · T2 Q17 修复对照：标准 vs 预测</title>
<style>
*{{box-sizing:border-box}}
body{{margin:0;background:#f3f5f8;color:#1c2430;font-family:"Segoe UI","Microsoft YaHei",system-ui,sans-serif}}
.wrap{{max-width:1240px;margin:0 auto;padding:28px 20px 60px}}
h1{{font-size:22px;margin:0 0 6px}}
.top{{color:#5a6678;font-size:14px;line-height:1.7;margin-bottom:22px}}
.case{{background:#fff;border:1px solid #dfe4ec;border-radius:14px;padding:16px 18px 18px;margin:20px 0 26px;box-shadow:0 1px 3px rgba(20,30,50,.06)}}
.title{{font-size:19px;font-weight:700}}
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
.repo.on{{border-color:#1f4e9c;border-color:#1f4e9c;background:#e8f1ff;font-weight:700}}
.repo:hover{{background:#dce9ff}}
</style></head><body><div class="wrap">
<h1>A1-23 · T2 第 17 题修复对照</h1>
<div class="top">左边 = 标准标注裁图，右边 = 预测裁图（3 片按顺序竖拼：第3页文字 + 第3页配图 + 第4页续）。修复前 2 片（文字与配图被合成一个大框并带入页脚），修复后 3 片、三片墨迹 miss/extra 均为 0。</div>
<section class="case">
  <div class="title">Task 2 · 第 17 题　标准 {len(q17['metrics'])} 片 → 预测 {len(q17['metrics'])} 片</div>
  <div class="sub">指标：{metrics}</div>
  <div class="orig">原图链接（Task 2 完整页，新标签打开）：{' '.join(links)}</div>
  <div class="pair">
    <div class="pane">
      <div class="plabel std">标准标注（3 片按原页绝对坐标重叠合成）<span class="dims">{rs[0]}×{rs[1]}</span></div>
      <a href="{rb}" target="_blank"><img src="{rb}" alt="reference"></a>
    </div>
    <div class="pane">
      <div class="plabel prd">识别结果（预测裁图）<span class="dims">{ps[0]}×{ps[1]}</span></div>
      <a href="{pb}" target="_blank"><img src="{pb}" alt="prediction"></a>
    </div>
  </div>
</section>
</div></body></html>"""
    (OUT / "q17_fix_compare.html").write_text(html, encoding="utf8")
    print("wrote", OUT / "q17_fix_compare.html")


if __name__ == "__main__":
    main()
