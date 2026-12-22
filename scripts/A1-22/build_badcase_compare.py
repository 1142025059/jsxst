"""Clean side-by-side bad-case page for electronic_v2: reference crop vs predicted crop (8 failed questions)."""
import base64, io, json
from pathlib import Path
from PIL import Image

HERE = Path(__file__).resolve().parent
PROJ = HERE.parents[1]
D = PROJ / "data/A1-22/group_prompt_v3_post_multi/crops"
OUT = PROJ / "results/A1-22"

TASKS = {int(k): v for k, v in json.loads((PROJ / "data/A1-22/tasks.json").read_text(encoding="utf8")).items()}

CASES = [
    dict(task=2, num=17, pages=[3, 4], ref="t2-ref-17.png", pred="t2-multi-17.png", nref=3, npred=2,
         note="标准 3 片：左文字 + 右侧图 + 下一页续；预测 2 片：文字和右图被合成一个大框，并带入页脚"),
    dict(task=2, num=19, pages=[4], ref="t2-ref-19.png", pred="t2-multi-19.png", nref=4, npred=2,
         note="标准 4 片：正文 + 右下图块 + 图；预测 2 片：正文与图混成一个大框，下方多出小碎块"),
    dict(task=3, num=1, pages=[1], ref="t3-ref-01.png", pred="t3-multi-01.png", nref=1, npred=2,
         note="标准 1 片；预测 2 片：下方多出 26×28px 的碎标签（“y”）"),
    dict(task=3, num=2, pages=[1], ref="t3-ref-02.png", pred="t3-multi-02.png", nref=2, npred=3,
         note="标准 2 片：文字 + 右图；预测 3 片：多出碎片，图主体缺失"),
    dict(task=8, num=19, pages=[2], ref="t8-ref-19.png", pred="t8-multi-19.png", nref=1, npred=1,
         note="两边都是 1 片；预测右边界偏左，框被裁到列界，切掉了右侧“1/时”的笔画"),
    dict(task=8, num=20, pages=[2], ref="t8-ref-20.png", pred="t8-multi-20.png", nref=1, npred=1,
         note="两边都是 1 片；预测左边界多带了上一题的行尾残字"),
    dict(task=10, num=5, pages=[1], ref="t10-ref-05.png", pred="t10-multi-05.png", nref=2, npred=2,
         note="都是 2 片但切错位置：预测把第 6 题的三棱台图也带进来了"),
    dict(task=10, num=6, pages=[1], ref="t10-ref-06.png", pred="t10-multi-06.png", nref=2, npred=1,
         note="标准 2 片：文字 + 右侧图；预测 1 片：只有文字，缺图"),
]


def b64(path, q=88):
    im = Image.open(path).convert("RGB")
    buf = io.BytesIO(); im.save(buf, "JPEG", quality=q, optimize=True)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii"), im.size


def main():
    cards = []
    for c in CASES:
        rp = D / "reference" / c["ref"]; pp = D / "predicted" / c["pred"]
        rb, rs = b64(rp); pb, ps = b64(pp)
        links = []
        for pi, fn in enumerate(TASKS[c['task']], 1):
            mark = "（本题页）" if pi in c["pages"] else ""
            cls = "repo on" if pi in c["pages"] else "repo"
            links.append(f'<a class="{cls}" href="orig_pages/{fn}" target="_blank">第 {pi} 页{mark}</a>')
        repoline = "　".join(links)
        cards.append(f"""
<section class="case">
  <div class="chead">
    <div class="title">Task {c['task']} · 第 {c['num']} 题</div>
    <div class="sub">标准 {c['nref']} 片 → 预测 {c['npred']} 片　|　{c['note']}</div>
    <div class="orig">原图链接（Task {c['task']} 完整页，新标签打开）：{repoline}</div>
  </div>
  <div class="pair">
    <div class="pane">
      <div class="plabel std">标准（参考裁图）<span class="dims">{rs[0]}×{rs[1]}</span></div>
      <a href="{rb}" target="_blank"><img src="{rb}" alt="reference"></a>
    </div>
    <div class="pane">
      <div class="plabel prd">预测（实际裁图）<span class="dims">{ps[0]}×{ps[1]}</span></div>
      <a href="{pb}" target="_blank"><img src="{pb}" alt="prediction"></a>
    </div>
  </div>
</section>""")

    html = f"""<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>electronic_v2 泛化测试 · 8 个失败题：标准 vs 预测</title>
<style>
*{{box-sizing:border-box}}
body{{margin:0;background:#f3f5f8;color:#1c2430;font-family:"Segoe UI","Microsoft YaHei",system-ui,sans-serif}}
.wrap{{max-width:1240px;margin:0 auto;padding:28px 20px 60px}}
h1{{font-size:22px;margin:0 0 6px}}
.top{{color:#5a6678;font-size:14px;line-height:1.7;margin-bottom:22px}}
.case{{background:#fff;border:1px solid #dfe4ec;border-radius:14px;padding:16px 18px 18px;margin:20px 0 26px;box-shadow:0 1px 3px rgba(20,30,50,.06)}}
.chead{{margin-bottom:12px}}
.title{{font-size:19px;font-weight:700}}
.sub{{font-size:13.5px;color:#4a5668;margin-top:4px;line-height:1.6}}
.pair{{display:grid;grid-template-columns:1fr 1fr;gap:16px}}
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
<h1>electronic_v2 泛化测试 · 8 个失败题：标准长什么样 vs 预测长什么样</h1>
<div class="top">左边 = 标准答案的裁图（参考答案标注），右边 = 我们程序的预测裁图（多片段按顺序竖着拼在一起）。点击图片可看原图大小。共 195/203 通过，以下 8 题未通过。</div>
{''.join(cards)}
</div></body></html>"""
    (OUT / "badcase_compare.html").write_text(html, encoding="utf8")
    print("wrote", OUT / "badcase_compare.html", len(html) // 1024, "KB")


if __name__ == "__main__":
    main()
