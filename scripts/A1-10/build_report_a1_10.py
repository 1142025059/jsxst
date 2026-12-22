"""Build A1-10 HTML report: variant comparison + v3_zoom per-question cards."""
import base64
import html
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJ = HERE.parents[1]
D10 = PROJ / "data/A1-10"
D09 = PROJ / "data/A1-09"
OUT = PROJ / "results/A1-10/index.html"


def b64(p):
    p = Path(p)
    return base64.b64encode(p.read_bytes()).decode("ascii") if p.exists() else None


def main():
    summary = json.loads((D10 / "variant_summary.json").read_text(encoding="utf8"))
    comp = json.loads((D10 / "v3_zoom/comparison.json").read_text(encoding="utf8"))
    cases = comp["cases"]
    base09 = json.loads((D09 / "comparison.json").read_text(encoding="utf8"))["total"]

    rows = [
        ("A1-09 基线", "像素坐标普通提示", 3, "6.18", "7,081（6,097/984）", "$0.00149", "35 / 36", "0 / 35（0%）", "0.305", "0.264", "2,776", "1,120"),
        ("v1_norm1000", "0–1000 归一化 + 反套框提示", 3, "12.15", "7,596（6,676/920）", "$0.00142", "35 / 37", "<b>3 / 35（8.57%）</b>", "0.663", "0.696", "897", "0"),
        ("v2_pixel_guided", "像素坐标 + 反套框提示", 3, "5.85", "7,680（6,760/920）", "$0.00145", "35 / 37", "0 / 35（0%）", "0.005", "0.0", "6,134", "1,711"),
        ("v3_zoom（最佳）", "v1 预框 + 逐片局部放大细化", 37, "42.68", "34,569（34,151/418）", "$0.00537", "35 / 37", "<b>6 / 35（17.14%）</b>", "<b>0.697</b>", "<b>0.730</b>", "<b>139</b>", "<b>4</b>"),
        ("v5_think16k", "v1 + 思考模式（16k）", 3, "60.32", "21,509（6,748/14,761）", "$0.00898", "35 / 37", "0 / 35（0%）", "0.464", "0.501", "2,259", "362"),
        ("对照 v6", "OCR + 规则（本地 CPU）", 0, "0（本地 67.6s）", "0", "$0", "35 / 37", "<b>35 / 35（100%）</b>", "—", "—", "0", "0"),
    ]
    trs = "".join(f"<tr><td>{r[0]}</td><td>{r[1]}</td><td>{r[2]}</td><td>{r[3]}</td><td>{r[4]}</td><td>{r[5]}</td><td>{r[6]}</td><td>{r[7]}</td><td>{r[8]}</td><td>{r[9]}</td><td>{r[10]}</td><td>{r[11]}</td></tr>" for r in rows)
    note_v4 = "<div class='note'>v4_think4k（max_tokens=4096）6 次调用均因思考耗尽预算（finish=length，content 为空），无法产出预测；成本 $0.01633。v5 用 16k 预算完成但严格 0/35、平均 IoU 0.464，思考模式无收益。</div>"

    cards = []
    for i, c in enumerate(cases, 1):
        ref_img = b64(D10 / "v3_zoom" / c["ref_image"]) if c.get("ref_image") else None
        prd_img = b64(D10 / "v3_zoom" / c["pred_image"]) if c.get("pred_image") else None
        met = "；".join(f"片{m['pair']} IoU {m['iou']:.3f} · 缺 {m['miss_px']}px · 多 {m['extra_px']}px" for m in c["metrics"])
        ref_f = "；".join(f"p{f['page']} {f['bbox']}" for f in c["reference"]["fragments"])
        prd_f = "；".join(f"p{f['page']} {f['bbox']}" for f in c["prediction"]["fragments"])
        tags = " ".join(f'<span class="tag">{html.escape(l)}</span>' for l in c["labels"])
        cards.append(f'''<div class="card" id="c{i}"><div class="head"><b>#{i} {c["case_id"]}</b> {tags}</div>
<div class="meta">参考：<code>{ref_f}</code><br>v3_zoom：<code>{prd_f}</code><br>{met}</div>
<div class="cols"><div class="col"><div class="lab blue">参考裁图</div><img src="data:image/png;base64,{ref_img}"></div>
<div class="col"><div class="lab red">v3_zoom 预测裁图</div><img src="data:image/png;base64,{prd_img}"></div></div></div>''')
    toc = "".join(f'<a href="#c{i}">{c["case_id"]}</a>' for i, c in enumerate(cases, 1))

    doc = f'''<!DOCTYPE html><html lang="zh"><head><meta charset="utf-8"><title>A1-10 · 纯 VLM 针对性优化（3 Task 验证集）</title>
<style>
body{{font-family:-apple-system,"Segoe UI","Microsoft YaHei",sans-serif;background:#f5f7fb;color:#0f172a;margin:0;padding:24px 32px;line-height:1.55}}
h1{{font-size:21px;margin:0 0 4px}} h2{{font-size:16px;margin:22px 0 8px}} .sub{{color:#475569;font-size:13px;margin-bottom:12px}}
.note{{background:#fff7ed;border:1px solid #fed7aa;border-radius:10px;padding:10px 14px;font-size:13px;margin:10px 0}}
table{{border-collapse:collapse;background:#fff;border:1px solid #dbe3f0;font-size:12.5px;width:100%;margin:8px 0}}
th,td{{padding:6px 8px;border-bottom:1px solid #eef2f7;text-align:left}} th{{background:#f1f5f9;color:#334155}}
.toc{{display:flex;flex-wrap:wrap;gap:5px;margin:8px 0 16px}} .toc a{{font-size:11px;text-decoration:none;color:#1d4ed8;background:#e8efff;border:1px solid #c7d7fe;border-radius:999px;padding:1px 7px}}
.card{{background:#fff;border:1px solid #dbe3f0;border-radius:12px;padding:12px 14px;margin-bottom:14px}}
.head{{font-size:14px;margin-bottom:6px}} .tag{{font-size:11px;border-radius:999px;padding:1px 7px;margin-left:4px;background:#fee2e2;color:#b91c1c;border:1px solid #fca5a5}}
.meta{{font-size:12px;color:#475569;margin-bottom:8px;word-break:break-all}} code{{font-family:ui-monospace,Consolas,monospace;font-size:11.5px}}
.cols{{display:flex;gap:12px;align-items:flex-start}} .col{{flex:1;min-width:0;border:1px solid #e2e8f0;border-radius:8px;padding:8px;background:#fafbfd}}
.lab{{font-size:12px;font-weight:600;margin-bottom:6px}} .blue{{color:#1d4ed8}} .red{{color:#b91c1c}} img{{max-width:100%;border:1px solid #e5e7eb;background:#fff;display:block}}
.kpis{{display:flex;gap:12px;flex-wrap:wrap;margin:10px 0}} .kpi{{background:#fff;border:1px solid #dbe3f0;border-radius:10px;padding:10px 14px}} .kpi b{{font-size:20px;display:block}}
</style></head><body>
<h1>A1-10 · 验证集针对性优化：纯 VLM 能否解决坐标定位问题</h1>
<div class="sub">数据：3 Task 验证档 pilot4_v3（3 Task / 4 页 / 35 题 / 37 片）；模型 deepseek-flash（DeepSeek-V4.1-Flash-1214）；仅原始图片 + 提示词/Schema，无 OCR/无标注/无题数；评分口径沿用 A1-03（墨迹缺/多 ≤30px）。未触碰 A1-08 / electronic_v2。</div>
<div class="kpis"><div class="kpi"><b>0 → 3 → 6 / 35</b>严格正确：基线 → 归一化提示 → 局部细化</div><div class="kpi"><b>17.14%</b>最佳严格正确率（v3_zoom）</div><div class="kpi"><b>100%</b>v6 对照严格正确率</div><div class="kpi"><b>35 / 35</b>题数、题号、37/37 分片全部正确</div></div>
<div class="note"><b>结论：纯 VLM 针对性优化仍解决不了坐标验收。</b>归一化坐标 + 反套框提示把严格正确从 0/35 提升到 3/35，逐片局部放大再细化到 6/35（平均 IoU 0.305 → 0.663 → 0.697，缺墨迹中位 2,776 → 897 → 139px）；但距离 ≥99%/≥90% 仍差一个数量级，放宽到 200px 也仅 14/35。像素坐标提示失效（模型坚持输出 0–1000），思考模式无收益。AI 辅助目视初筛：另有约 6–8 题看似仅题号/小边距被切或带入页眉（T1-1、T3-11、T3-14、T3-16 等），即最多估计约 12–14/35（34%–40%），Task 完全正确仍 0/3，人工终裁待确认。VLM 强在语义切分（题数/题号/分片全对），弱在像素级定位，建议下一步转混合方案（VLM 语义 + 图像/OCR 边界细化）。</div>
<h2>变体对照</h2>
<table><thead><tr><th>变体</th><th>做法</th><th>调用</th><th>API 耗时</th><th>Tokens（入/出）</th><th>低峰成本</th><th>预测题/片</th><th>严格正确</th><th>平均 IoU</th><th>IoU 中位</th><th>缺墨迹中位</th><th>多余墨迹中位</th></tr></thead><tbody>{trs}</tbody></table>
{note_v4}
<h2>最佳变体 v3_zoom：逐题对照（35 题）</h2>
<div class="toc">{toc}</div>
{''.join(cards)}
</body></html>'''
    OUT.write_text(doc, encoding="utf8")
    print("wrote", OUT, round(OUT.stat().st_size / 1e6, 2), "MB")


if __name__ == "__main__":
    main()
