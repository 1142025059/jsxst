"""Build A1-09 self-contained HTML report (3-Task pure-VLM baseline vs v6)."""
import base64
import html
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJ = HERE.parents[1]
DATA = PROJ / "data/A1-09"
OUT_DIR = PROJ / "results/A1-09"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def b64(path):
    p = Path(path)
    if not p.exists():
        return None
    return base64.b64encode(p.read_bytes()).decode("ascii")


def main():
    pred = json.loads((DATA / "predictions.json").read_text(encoding="utf8"))
    comp = json.loads((DATA / "comparison.json").read_text(encoding="utf8"))
    comp_v6 = json.loads((DATA / "baseline_v6/comparison.json").read_text(encoding="utf8"))
    t = comp["total"]
    v6t = comp_v6["total"]
    cases = comp["cases"]

    task_rows = []
    for s in comp["tasks"]:
        task_rows.append(
            f"<tr><td>T{s['task']}</td><td>{s['reference_questions']} / {s['reference_fragments']}</td>"
            f"<td>{s['predicted_questions']} / {s['predicted_fragments']}</td>"
            f"<td>{s['ok_questions']} / {s['reference_questions']}（{s['ok_questions']/s['reference_questions']*100:.2f}%）</td>"
            f"<td>{s['missing']} / {s['extra']}</td><td>{s['fragment_count_mismatch']}</td>"
            f"<td>{s['content_mismatch']}</td></tr>")

    cards = []
    for i, c in enumerate(cases, 1):
        ref_img = b64(DATA / c["ref_image"]) if c.get("ref_image") else None
        prd_img = b64(DATA / c["pred_image"]) if c.get("pred_image") else None
        met = c["metrics"]
        met_html = "；".join(
            f"片{m['pair']} IoU {m['iou']:.3f} · 缺 {m['miss_px']}px · 多 {m['extra_px']}px" for m in met)
        ref_frags = "；".join(f"p{f['page']} {f['bbox']}" for f in c["reference"]["fragments"]) if c.get("reference") else "—"
        prd_frags = "；".join(f"p{f['page']} {f['bbox']}" for f in c["prediction"]["fragments"]) if c.get("prediction") else "—"
        tags = " ".join(f'<span class="tag">{html.escape(l)}</span>' for l in c["labels"])
        cards.append(f'''<div class="card" id="c{i}">
<div class="head"><b>#{i} {c["case_id"]}</b> {tags}</div>
<div class="meta">参考：<code>{ref_frags}</code><br>预测：<code>{prd_frags}</code><br>{met_html}</div>
<div class="cols">
<div class="col"><div class="lab blue">参考裁图</div>{f'<img src="data:image/png;base64,{ref_img}">' if ref_img else '无图'}</div>
<div class="col"><div class="lab red">VLM 预测裁图</div>{f'<img src="data:image/png;base64,{prd_img}">' if prd_img else '无图'}</div>
</div></div>''')

    toc = "".join(f'<a href="#c{i}">{c["case_id"]}</a>' for i, c in enumerate(cases, 1))
    doc = f'''<!DOCTYPE html><html lang="zh"><head><meta charset="utf-8"><title>A1-09 · 纯 VLM 基线验证报告（3 Task）</title>
<style>
body{{font-family:-apple-system,"Segoe UI","Microsoft YaHei",sans-serif;background:#f5f7fb;color:#0f172a;margin:0;padding:24px 32px;line-height:1.55}}
h1{{font-size:22px;margin:0 0 4px}} h2{{font-size:16px;margin:22px 0 8px}} .sub{{color:#475569;font-size:13px;margin-bottom:14px}}
.cards{{display:flex;gap:12px;flex-wrap:wrap;margin:12px 0}} .kpi{{background:#fff;border:1px solid #dbe3f0;border-radius:10px;padding:12px 16px;min-width:160px}}
.kpi .n{{font-size:22px;font-weight:700}} .kpi .l{{font-size:12px;color:#64748b}}
table{{border-collapse:collapse;background:#fff;border:1px solid #dbe3f0;border-radius:8px;overflow:hidden;font-size:13px;width:100%;margin:8px 0}}
th,td{{padding:7px 10px;border-bottom:1px solid #eef2f7;text-align:left}} th{{background:#f1f5f9;color:#334155;font-weight:600}}
.toc{{display:flex;flex-wrap:wrap;gap:5px;margin:8px 0 16px}} .toc a{{font-size:11px;text-decoration:none;color:#1d4ed8;background:#e8efff;border:1px solid #c7d7fe;border-radius:999px;padding:1px 7px}}
.card{{background:#fff;border:1px solid #dbe3f0;border-radius:12px;padding:12px 14px;margin-bottom:14px}}
.head{{font-size:14px;margin-bottom:6px}} .tag{{font-size:11px;border-radius:999px;padding:1px 7px;margin-left:4px;background:#fee2e2;color:#b91c1c;border:1px solid #fca5a5}}
.meta{{font-size:12px;color:#475569;margin-bottom:8px;word-break:break-all}} code{{font-family:ui-monospace,Consolas,monospace;font-size:11.5px;color:#334155}}
.cols{{display:flex;gap:12px;align-items:flex-start}} .col{{flex:1;min-width:0;border:1px solid #e2e8f0;border-radius:8px;padding:8px;background:#fafbfd}}
.lab{{font-size:12px;font-weight:600;margin-bottom:6px}} .blue{{color:#1d4ed8}} .red{{color:#b91c1c}} img{{max-width:100%;border:1px solid #e5e7eb;background:#fff;display:block}}
.note{{background:#fff7ed;border:1px solid #fed7aa;border-radius:10px;padding:10px 14px;font-size:13px;margin:10px 0}}
</style></head><body>
<h1>A1-09 · 纯 VLM 基线验证报告（3 Task 验证集）</h1>
<div class="sub">模型 deepseek-flash（服务端报告 model=deepseek-flash；官方文档为 DeepSeek-V4.1-Flash-1214）；输入：3 Task / 4 页原始图片，无 OCR、无标注、无题数提示；temperature 0、thinking disabled、json_object + Prompt 内嵌 Schema + 本地严格校验。3 次调用均一次通过校验。</div>
<div class="cards">
<div class="kpi"><div class="n">0 / 35</div><div class="l">严格正确题数（0.00%）</div></div>
<div class="kpi"><div class="n">35 / 35</div><div class="l">预测题数 / 参考题数</div></div>
<div class="kpi"><div class="n">36 / 37</div><div class="l">预测分片 / 参考分片</div></div>
<div class="kpi"><div class="n">0.305</div><div class="l">平均 IoU（36 对分片）</div></div>
<div class="kpi"><div class="n">6.18 s</div><div class="l">API 总耗时（3 次调用）</div></div>
<div class="kpi"><div class="n">7,081</div><div class="l">总 tokens（入 6,097 / 出 984）</div></div>
</div>
<div class="note"><b>结论：</b>纯 VLM 在题目计数与题号顺序上全部正确（35/35 题），但坐标框精度远低于严格口径（墨迹缺/多 ≤30px）：35 题全部判 content_mismatch，平均 IoU 0.305、最高 0.857、IoU≥0.5 仅 10/36；T3 第 7 题漏掉第 2 个分片。同一 3 Task 上 OCR+规则 v6 严格 35/35（100%）、37/37 片。AI 辅助复核初筛仅 2 题（T1-1、T3-16）视觉内容基本完整，其余 33 题存在截断、混入或严重偏移；人工终裁待用户确认。</div>
<h2>对比（同一 3 Task / 4 页 / 35 题 / 37 片）</h2>
<table><thead><tr><th>指标</th><th>OCR+规则 v6</th><th>纯 VLM（deepseek-flash）</th></tr></thead><tbody>
<tr><td>Task / 页</td><td>3 / 4</td><td>3 / 4</td></tr>
<tr><td>参考题目 / 分片</td><td>35 / 37</td><td>35 / 37</td></tr>
<tr><td>预测题目 / 分片</td><td>35 / 37</td><td>35 / 36</td></tr>
<tr><td>严格正确题目</td><td>35 / 35（100.00%）</td><td>0 / 35（0.00%）</td></tr>
<tr><td>Task 完全正确</td><td>3 / 3（100%）</td><td>0 / 3（0%）</td></tr>
<tr><td>漏题 / 多题</td><td>0 / 0</td><td>0 / 0</td></tr>
<tr><td>分片数/页序不一致</td><td>0</td><td>1（T3-7：2 片→1 片）</td></tr>
<tr><td>内容墨迹不一致</td><td>0</td><td>35</td></tr>
<tr><td>推理耗时</td><td>67.6 s（本地 CPU，4 页冷启动）</td><td>API 6.18 s（总 6.28 s，3 次调用）</td></tr>
<tr><td>外部 API 成本</td><td>0</td><td>7,081 tokens；低峰 $0.00149 / 高峰 $0.00297</td></tr>
<tr><td>AI 辅助复核初筛</td><td>35 / 35</td><td>2 / 35（待人工终裁）</td></tr>
</tbody></table>
<h2>逐 Task</h2>
<table><thead><tr><th>Task</th><th>参考题/片</th><th>预测题/片</th><th>严格正确</th><th>漏/多</th><th>片数不一致</th><th>内容不一致</th></tr></thead><tbody>
{''.join(task_rows)}
<tr><td><b>合计</b></td><td>35 / 37</td><td>35 / 36</td><td>0 / 35（0.00%）</td><td>0 / 0</td><td>1</td><td>35</td></tr></tbody></table>
<h2>逐题对照（35 题，参考裁图 vs VLM 预测裁图）</h2>
<div class="toc">{toc}</div>
{''.join(cards)}
</body></html>'''
    out = OUT_DIR / "index.html"
    out.write_text(doc, encoding="utf8")
    print("wrote", out, round(out.stat().st_size / 1e6, 2), "MB")


if __name__ == "__main__":
    main()
