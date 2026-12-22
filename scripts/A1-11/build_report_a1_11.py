"""Build A1-11 HTML report: summary + candidate overlays + 35 per-question cards."""
import base64
import html
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJ = HERE.parents[1]
D11 = PROJ / "data/A1-11"
OUT = PROJ / "results/A1-11/index.html"


def b64(p):
    p = Path(p)
    return base64.b64encode(p.read_bytes()).decode("ascii") if p.exists() else None


def main():
    summary = json.loads((D11 / "summary.json").read_text(encoding="utf8"))
    comp = json.loads((D11 / "vlm_group/comparison.json").read_text(encoding="utf8"))
    pred = json.loads((D11 / "vlm_group/predictions.json").read_text(encoding="utf8"))["tasks"]
    ref = json.loads((D11 / "vlm_group/reference.json").read_text(encoding="utf8"))["tasks"]
    cases = comp["cases"]

    rows = []
    for name, ok, rate, tasks, api_s, tok, cost, note in [
        ("OCR+规则 v6（对照）", "35/35", "100%", "3/3", "0（本地67.6s）", "0", "$0", "现有强基线"),
        ("纯 VLM 最佳 A1-10 v3_zoom", "6/35", "17.14%", "0/3", "37次 / 42.68s", "34,569", "$0.00537", "VLM输出坐标，定位不达标"),
        ("A1-11 混合 v1", "26/35", "74.29%", "1/3", "3次 / 8.42s", "13,420", "$0.00235", "残差跨行级联"),
        ("A1-11 混合 v2", "29/35", "82.86%", "2/3", "3次 / 8.59s", "13,945", "$0.00194", "修复级联"),
        ("<b>A1-11 混合 v3（最终）</b>", "<b>32/35</b>", "<b>91.43%</b>", "<b>2/3</b>", "3次 / 7.86s", "14,362", "$0.00189", "补齐小残差；仅3题多余墨迹"),
    ]:
        rows.append(f"<tr><td>{name}</td><td>{ok}</td><td>{rate}</td><td>{tasks}</td><td>{api_s}</td><td>{tok}</td><td>{cost}</td><td>{note}</td></tr>")

    # candidate annotated thumbnails
    cand_imgs = []
    for ti in [1, 2, 3]:
        im = Image.open(D11 / f"candidates/t{ti}/page1_annot.jpg")
        im.thumbnail((620, 620), Image.LANCZOS)
        buf = io.BytesIO(); im.save(buf, "JPEG", quality=85)
        cand_imgs.append((ti, base64.b64encode(buf.getvalue()).decode("ascii")))

    cards = []
    for i, q in enumerate(ref, 1):
        pass
    # build cards ordered by task/number from reference list
    idx = 0
    for ti, gtask in enumerate(ref, 1):
        for qref in gtask["questions"]:
            idx += 1
            num = str(qref["number"])
            bad = next((c for c in cases if c["task"] == ti and c["number"] == num), None)
            labels = bad["labels"] if bad else []
            tag = "OK" if not labels else ",".join(labels)
            ref_img = b64(D11 / "vlm_group" / qref["full_image"])
            # find pred question by number+occurrence
            pq = next((x for x in pred[ti - 1]["questions"] if x["number"] == num), None)
            pred_img = b64(D11 / "vlm_group" / pq["full_image"]) if pq else None
            ref_f = "；".join(f"p{f['page']} {f['bbox']}" for f in qref["fragments"])
            prd_f = "；".join(f"p{f['page']} c{f.get('column','?')} {f['bbox']}" for f in pq["fragments"]) if pq else "—"
            met = ""
            if bad:
                met = "；".join(f"片{m['pair']} IoU {m['iou']:.3f} · 缺 {m['miss_px']}px · 多 {m['extra_px']}px" for m in bad["metrics"])
            cards.append(f'''<div class="card" id="c{idx}"><div class="head"><b>#{idx} T{ti} Q{num}</b> <span class="tag {'ok' if not labels else ''}">{html.escape(tag)}</span></div>
<div class="meta">参考：<code>{ref_f}</code><br>混合预测：<code>{prd_f}</code>{('<br>' + met) if met else ''}</div>
<div class="cols"><div class="col"><div class="lab blue">参考裁图</div>{f'<img src="data:image/png;base64,{ref_img}">' if ref_img else '无图'}</div>
<div class="col"><div class="lab red">A1-11 混合预测裁图</div>{f'<img src="data:image/png;base64,{pred_img}">' if pred_img else '无图'}</div></div></div>''')
    toc = "".join(f'<a href="#c{i}">{i}</a>' for i in range(1, len(cards) + 1))
    cand_html = "".join(f'<div class="cand"><div class="lab">Task {ti} · 候选块标注页（蓝=文本块，橙=图示/残差块）</div><img src="data:image/jpeg;base64,{d}"></div>' for ti, d in cand_imgs)

    doc = f'''<!DOCTYPE html><html lang="zh"><head><meta charset="utf-8"><title>A1-11 · OCR/图像候选块 + VLM 分组（混合架构）</title>
<style>
body{{font-family:-apple-system,"Segoe UI","Microsoft YaHei",sans-serif;background:#f5f7fb;color:#0f172a;margin:0;padding:24px 32px;line-height:1.55}}
h1{{font-size:21px;margin:0 0 4px}} h2{{font-size:16px;margin:22px 0 8px}} .sub{{color:#475569;font-size:13px;margin-bottom:12px}}
.kpis{{display:flex;gap:12px;flex-wrap:wrap;margin:10px 0}} .kpi{{background:#fff;border:1px solid #dbe3f0;border-radius:10px;padding:10px 14px}} .kpi b{{font-size:20px;display:block}}
.note{{background:#ecfdf5;border:1px solid #a7f3d0;border-radius:10px;padding:10px 14px;font-size:13px;margin:10px 0}}
table{{border-collapse:collapse;background:#fff;border:1px solid #dbe3f0;font-size:12.5px;width:100%;margin:8px 0}}
th,td{{padding:6px 8px;border-bottom:1px solid #eef2f7;text-align:left}} th{{background:#f1f5f9;color:#334155}}
.toc{{display:flex;flex-wrap:wrap;gap:5px;margin:8px 0 16px}} .toc a{{font-size:11px;text-decoration:none;color:#1d4ed8;background:#e8efff;border:1px solid #c7d7fe;border-radius:999px;padding:1px 7px}}
.card{{background:#fff;border:1px solid #dbe3f0;border-radius:12px;padding:12px 14px;margin-bottom:14px}}
.head{{font-size:14px;margin-bottom:6px}} .tag{{font-size:11px;border-radius:999px;padding:1px 7px;margin-left:4px;background:#fee2e2;color:#b91c1c;border:1px solid #fca5a5}} .tag.ok{{background:#dcfce7;color:#166534;border-color:#86efac}}
.meta{{font-size:12px;color:#475569;margin-bottom:8px;word-break:break-all}} code{{font-family:ui-monospace,Consolas,monospace;font-size:11.5px}}
.cols{{display:flex;gap:12px;align-items:flex-start}} .col{{flex:1;min-width:0;border:1px solid #e2e8f0;border-radius:8px;padding:8px;background:#fafbfd}}
.lab{{font-size:12px;font-weight:600;margin-bottom:6px}} .blue{{color:#1d4ed8}} .red{{color:#b91c1c}} img{{max-width:100%;border:1px solid #e5e7eb;background:#fff;display:block}}
.cands{{display:flex;gap:12px;flex-wrap:wrap}} .cand{{flex:1;min-width:260px;background:#fff;border:1px solid #dbe3f0;border-radius:10px;padding:8px}}
</style></head><body>
<h1>A1-11 · OCR/图像候选块 + VLM 语义分组（混合架构，不输出坐标）</h1>
<div class="sub">3 Task 验证档 pilot4_v3（4 页 / 35 题 / 37 片）；VLM=deepseek-flash（DeepSeek-V4.1-Flash-1214），temperature 0、thinking 关闭、json_object + 本地 Schema 校验；VLM 只返回题号 + block_ids + ignored_blocks，坐标由程序取候选块原坐标并集/留白生成。未使用 A1-08 / electronic_v2。</div>
<div class="kpis"><div class="kpi"><b>32 / 35</b>严格正确（91.43%）</div><div class="kpi"><b>2 / 3</b>Task 全对（T1 8/8、T2 11/11、T3 13/16）</div><div class="kpi"><b>35 / 37</b>预测题 / 片（与参考完全一致）</div><div class="kpi"><b>0 / 0</b>漏题 / 多题</div><div class="kpi"><b>3 次 / 7.86s</b>VLM API（$0.00189）</div></div>
<div class="note"><b>结论：混合方案方向成立。</b>VLM 完全不做坐标，只做语义归属，严格正确率由纯 VLM 最佳 6/35（17.14%）提升至 <b>32/35（91.43%）</b>，T1/T2 全卷全对；VLM 仅 1 处分组误判（T3 Q14 误收杂块 B79），其余 2 道（T3 Q1 带入 y289–295 标题墨迹、Q8 带入标题顶部 91px）为候选块矩形重叠导致的多余墨迹。三题主体内容均完整但按 30px 严格口径仍判 content_mismatch。距 ≥99%/≥90% 仍有差距；建议先做确定性重叠消除/杂块过滤，再扩到 9 Task。</div>
<h2>方案对比</h2>
<table><thead><tr><th>方案</th><th>严格正确题</th><th>正确率</th><th>Task 全对</th><th>VLM 调用/耗时</th><th>Tokens</th><th>低峰成本</th><th>说明</th></tr></thead><tbody>{''.join(rows)}</tbody></table>
<h2>候选块标注页</h2>
<div class="cands">{cand_html}</div>
<h2>逐题对照（35 题，参考 vs A1-11 混合）</h2>
<div class="toc">{toc}</div>
{''.join(cards)}
</body></html>'''
    OUT.write_text(doc, encoding="utf8")
    print("wrote", OUT, round(OUT.stat().st_size / 1e6, 2), "MB")


if __name__ == "__main__":
    from PIL import Image
    import io
    main()
