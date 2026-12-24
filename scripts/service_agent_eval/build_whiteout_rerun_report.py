#!/usr/bin/env python3
"""Build self-contained HTML report for the two-page whiteout-reflection rerun."""
from __future__ import annotations

import base64
import json
import html
from pathlib import Path
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
EVAL = ROOT / "results/service_agent_eval_t1_t10/whiteout_reflect_t2q9_t7q15_eval.json"
OUT_DIR = ROOT / "results/service_agent_eval_t1_t10/whiteout_reflect_t2q9_t7q15_report"
ASSETS = OUT_DIR / "assets"
OLD_ASSETS = ROOT / "results/service_agent_eval_t1_t10/visual_reflect_v2_t1_t10_report/assets"
WORK = ROOT / "results/service_agent_eval_t1_t10/whiteout_reflect_t2q9_t7q15_work"


def b64img(path: Path, max_w: int | None = None) -> str:
    p = path
    if max_w:
        with Image.open(path) as im:
            if im.width > max_w:
                nh = int(round(im.height * max_w / im.width))
                p = ASSETS / (path.stem + "_small.jpg")
                p.parent.mkdir(parents=True, exist_ok=True)
                im.convert("RGB").resize((max_w, nh), Image.Resampling.LANCZOS).save(p, "JPEG", quality=88)
    return "data:image/jpeg;base64," + base64.b64encode(p.read_bytes()).decode("ascii")


def img_tag(path: Path, label: str, max_w: int | None = 900) -> str:
    return (f'<figure><img src="{b64img(path, max_w)}" alt="{html.escape(label)}">'
            f'<figcaption>{html.escape(label)}</figcaption></figure>')


def fmt_blocks(blocks):
    return "[" + ", ".join(str(x) for x in blocks) + "]"


def main():
    ASSETS.mkdir(parents=True, exist_ok=True)
    data = json.loads(EVAL.read_text(encoding="utf8"))
    cases = {int(c["task_no"]): c for c in data["cases"]}
    t2, t7 = cases[2], cases[7]

    # Crop the T7 reflection composite around Q15 so magenta b6/b7/b8 labels are readable.
    t7_refl = Path(t7["reflect_image_path"])
    t7_crop = ASSETS / "t7_q15_reflect_composite.jpg"
    with Image.open(t7_refl) as im:
        W, H = im.size
        # Composite: original x offset 132*1.5=198; crop full width, y corresponding to Q15.
        im.crop((0, int(220 * H / 3394), W, min(H, int(1700 * H / 3394)))).save(t7_crop, "JPEG", quality=90)

    # Diagnose T2-Q9 with the old diagnostic image (same page/blocks; retained as block-view evidence).
    t2_diag = OLD_ASSETS / "diag_t2_q9.jpg"
    t2_ref = OLD_ASSETS / "ref_t2_q9.jpg"
    t2_pred = WORK / "task12_page2/crops/q_9.jpg"
    t7_ref = OLD_ASSETS / "ref_t7_q15.jpg"
    t7_pred = WORK / "task17_page3/crops/q_15.jpg"

    t2_status = "仍失败：extra 8135px，反思输出完全未变"
    t7_status = "已修复：miss 1840px → 5px（≤30px 容差），通过严格检查"
    t2_cls = "fail"
    t7_cls = "pass"

    rows = "".join([
        f'<tr class="{t2_cls}"><td>T2-Q9</td><td>extra 8135px</td><td>extra {t2["extra_px"]}px</td>'
        f'<td>{fmt_blocks(t2["initial_q_refs"])}</td><td>{fmt_blocks(t2["reflect_q_refs"])}</td>'
        f'<td>{"变化" if t2["reflect_changed"] else "未变化"}</td><td>{t2_status}</td></tr>',
        f'<tr class="{t7_cls}"><td>T7-Q15</td><td>miss 1840px</td><td>miss {t7["miss_px"]}px / extra {t7["extra_px"]}px</td>'
        f'<td>{fmt_blocks(t7["initial_q_refs"])}</td><td>{fmt_blocks(t7["reflect_q_refs"])}</td>'
        f'<td>{"变化" if t7["reflect_changed"] else "未变化"}</td><td>{t7_status}</td></tr>',
    ])

    s = data["summary"]
    cards = f"""
    <div class="cards">
      <div class="card"><div class="k">重跑页面</div><div class="v">{s['rerun_pages']}</div></div>
      <div class="card"><div class="k">严格通过</div><div class="v">{s['strict_ok']} / {s['rerun_pages']}</div></div>
      <div class="card"><div class="k">LLM 调用</div><div class="v">{s['llm_calls']}</div></div>
      <div class="card"><div class="k">费用</div><div class="v">¥{s['cost_cny']:.4f}</div></div>
      <div class="card"><div class="k">墙钟耗时</div><div class="v">{s['wall_s']}s</div></div>
    </div>
    """

    body = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<title>涂白块反思：T2-Q9 与 T7-Q15 单页重跑</title>
<style>
body{{font-family:-apple-system,"Segoe UI","Microsoft YaHei",sans-serif;margin:24px;color:#222;background:#fafafa}}
h1{{margin:0 0 8px}} h2{{margin-top:32px;border-left:5px solid #444;padding-left:10px}}
.sub{{color:#555;margin-bottom:16px}}
.cards{{display:flex;gap:12px;flex-wrap:wrap;margin:16px 0}}
.card{{background:#fff;border:1px solid #ddd;border-radius:8px;padding:10px 16px;min-width:120px}}
.k{{font-size:12px;color:#777}} .v{{font-size:22px;font-weight:600;margin-top:4px}}
table{{border-collapse:collapse;width:100%;background:#fff}} th,td{{border:1px solid #ddd;padding:8px 10px;text-align:left;vertical-align:top;font-size:13px}}
tr.fail td{{background:#fff0f0}} tr.pass td{{background:#f0fff4}}
figure{{margin:0;background:#fff;border:1px solid #ddd;padding:8px;border-radius:6px}}
figure img{{width:100%;height:auto;display:block}} figcaption{{font-size:12px;color:#555;margin-top:6px}}
.grid2{{display:grid;grid-template-columns:1fr 1fr;gap:14px}} .grid3{{display:grid;grid-template-columns:1fr 1fr 1fr;gap:14px}}
pre{{background:#fff;border:1px solid #ddd;border-radius:6px;padding:10px;overflow:auto;font-size:12px}}
.code{{font-family:ui-monospace,Consolas,monospace}}
.note{{background:#fff8e8;border:1px solid #f0d08a;border-radius:6px;padding:10px 12px;margin:10px 0}}
</style></head><body>
<h1>涂白块反思：T2-Q9 / T7-Q15 单页重跑</h1>
<div class="sub">仅重跑坏例所在页面：Task2 第 2 页（Q9）、Task7 第 3 页（Q15）；初轮 + 反思各 1 次调用，历史 run 未修改。</div>
{cards}
<table>
<tr><th>Case</th><th>重跑前</th><th>重跑后</th><th>初轮 blocks</th><th>反思后 blocks</th><th>反思结果</th><th>结论</th></tr>
{rows}
</table>

<h2>T2-Q9（Task2 第 2 页）</h2>
<div class="note"><b>结论：仍未解决。</b> 反思前后 Q9 blocks 都是 b12–b15，输出与初轮完全一致；extra 8135px 仍是 b12（“要求．全部选对的得 6 分…”大题说明第二行）。首尾清单已提示“Q9: 首块 b12”，但反思模型没有执行删除。</div>
<div class="grid2">
{img_tag(t2_ref, "标准参考（Q9）")}
{img_tag(t2_pred, "本次重跑提取结果（Q9，带出 b12 说明尾行）")}
</div>
<div style="margin-top:12px">{img_tag(t2_diag, "墨迹分块 / VLM 归属诊断：b12 被标为 Q9（橙框），正确应从 Q9 删除")}</div>
<p><b>原始 blocks：</b></p>
<pre class="code">初轮 Q9: b12, b13, b14, b15
反思 Q9: b12, b13, b14, b15
首尾清单: Q9: 首块 b12；末块 b15
涂白块检查清单: （本页没有未归属或会被严格 mask 涂白的候选块）</pre>

<h2>T7-Q15（Task7 第 3 页）</h2>
<div class="note"><b>结论：已修复。</b> 初轮漏选图左侧纵轴标签 b6/b7/b8；涂白块清单把 b6/b7/b8 标为 IGN 且最近 Q15:fig0（11–18px），反思将 b6/b7/b8 补入 Q15；严格检查 miss 1840px → 5px（≤30px）。</div>
<div class="grid2">
{img_tag(t7_ref, "标准参考（Q15）")}
{img_tag(t7_pred, "本次重跑提取结果（Q15，已包含图左侧纵轴标签 b6/b7/b8）")}
</div>
<div style="margin-top:12px">{img_tag(t7_crop, "反思输入合成图（Q15 区域）：b6/b7/b8 以 b6->IGN? 洋红色高亮暴露给反思 VLM")}</div>
<p><b>原始 blocks：</b></p>
<pre class="code">初轮 Q15: b1–b5, fig0, b9–b16
反思 Q15: b1–b5, fig0, b6, b7, b8, b9–b16
涂白块检查清单:
- b6 | owner=IGN | rect=[462,596,491,721]；最近题目 Q15:fig0（距离 11px）
- b7 | owner=IGN | rect=[468,727,484,746]；最近题目 Q15:fig0（距离 18px）
- b8 | owner=IGN | rect=[462,752,489,834]；最近题目 Q15:fig0（距离 13px）</pre>
</body></html>"""
    out = OUT_DIR / "index_single.html"
    out.write_text(body, encoding="utf8")
    print(out)


if __name__ == "__main__":
    main()