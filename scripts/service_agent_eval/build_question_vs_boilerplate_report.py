#!/usr/bin/env python3
"""Build self-contained HTML report for the T2/T7 question-vs-boilerplate test."""
from __future__ import annotations

import base64
import html
import json
from pathlib import Path
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "results/service_agent_eval_t1_t10"
RAW = BASE / "question_vs_boilerplate_t2_t7_raw.json"
EVAL = BASE / "question_vs_boilerplate_t2_t7_eval.json"
INIT_EVAL = BASE / "question_vs_boilerplate_t2_t7_initial_eval.json"
OUT_DIR = BASE / "question_vs_boilerplate_t2_t7_report"
ASSETS = OUT_DIR / "assets"
OLD_ASSETS = BASE / "visual_reflect_v2_t1_t10_report/assets"


def b64(path: Path, max_w: int = 900) -> str:
    p = path
    with Image.open(path) as im:
        if im.width > max_w:
            nh = int(round(im.height * max_w / im.width))
            ASSETS.mkdir(parents=True, exist_ok=True)
            p = ASSETS / (path.stem + "_small.jpg")
            im.convert("RGB").resize((max_w, nh), Image.Resampling.LANCZOS).save(p, "JPEG", quality=88)
    return "data:image/jpeg;base64," + base64.b64encode(p.read_bytes()).decode("ascii")


def img(path: Path, label: str) -> str:
    return (f'<figure><img src="{b64(path)}" alt="{html.escape(label)}">'
            f'<figcaption>{html.escape(label)}</figcaption></figure>')


def main():
    ASSETS.mkdir(parents=True, exist_ok=True)
    raw = json.loads(RAW.read_text(encoding="utf8"))
    ev = json.loads(EVAL.read_text(encoding="utf8"))
    init_ev = json.loads(INIT_EVAL.read_text(encoding="utf8"))
    s = ev["summary"]
    si = init_ev["summary"]
    runs = {int(r["task_no"]): r for r in raw["runs"]}
    tasks = {int(t["task_no"]): t for t in ev["tasks"]}
    init_tasks = {int(t["task_no"]): t for t in init_ev["tasks"]}

    task_rows = []
    for tno in (2, 7):
        r = runs[tno]
        d = r["detail"]
        t = tasks[tno]
        meta = d.get("meta") or {}
        task_rows.append(
            f"<tr><td>T{tno}</td><td>{d['id']}</td><td>{t['reference_questions']}</td>"
            f"<td>{t['predicted_questions']}</td><td>{t['ok_questions']} / {t['reference_questions']}</td>"
            f"<td>{t['flagged_questions']}</td><td>{d.get('llm_calls')}</td>"
            f"<td>{meta.get('visual_reflect_changed_pages')}</td>"
            f"<td>{meta.get('initial_wall_seconds')}s / {meta.get('visual_reflect_wall_seconds')}s</td>"
            f"<td>{d.get('duration_ms')} ms</td></tr>"
        )

    # Reflection gain table: initial-only vs final (after visual reflect).
    gain_rows = []
    for tno in (2, 7):
        ti = init_tasks[tno]
        tf = tasks[tno]
        fi = ", ".join(f"Q{x['question_no']} {'/'.join(x['labels'])}" for x in ti["flags"]) or "—"
        ff = ", ".join(f"Q{x['question_no']} {'/'.join(x['labels'])}" for x in tf["flags"]) or "—"
        gain = tf["ok_questions"] - ti["ok_questions"]
        gain_rows.append(
            f"<tr><td>T{tno}</td><td>{ti['ok_questions']} / {ti['reference_questions']}</td><td>{fi}</td>"
            f"<td>{tf['ok_questions']} / {tf['reference_questions']}</td><td>{ff}</td>"
            f"<td>+{gain} 题</td></tr>"
        )
    gain_rows.append(
        f"<tr><td><b>合计</b></td><td><b>{si['strict_ok']} / {si['reference_questions']}</b></td>"
        f"<td><b>{si['flagged_questions']} 个 flag</b></td><td><b>{s['strict_ok']} / {s['reference_questions']}</b></td>"
        f"<td><b>{s['flagged_questions']} 个 flag</b></td>"
        f"<td><b>+{s['strict_ok'] - si['strict_ok']} 题</b></td></tr>"
    )

    # Previous bad cases now pass: compare reference vs new extraction.
    t2_pred = ROOT / "service/data/runs/run_190/crops/q_009.jpg"
    t7_pred = ROOT / "service/data/runs/run_191/crops/q_015.jpg"
    t2_ref = OLD_ASSETS / "ref_t2_q9.jpg"
    t7_ref = OLD_ASSETS / "ref_t7_q15.jpg"

    cost = sum(float(r["detail"].get("cost_cny") or 0) for r in raw["runs"])
    calls = sum(int(r["detail"].get("llm_calls") or 0) for r in raw["runs"])
    m2 = runs[2]["detail"].get("meta") or {}
    m7 = runs[7]["detail"].get("meta") or {}
    body = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<title>题目 vs 套话提示词：T2 / T7 测试报告</title>
<style>
body{{font-family:-apple-system,"Segoe UI","Microsoft YaHei",sans-serif;margin:24px;color:#222;background:#fafafa}}
h1{{margin:0 0 8px}} h2{{margin-top:30px;border-left:5px solid #444;padding-left:10px}}
.sub{{color:#555;margin-bottom:14px}}
.cards{{display:flex;gap:12px;flex-wrap:wrap;margin:14px 0}}
.card{{background:#fff;border:1px solid #ddd;border-radius:8px;padding:10px 16px;min-width:118px}}
.k{{font-size:12px;color:#777}} .v{{font-size:22px;font-weight:600;margin-top:4px}}
table{{border-collapse:collapse;width:100%;background:#fff}} th,td{{border:1px solid #ddd;padding:8px 10px;text-align:left;font-size:13px;vertical-align:top}}
th{{background:#f2f2f2}}
.clean td{{background:#f0fff4}}
.grid2{{display:grid;grid-template-columns:1fr 1fr;gap:14px}}
figure{{margin:0;background:#fff;border:1px solid #ddd;padding:8px;border-radius:6px}}
figure img{{width:100%;height:auto;display:block}} figcaption{{font-size:12px;color:#555;margin-top:6px}}
pre{{background:#fff;border:1px solid #ddd;border-radius:6px;padding:10px;overflow:auto;font-size:12px;font-family:ui-monospace,Consolas,monospace}}
.note{{background:#f0fff4;border:1px solid #9bd3a8;border-radius:6px;padding:10px 12px;margin:10px 0}}
.res{{font-size:12px;color:#555;margin-top:8px}} .res a{{color:#2563eb}}
</style></head><body>
<h1>题目 vs 套话提示词：T2 / T7 测试报告</h1>
<div class="sub">并行跑 Task2（task_id=12，run {runs[2]['detail']['id']}）与 Task7（task_id=17，run {runs[7]['detail']['id']}）；策略 agent_vision，visual_reflect=true，scale=1.5；A4 1600×2263，严格 block mask，INK=170，容差 30px。</div>
<div class="res">资源：<a href="../question_vs_boilerplate_t2_t7_raw.json">raw</a> · <a href="../question_vs_boilerplate_t2_t7_initial_eval.json">反思前 eval</a> · <a href="../question_vs_boilerplate_t2_t7_eval.json">反思后 eval</a> · <a href="../whiteout_reflect_t2q9_t7q15_report/index_single.html">上一轮单页重跑报告</a></div>

<div class="cards">
  <div class="card"><div class="k">参考题 / 预测题</div><div class="v">{s['reference_questions']} / {s['predicted_questions']}</div></div>
  <div class="card"><div class="k">反思前严格通过</div><div class="v">{si['strict_ok']} / {si['reference_questions']}</div></div>
  <div class="card"><div class="k">反思后严格通过</div><div class="v">{s['strict_ok']} / {s['reference_questions']}</div></div>
  <div class="card"><div class="k">反思收益</div><div class="v">+{s['strict_ok'] - si['strict_ok']} 题</div></div>
  <div class="card"><div class="k">反思前 Bad case</div><div class="v">{si['flagged_questions']}</div></div>
  <div class="card"><div class="k">反思后 Bad case</div><div class="v">{s['flagged_questions']}</div></div>
  <div class="card"><div class="k">全净 Task（反思后）</div><div class="v">{len(s['fully_clean_tasks'])} / 2</div></div>
  <div class="card"><div class="k">LLM 调用</div><div class="v">{calls}</div></div>
  <div class="card"><div class="k">总费用</div><div class="v">¥{cost:.4f}</div></div>
  <div class="card"><div class="k">批次墙钟</div><div class="v">{raw.get('wall_s')}s</div></div>
</div>

<h2>逐 Task 结果</h2>
<table>
<tr><th>Task</th><th>Run</th><th>参考题</th><th>预测题</th><th>严格通过</th><th>Flag</th><th>LLM 调用</th><th>反思改动页</th><th>初轮 / 反思墙钟</th><th>运行耗时</th></tr>
{''.join(task_rows)}
</table>

<h2>反思前 vs 反思后（反思收益）</h2>
<table>
<tr><th>Task</th><th>反思前严格通过</th><th>反思前 flag</th><th>反思后严格通过</th><th>反思后 flag</th><th>反思收益</th></tr>
{''.join(gain_rows)}
</table>
<div class="note"><b>反思收益来源：</b>T7 初轮 Q15 漏选图左侧纵轴标签 b6/b7/b8，严格检查 missing 1840px；反思补入后 Q15 通过，T7 由 18/19 提升到 19/19。T2 初轮已正确区分 b12 套话，所以反思没有改动也保持 19/19。</div>

<h2>Bad case 列表（反思后）</h2>
<div class="note"><b>本次没有 bad case：0 个严格 flag。</b> T2、T7 均 19/19 通过严格 block mask 检查（miss/extra 均 ≤30px）。</div>

<h2>原坏例复核（本次已通过）</h2>
<div class="note"><b>T2-Q9：</b>反思前初轮已将 b11、b12 归为 section_header，Q9 blocks = b13–b15；b12 套话不再并入 Q9，reflection 保持正确，extra 8135px 消失。T2 反思前 19/19 → 反思后 19/19。</div>
<div class="grid2">
{img(t2_ref, "T2-Q9 标准参考")}
{img(t2_pred, "T2-Q9 本次提取结果（run190）")}
</div>
<pre>T2-Q9 初轮 blocks: b13, b14, b15
T2-Q9 反思 blocks: b13, b14, b15
T2 section_header: b11, b12
T2-Q9 mask_rects: [49,1097,1084,1135], [99,1147,1258,1184], [102,1201,1304,1266]</pre>

<div class="note" style="margin-top:18px"><b>T7-Q15：</b>反思前初轮漏选图左侧纵轴标签 b6/b7/b8，严格检查 missing 1840px（T7 18/19）；反思根据涂白块清单把 b6/b7/b8 加入 Q15，反思后 19/19 通过。</div>
<div class="grid2">
{img(t7_ref, "T7-Q15 标准参考")}
{img(t7_pred, "T7-Q15 本次提取结果（run191）")}
</div>
<pre>T7-Q15 初轮 blocks: b1–b5, fig0, b9–b16
T7-Q15 反思 blocks: b1–b5, fig0, b6, b7, b8, b9–b16
T7-Q15 新增 mask_rects: [462,596,491,721], [468,727,484,746], [462,752,489,834]</pre>

<h2>运行记录</h2>
<table>
<tr><th>阶段</th><th>配置 / 结果</th></tr>
<tr><td>任务提交</td><td>Task2 与 Task7 并行，POST /api/tasks/{{12,17}}/runs；两 Task 各 4 页</td></tr>
<tr><td>初轮 VLM</td><td>每页 1 次，两 Task 共 8 次（含 Task 总调用计数）；T2 初轮墙钟 {m2.get('initial_wall_seconds')}s，T7 {m7.get('initial_wall_seconds')}s</td></tr>
<tr><td>反思 VLM</td><td>visual_reflect=true；T2 改动页 {m2.get('visual_reflect_changed_pages')}，T7 改动页 {m7.get('visual_reflect_changed_pages')}；反思墙钟 T2 {m2.get('visual_reflect_wall_seconds')}s，T7 {m7.get('visual_reflect_wall_seconds')}s</td></tr>
<tr><td>评估</td><td>evaluate_masked.py；参考 {s['reference_questions']}，预测 {s['predicted_questions']}，通过 {s['strict_ok']}，flag {s['flagged_questions']}</td></tr>
<tr><td>批次墙钟 / 成本</td><td>{raw.get('wall_s')}s / ¥{cost:.4f}（两 Task LLM 成本合计）</td></tr>
</table>
</body></html>"""
    out = OUT_DIR / "index_single.html"
    out.write_text(body, encoding="utf8")
    print(out)


if __name__ == "__main__":
    main()