"""Report for validation set electronic_v1 T01-T05 under the new clean post-process scheme."""
import json
from pathlib import Path
from urllib.parse import quote

HERE = Path(__file__).resolve().parent
PROJ = HERE.parents[1]
D21 = PROJ / "data/A1-21"
WORK = PROJ / "data/A1-23/regression/val_t01_t05"
OUT = PROJ / "results/A1-24"


def file_url(p):
    return "file:///" + quote(str(Path(p).resolve()).replace("\\", "/"), safe="/:")


def main():
    comp = json.loads((WORK / "group_prompt_v3_post_multi/comparison.json").read_text(encoding="utf8"))
    flags = json.loads((WORK / "flags.json").read_text(encoding="utf8"))
    judge = {r["case_id"]: r for r in json.loads((WORK / "judge/predictions.json").read_text(encoding="utf8"))["rows"]}
    fl_by_id = {f"T{f['task']}-Q{f['key'][0]}-{f['key'][1]}": f for f in flags["flags"]}

    task_rows, sum_ok, sum_total, tasks_pass = [], 0, 0, 0
    for t in comp["tasks"]:
        ti = t["task"]
        tf = [f for f in flags["flags"] if f["task"] == ti]
        jp = sum(1 for f in tf if judge.get(f"T{ti}-Q{f['key'][0]}-{f['key'][1]}", {}).get("verdict") == "pass")
        jf = len(tf) - jp
        ok = t["reference_questions"] - len(tf) + jp
        sum_ok += ok; sum_total += t["reference_questions"]
        if ok == t["reference_questions"]:
            tasks_pass += 1
        st = f'<span class="ok">通过 {ok}/{t["reference_questions"]}</span>' if ok == t["reference_questions"] else f'<span class="bad">未通过 {ok}/{t["reference_questions"]}</span>'
        task_rows.append(
            f"<tr><td>T{ti:02d}</td><td>{t['reference_questions']}</td><td>{t['predicted_questions']}</td>"
            f"<td>{t['reference_fragments']}</td><td>{t['predicted_fragments']}</td>"
            f"<td>{t['reference_questions'] - len(tf)}</td><td>{len(tf)}</td><td>{jp} / {jf}</td><td>{st}</td></tr>")

    flag_rows = []
    for cid, r in judge.items():
        f = fl_by_id[cid]
        fr = max(f.get("fragments", []) or [{}], key=lambda x: x.get("miss_px", 0) + x.get("extra_px", 0))
        cls = "ok" if r["verdict"] == "pass" else "bad"
        ed = WORK / "judge/evidence" / cid
        flag_rows.append(
            f"<tr><td>{cid}</td><td>{', '.join(f['reasons'])}</td><td>{fr.get('miss_px')} / {fr.get('extra_px')}</td>"
            f"<td><span class='{cls}'>{r['verdict']}</span></td><td>{r['category']}</td><td>{r['confidence']}</td>"
            f"<td>{r['reason']}</td><td><a href='{file_url(ed / '1_ref.jpg')}' target='_blank'>ref</a> · "
            f"<a href='{file_url(ed / '2_pred.jpg')}' target='_blank'>pred</a> · "
            f"<a href='{file_url(ed / '3_overview.jpg')}' target='_blank'>overview</a></td></tr>")

    links = " ".join([
        f'<a href="{file_url(WORK / "group_prompt_v3_post_multi/predictions.json")}" target="_blank">predictions.json</a>',
        f'<a href="{file_url(WORK / "group_prompt_v3_post_multi/comparison.json")}" target="_blank">comparison.json</a>',
        f'<a href="{file_url(WORK / "flags.json")}" target="_blank">flags.json</a>',
        f'<a href="{file_url(WORK / "judge/predictions.json")}" target="_blank">judge/predictions.json</a>',
        f'<a href="{file_url(WORK / "reference_source.json")}" target="_blank">reference_source.json</a>',
        f'<a href="{file_url(PROJ / "results/summary_dev_test_sets.html")}" target="_blank">验证集/测试集汇总</a>',
    ])
    html = f"""<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>A1-24 · 验证集 electronic_v1 T01-T05 测试报告（新后处理方案）</title>
<style>
*{{box-sizing:border-box}} body{{margin:0;background:#f3f5f8;color:#1c2430;font-family:"Segoe UI","Microsoft YaHei",system-ui,sans-serif}}
.wrap{{max-width:1280px;margin:0 auto;padding:28px 20px 60px}} h1{{font-size:22px;margin:0 0 6px}} .top{{color:#5a6678;font-size:14px;line-height:1.7;margin-bottom:16px}}
.case{{background:#fff;border:1px solid #dfe4ec;border-radius:14px;padding:16px 18px 18px;margin:16px 0 22px;box-shadow:0 1px 3px rgba(20,30,50,.06)}}
.title{{font-size:18px;font-weight:700}} .sub{{font-size:13.5px;color:#4a5668;margin-top:5px;line-height:1.65}}
.stats{{display:flex;flex-wrap:wrap;gap:10px;margin:12px 0}}
.stat{{background:#fff;border:1px solid #dfe4ec;border-radius:10px;padding:8px 14px;font-size:12.5px;color:#5a6678}} .stat b{{display:block;font-size:17px;color:#1c2430}}
table{{width:100%;border-collapse:collapse;margin-top:10px;font-size:12.5px}} th,td{{border:1px solid #e2e7ee;padding:6px 8px;text-align:left;vertical-align:top}} th{{background:#f3f6fb;color:#33415c;font-weight:600}}
.ok{{color:#0b6b3a;font-weight:700}} .bad{{color:#a01d1d;font-weight:700}} .links a{{margin-right:10px}}
</style></head><body><div class="wrap">
<h1>验证集 electronic_v1 · T01–T05 测试报告（新后处理方案）</h1>
<div class="top">验证集共 19 Task（electronic_v1 9 + electronic_v2 10），本次先测前 5 个 Task：electronic_v1 T01–T05（15 页 / 95 题 / 97 参考片）。<br>
新后处理：OCR 块 → VLM 归类 → 按页/栏合并大框 → 原页绝对坐标拼接 → 只涂白不合法内容（页眉页脚/纯页码/非本题块墨迹），不做几何拆分。评测：规则 0 容差 → flag 交 deepseek-flash VLM judge（整题参考 vs 交付涂白裁图）。<br>资源：{links}</div>
<div class="stats">
  <div class="stat"><b>{sum_ok} / {sum_total}</b>题通过（规则+judge）</div>
  <div class="stat"><b>{tasks_pass} / 5</b>Task 通过</div>
  <div class="stat"><b>{flags['rule_pass']} / {sum_total}</b>规则 0 容差自动通过</div>
  <div class="stat"><b>{len(flags['flags'])}</b>进入 judge 的 flag</div>
  <div class="stat"><b>{sum(1 for r in judge.values() if r['verdict'] == 'pass')} pass / {sum(1 for r in judge.values() if r['verdict'] == 'fail')} fail</b>judge 结论</div>
</div>

<section class="case">
  <div class="title">逐 Task 结果</div>
  <table><thead><tr><th>Task</th><th>参考题</th><th>预测题</th><th>参考片</th><th>预测片</th><th>规则通过</th><th>flag</th><th>judge pass/fail</th><th>合计</th></tr></thead>
  <tbody>{''.join(task_rows)}</tbody></table>
</section>

<section class="case">
  <div class="title">规则 flag → judge 明细</div>
  <table><thead><tr><th>Case</th><th>规则 flag</th><th>miss / extra</th><th>judge</th><th>category</th><th>conf</th><th>reason</th><th>证据</th></tr></thead>
  <tbody>{''.join(flag_rows)}</tbody></table>
  <div class="sub">全部 7 个 flag 均为边距/抗锯齿级小差异（最大 extra 162px，T5 Q1），judge 全部判 pass；无截断、无混入他题。</div>
</section>

<section class="case">
  <div class="title">说明</div>
  <div class="sub">本次只跑了验证集前 5 个 Task（electronic_v1 T01–T05），未跑其余 14 个验证 Task，也未重跑测试集 20 Task。T03 的加试页题号已按验证集约定归一化为 加试1..4；任务 1–5 片段数与参考一致（97 vs 97）。</div>
</section>
</div></body></html>"""
    out = OUT / "val_t01_t05_report.html"
    out.write_text(html, encoding="utf8")
    print("wrote", out, round(out.stat().st_size / 1024, 1), "KB")


if __name__ == "__main__":
    main()
