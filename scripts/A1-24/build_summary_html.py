"""Build HTML summary of current development-validation sets and the held-out test set."""
import json
from collections import defaultdict
from pathlib import Path
from urllib.parse import quote

HERE = Path(__file__).resolve().parent
PROJ = HERE.parents[1]
ROOT = PROJ.parents[1]
RESULTS = PROJ / "results"
OUT = RESULTS / "summary_dev_test_sets.html"


def file_url(p):
    p = Path(p).resolve()
    return "file:///" + quote(str(p).replace("\\", "/"), safe="/:")


def load(p):
    return json.loads(Path(p).read_text(encoding="utf8"))


def manifest_stats(rows):
    return dict(pages=len(rows), questions=None, fragments=sum(len(r["kinds"]) for r in rows),
                continuations=sum(r["kinds"].count("continuation") for r in rows))


def task_status(work, ti, ref_q):
    flags = load(work / "flags.json")
    judge = {r["case_id"]: r for r in load(work / "judge/predictions.json")["rows"]}
    tf = [f for f in flags["flags"] if f["task"] == ti]
    jp = sum(1 for f in tf if judge.get(f"T{ti}-Q{f['key'][0]}-{f['key'][1]}", {}).get("verdict") == "pass")
    ok = ref_q - len(tf) + jp
    return dict(flag=len(tf), jpass=jp, ok=ok, total=ref_q, passed=(ok == ref_q))


def page_links(files, base):
    return " ".join(f'<a class="pg" href="{file_url(Path(base) / f)}" target="_blank">p{i}</a>'
                    for i, f in enumerate(files, 1))


def main():
    # ---------------- electronic_v1 (9 Task) ----------------
    v1_man = []
    for split in ("dev", "test"):
        for r in load(ROOT / f"interview/a1_ocr/local/clean_math_v1/{split}/manifest.json"):
            rr = dict(r); rr["_split"] = split
            rr["_base"] = ROOT / f"interview/a1_ocr/local/clean_math_v1/{split}"
            v1_man.append(rr)
    v1_by_src = defaultdict(list)
    for r in v1_man:
        v1_by_src[r["source_id"]].append(r)
    v1_ref = load(PROJ / "data/A1-21/reference_source.json")
    v1_tasks = load(PROJ / "data/A1-21/group_prompt_v3/predictions.json")["tasks"]
    v1_rows = []
    for t, pred in zip(v1_ref["tasks"], v1_tasks):
        ti = t["task"]; sid = t["source_id"]
        pages = sorted(v1_by_src[sid], key=lambda r: r["page_number"])
        st = task_status(PROJ / "data/A1-23/regression/v9", ti, len(t["questions"]))
        qids = {q for r in pages for q in r["question_ids"]}
        v1_rows.append(dict(
            ti=ti, sid=sid, group=pages[0]["split_group"], pages=len(pages),
            w=pages[0]["width"], h=pages[0]["height"], q=len(qids),
            frags=sum(len(r["kinds"]) for r in pages),
            cont=sum(r["kinds"].count("continuation") for r in pages),
            files=[r["file"] for r in pages], base=pages[0]["_base"],
            split=pages[0]["_split"], st=st))

    # ---------------- electronic_v2 (10 Task) ----------------
    v2_man = load(PROJ / "datasets/test/electronic_v2/manifest.json")
    v2_by_src = defaultdict(list)
    for r in v2_man:
        v2_by_src[r["source_id"]].append(r)
    v2_ref = load(PROJ / "data/A1-23/reference_source.json")
    v2_rows = []
    for t in v2_ref["tasks"]:
        ti = t["task"]; sid = t["source_id"]
        pages = sorted(v2_by_src[sid], key=lambda r: r["page_number"])
        st = task_status(PROJ / "data/A1-23/regression/e10", ti, len(t["questions"]))
        qids = {q for r in pages for q in r["question_ids"]}
        v2_rows.append(dict(
            ti=ti, sid=sid, group=pages[0]["split_group"], pages=len(pages),
            w=pages[0]["width"], h=pages[0]["height"], q=len(qids),
            frags=sum(len(r["kinds"]) for r in pages),
            cont=sum(r["kinds"].count("continuation") for r in pages),
            files=[r["file"] for r in pages],
            base=PROJ / "datasets/test/electronic_v2", st=st))

    # ---------------- electronic_v3 (20 Task test) ----------------
    v3_ds = load(PROJ / "datasets/test/electronic_v3/dataset.json")
    v3_man = load(PROJ / "datasets/test/electronic_v3/manifest.json")
    v3_by_src = defaultdict(list)
    for r in v3_man:
        v3_by_src[r["source_id"]].append(r)
    v3_rows = []
    for t in v3_ds["tasks"]:
        sid = t["source_id"]
        pages = sorted(v3_by_src[sid], key=lambda r: r["page_number"])
        v3_rows.append(dict(
            ti=t["task"], sid=sid, group=t["split_group"], pages=t["pages"],
            w=t["width"], h=t["height"], q=t["questions"], frags=t["fragments"], cont=t["continuations"],
            files=t["files"], base=PROJ / "datasets/test/electronic_v3", note=t["note"],
            orient=t["orientation"]))

    def sum_stats(rows):
        return dict(tasks=len(rows), pages=sum(r["pages"] for r in rows), q=sum(r["q"] for r in rows),
                    frags=sum(r["frags"] for r in rows), cont=sum(r["cont"] for r in rows))

    s1, s2, s3 = sum_stats(v1_rows), sum_stats(v2_rows), sum_stats(v3_rows)
    s_all = dict(tasks=s1["tasks"] + s2["tasks"], pages=s1["pages"] + s2["pages"],
                 q=s1["q"] + s2["q"], frags=s1["frags"] + s2["frags"], cont=s1["cont"] + s2["cont"])

    def status_badge(st):
        if st is None:
            return '<span class="wait">待评测</span>'
        if st["passed"]:
            return f'<span class="ok">通过 {st["ok"]}/{st["total"]}</span>' + (
                f'<span class="muted">（规则通过 + flag {st["flag"]} judge pass {st["jpass"]}）</span>' if st["flag"] else "")
        return f'<span class="bad">未通过 {st["ok"]}/{st["total"]}</span>'

    def table_v1_v2(rows, with_status=True):
        trs = []
        for r in rows:
            orient = "横" if r["w"] > r["h"] else "竖"
            trs.append(
                f"<tr><td>T{r['ti']:02d}</td><td><code>{r['sid']}</code></td><td>{r['group']}</td>"
                f"<td>{orient} {r['w']}×{r['h']}</td><td>{r['pages']}</td><td>{r['q']}</td>"
                f"<td>{r['frags']}</td><td>{r['cont']}</td>"
                f"<td>{page_links(r['files'], r['base'])}</td>"
                f"{'<td>' + status_badge(r.get('st')) + '</td>' if with_status else ''}</tr>")
        head = "<tr><th>Task</th><th>source_id</th><th>split_group</th><th>版面</th><th>页</th><th>题</th><th>片</th><th>续片</th><th>原图</th>" + ("<th>A1-23 回归</th>" if with_status else "") + "</tr>"
        return f"<table><thead>{head}</thead><tbody>{''.join(trs)}</tbody></table>"

    def table_v3(rows):
        trs = []
        for r in rows:
            trs.append(
                f"<tr><td>T{r['ti']:02d}</td><td><code>{r['sid']}</code></td><td>{r['group']}</td>"
                f"<td>{'横' if r['w'] > r['h'] else '竖'} {r['w']}×{r['h']}</td><td>{r['pages']}</td><td>{r['q']}</td>"
                f"<td>{r['frags']}</td><td>{r['cont']}</td><td>{page_links(r['files'], r['base'])}</td>"
                f"<td>{r['note']}</td></tr>")
        head = "<tr><th>Task</th><th>source_id</th><th>split_group</th><th>版面</th><th>页</th><th>题</th><th>片</th><th>续片</th><th>原图</th><th>说明</th></tr>"
        return f"<table><thead>{head}</thead><tbody>{''.join(trs)}</tbody></table>"

    def L(path, text):
        return f'<a href="{file_url(path)}" target="_blank">{text}</a>'

    v1_links = " ".join([
        L(PROJ / "data/A1-21/reference_source.json", "reference_source.json"),
        L(PROJ / "data/A1-23/regression/v9/group_prompt_v3_post_multi/predictions.json", "predictions.json"),
        L(PROJ / "data/A1-23/regression/v9/group_prompt_v3_post_multi/comparison.json", "comparison.json"),
        L(PROJ / "data/A1-23/regression/v9/flags.json", "flags.json"),
        L(PROJ / "data/A1-23/regression/v9/judge/predictions.json", "judge/predictions.json"),
        L(ROOT / "interview/a1_ocr/local/clean_math_v1/dev/manifest.json", "dev manifest"),
        L(ROOT / "interview/a1_ocr/local/clean_math_v1/test/manifest.json", "test manifest"),
        L(RESULTS / "A1-23/regression19_report.html", "19 Task 回归报告"),
    ])
    v2_links = " ".join([
        L(PROJ / "datasets/test/electronic_v2/dataset.json", "dataset.json"),
        L(PROJ / "datasets/test/electronic_v2/manifest.json", "manifest.json"),
        L(PROJ / "data/A1-23/reference_source.json", "reference_source.json"),
        L(PROJ / "data/A1-23/regression/e10/group_prompt_v3_post_multi/predictions.json", "predictions.json"),
        L(PROJ / "data/A1-23/regression/e10/group_prompt_v3_post_multi/comparison.json", "comparison.json"),
        L(PROJ / "data/A1-23/regression/e10/flags.json", "flags.json"),
        L(PROJ / "data/A1-23/regression/e10/judge/predictions.json", "judge/predictions.json"),
        L(RESULTS / "A1-23/regression19_report.html", "19 Task 回归报告"),
    ])
    v3_links = " ".join([
        L(PROJ / "datasets/test/electronic_v3/dataset.json", "dataset.json"),
        L(PROJ / "datasets/test/electronic_v3/manifest.json", "manifest.json"),
        L(PROJ / "datasets/test/electronic_v3/reference_source.json", "reference_source.json"),
        L(PROJ / "data/A1-24/tasks.json", "tasks.json"),
        L(PROJ / "data/A1-24/reference_source.json", "data/A1-24 reference_source.json"),
        L(RESULTS / "A1-24/dataset_report.html", "electronic_v3 建库报告"),
        L(RESULTS / "A1-24/contact_first_pages.jpg", "首页联系表"),
    ])

    html = f"""<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>jsxst · 开发验证集与测试集汇总</title>
<style>
*{{box-sizing:border-box}} body{{margin:0;background:#f3f5f8;color:#1c2430;font-family:"Segoe UI","Microsoft YaHei",system-ui,sans-serif}}
.wrap{{max-width:1500px;margin:0 auto;padding:28px 20px 60px}} h1{{font-size:23px;margin:0 0 6px}} h2{{font-size:19px;margin:0 0 4px}} h3{{font-size:16px;margin:18px 0 6px}}
.top{{color:#5a6678;font-size:14px;line-height:1.7;margin-bottom:18px}}
.case{{background:#fff;border:1px solid #dfe4ec;border-radius:14px;padding:16px 18px 18px;margin:18px 0 24px;box-shadow:0 1px 3px rgba(20,30,50,.06)}}
.sub{{font-size:13.5px;color:#4a5668;margin-top:5px;line-height:1.65}}
.stats{{display:flex;flex-wrap:wrap;gap:10px;margin:12px 0 6px}}
.stat{{background:#f7f9fc;border:1px solid #e2e7ee;border-radius:10px;padding:8px 14px;font-size:12.5px;color:#5a6678}}
.stat b{{display:block;font-size:17px;color:#1c2430}}
.links{{margin:8px 0 10px;font-size:13px;line-height:2}} .links a{{margin-right:10px}}
a{{color:#1f4e9c;text-decoration:none}} a:hover{{text-decoration:underline}}
table{{width:100%;border-collapse:collapse;margin-top:8px;font-size:12.5px}} th,td{{border:1px solid #e2e7ee;padding:6px 8px;text-align:left;vertical-align:top}} th{{background:#f3f6fb;color:#33415c;font-weight:600}}
code{{background:#f1f4f9;border-radius:4px;padding:1px 5px;font-size:12px}}
.pg{{display:inline-block;padding:1px 6px;margin:1px 3px 1px 0;border:1px solid #cbd5e4;border-radius:999px;font-size:11.5px;background:#f7faff}}
.ok{{color:#0b6b3a;font-weight:700}} .bad{{color:#a01d1d;font-weight:700}} .wait{{color:#8a5a00;font-weight:700}} .muted{{color:#8893a5;font-size:11.5px;margin-left:4px}}
</style></head><body><div class="wrap">
<h1>jsxst · 当前开发验证集与测试集汇总</h1>
<div class="top">上游来源均为 <code>ccace/chinese-exam-question-regions</code>（train · subject=math，revision 7accd6f1）。<br>
<b>开发验证集 = electronic_v1（9 Task）+ electronic_v2（10 Task）= 19 Task / {s_all['pages']} 页 / {s_all['q']} 题 / {s_all['frags']} 片</b>，A1-23 当前规则 0 容差 + VLM judge 全部通过（19/19 Task，380/380 题）。<br>
<b>测试集 = electronic_v3（20 Task / {s3['pages']} 页 / {s3['q']} 题 / {s3['frags']} 片）</b>，与 v1/v2 的 source_id / split_group / 上游哈希完全隔离，尚未跑评测（未见测试集）。</div>

<section class="case">
  <h2>一、开发验证集（electronic_v1 + electronic_v2，19 Task）</h2>
  <div class="stats">
    <div class="stat"><b>19 Task</b>总 Task</div>
    <div class="stat"><b>{s_all['pages']} 页</b>总页数</div>
    <div class="stat"><b>{s_all['q']} 题</b>总题数</div>
    <div class="stat"><b>{s_all['frags']} 片</b>总分片</div>
    <div class="stat"><b>{s_all['cont']} 片</b>续片（continuation）</div>
    <div class="stat"><b>380 / 380</b>A1-23 规则+judge 通过</div>
  </div>
  <div class="sub">electronic_v1：9 Task / {s1['pages']} 页 / {s1['q']} 题 / {s1['frags']} 片 / {s1['cont']} 续片（原 clean_math_v1 的 dev 5 Task + test 4 Task）；electronic_v2：10 Task / {s2['pages']} 页 / {s2['q']} 题 / {s2['frags']} 片 / {s2['cont']} 续片（原 A1-07 建库，现因参与 A1-23 调优，实际作为观察/回归集）。</div>

  <h3>1. electronic_v1（9 Task · 27 页 · 177 题 · 182 片）</h3>
  <div class="links">资源：{v1_links}</div>
  {table_v1_v2(v1_rows)}

  <h3>2. electronic_v2（10 Task · 31 页 · 203 题 · 221 片）</h3>
  <div class="links">资源：{v2_links}</div>
  {table_v1_v2(v2_rows)}
</section>

<section class="case">
  <h2>二、测试集（electronic_v3，20 Task）</h2>
  <div class="stats">
    <div class="stat"><b>{s3['tasks']} Task</b>总 Task</div>
    <div class="stat"><b>{s3['pages']} 页</b>总页数</div>
    <div class="stat"><b>{s3['q']} 题</b>总题数</div>
    <div class="stat"><b>{s3['frags']} 片</b>总分片</div>
    <div class="stat"><b>{s3['cont']} 片</b>续片</div>
    <div class="stat"><b>待评测</b>未见测试集</div>
  </div>
  <div class="sub">来源与隔离：同上游 train·math；排除与 v1/v2（58 页 / 19 source_id / 19 split_group）相同 source_id、split_group 或上游哈希的试卷；整卷完整（页序 1..N）；每道题至少 1 个 whole 起始分片；20 个 source_id / split_group 均唯一。相似度：vs 现有 58 页最高 0.7417、入选页两两最高 0.7223（阈值 0.97）；彩色饱和度异常像素最大 0.00115；人工查看首页联系表均为干净黑白印刷卷。版面：8 个竖版单栏（3/4/6 页）+ 12 个横版三栏（2 页）。</div>
  <div class="links">资源：{v3_links}</div>
  {table_v3(v3_rows)}
</section>
<div class="sub">生成脚本：scripts/A1-24/build_summary_html.py ｜ 本页：results/summary_dev_test_sets.html</div>
</div></body></html>"""
    OUT.write_text(html, encoding="utf8")
    print("wrote", OUT, round(OUT.stat().st_size / 1024, 1), "KB")
    print("v1", s1, "v2", s2, "v3", s3)


if __name__ == "__main__":
    main()
