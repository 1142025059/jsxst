"""A1-29 all-794 review: for every reference question show 标准参考裁图 vs A1-29 交付结果裁图
(stacked, same source scale) + bbox offset metrics + strict0 flag/judge v2 verdict.
Reads only existing artifacts (no re-prediction). Occurrence-aware; T3 加试1-4 alias aligned.
"""
import base64
import html
import importlib.util
import io
import json
from collections import Counter
from pathlib import Path
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
PROJ = HERE.parents[1]
W = PROJ / "data/A1-31"
TAG = "group_prompt_v3_2_post_multi_expand"
INPUT = W / "input"
OUT = PROJ / "results/A1-31/all998_review.html"
TASK_IDS = list(range(1, 50))


def load_mod(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


br = load_mod("br25a28r", PROJ / "scripts/A1-25/build_report.py")
cc = load_mod("cc28a28r", HERE / "crop_compose.py")
COL_REF, COL_PRED = br.COL_REF, br.COL_PRED


def load(p):
    return json.loads(Path(p).read_text(encoding="utf8"))


def esc(s):
    return html.escape(str(s), quote=True)


def occ_qs(qs):
    out, cnt = {}, {}
    for q in qs:
        n = str(q["number"])
        c = cnt.get(n, 0)
        cnt[n] = c + 1
        out[(n, c)] = q
    return out


def b64(im, q=55, max_w=680):
    if im.width > max_w:
        im = im.resize((max_w, max(1, int(round(im.height * max_w / im.width)))), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=q, optimize=True)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def header(im, text, color):
    out = Image.new("RGB", (im.width, im.height + 30), (255, 255, 255))
    dr = ImageDraw.Draw(out)
    dr.rectangle([0, 0, im.width, 30], fill=color)
    dr.text((8, 6), text, font=br.load_font(16), fill=(255, 255, 255))
    out.paste(im, (0, 30))
    dr.rectangle([0, 30, im.width - 1, im.height + 29], outline=color, width=3)
    return out


def main():
    pred = load(W / TAG / "predictions.json")
    ref = load(W / "reference_source.json")
    flags_doc = load(W / "flags.json")
    judge = {r["case_id"]: r for r in load(W / "judge/predictions.json")["rows"]}
    tasks_map = load(W / "tasks.json")
    tmap = {t["task"]: t for t in load(W / "task_map.json")}
    pred_t = {t["task"]: t for t in pred["tasks"]}
    ref_t = {t["task"]: t for t in ref["tasks"]}

    ref_q = {ti: occ_qs(ref_t[ti]["questions"]) for ti in TASK_IDS}
    pred_q = {ti: occ_qs(pred_t[ti]["questions"]) for ti in TASK_IDS}
    T3_ALIAS = {f"加试{k}": (str(k), 1) for k in range(1, 5)}

    def get_pred(ti, key):
        p = pred_q[ti].get(key)
        if p is None and ti == 3 and key[1] == 0 and key[0] in T3_ALIAS:
            p = pred_q[3].get(T3_ALIAS[key[0]])
        return p

    fl_by_id = {}
    for f in flags_doc["flags"]:
        ti = f["task"]
        key = (str(f["key"][0]), f["key"][1])
        if key in ref_q[ti]:
            fl_by_id[f"T{ti}-Q{key[0]}-{key[1]}"] = f

    page_cache = {}

    def page_img(ti, pno):
        k = (ti, pno)
        if k not in page_cache:
            page_cache[k] = Image.open(INPUT / tasks_map[str(ti)][pno - 1]).convert("RGB")
        return page_cache[k]

    def ref_crop(ti, frags):
        pages = [page_img(ti, p) for p in range(1, len(tasks_map[str(ti)]) + 1)]
        fs = [dict(page=f["page"], bbox=[int(round(v)) for v in f["bbox"]]) for f in frags]
        return cc.compose_fragments(pages, fs)

    bad_cids = [r["case_id"] for r in judge.values() if r.get("verdict") == "fail"]
    bad_by_task = {}
    for cid in bad_cids:
        ti_b = int(cid.split("-")[0][1:])
        bad_by_task.setdefault(ti_b, []).append(cid)
    PRIORITY_TASKS = (45,)
    FOCUS_CIDS = ["T45-Q18-0"]
    task_order = sorted(TASK_IDS, key=lambda t: (0 if t in bad_by_task else (1 if t in PRIORITY_TASKS else 2), PRIORITY_TASKS.index(t) if t in PRIORITY_TASKS else t))

    cards, nav, stats_rows = [], [], []
    n_total = 0
    total = dict(rq=0, rule=0, flags=0, jp=0, jf=0, ok=0, allpass=0)
    ds_stats = {d: dict(tasks=0, rq=0, rule=0, flags=0, jp=0, jf=0, ok=0, allpass=0)
                for d in ("val_v1", "val_v2", "test_v3", "test_v4")}
    for ti in task_order:
        rq = ref_q[ti]
        pq = pred_q[ti]
        name = tmap[ti]["name"]
        ds = tmap[ti]["dataset"]
        nav.append(f'<a href="#T{ti}">{esc(name)}（{len(rq)}）</a>')
        cards.append(f'<section class="case" id="T{ti}"><div class="title">T{ti:02d} {esc(name)}（{ds}）全部题目：标准参考 vs A1-31 交付结果</div>')
        ok_rule = ok_judge = ok_all = 0
        key_list = list(rq.keys())
        bad_keys = [k for k in key_list if f"T{ti}-Q{k[0]}-{k[1]}" in bad_cids]
        focus_keys = [k for k in key_list if f"T{ti}-Q{k[0]}-{k[1]}" in FOCUS_CIDS]
        key_order = bad_keys + focus_keys + [k for k in key_list if k not in bad_keys and k not in focus_keys]
        for key in key_order:
            r = rq[key]
            num, occ = key
            n_total += 1
            cid = f"T{ti}-Q{num}-{occ}"
            p = get_pred(ti, key)
            rf = r["fragments"]
            pf = p["fragments"] if p else []
            fl = fl_by_id.get(cid)
            jr = judge.get(cid, {})
            offs = []
            for a, b in zip(rf, pf):
                if a["page"] != b["page"]:
                    offs.append(f"p{a['page']}→p{b['page']} 跨页")
                    continue
                ab = [int(round(v)) for v in a["bbox"]]; bb = [int(round(v)) for v in b["bbox"]]
                offs.append(f"p{a['page']} 左{bb[0]-ab[0]:+d} 上{bb[1]-ab[1]:+d} 右{bb[2]-ab[2]:+d} 下{bb[3]-ab[3]:+d}")
            if len(rf) != len(pf):
                offs.append(f"片段数 参考{len(rf)}/预测{len(pf)}")
            if fl:
                if ti == 3 and "加试" in cid and jr.get("rule"):
                    mi, ex = jr["rule"].get("miss_px"), jr["rule"].get("extra_px")
                    rtxt = "missing_or_extra_question(加试编号别名对齐)"
                else:
                    frs = fl.get("fragments") or [{}]
                    fr = max(frs, key=lambda x: (x.get("miss_px") or 0) + (x.get("extra_px") or 0))
                    mi, ex = fr.get("miss_px"), fr.get("extra_px")
                    rtxt = ",".join(fl.get("reasons", []))
                rule_txt = f'<span class="bad">flag（{esc(rtxt)}）</span> · miss {mi} px / extra {ex} px'
            else:
                ok_rule += 1
                rule_txt = '<span class="ok">strict0 规则通过</span>'
            if jr:
                if jr.get("verdict") == "pass":
                    ok_judge += 1
                vcls = "ok" if jr.get("verdict") == "pass" else "bad"
                jtxt = f'<span class="{vcls}">{esc(jr.get("verdict"))}</span> · {esc(jr.get("category"))} · {esc(jr.get("confidence") or "—")} — {esc(jr.get("reason"))}'
            else:
                jtxt = "—（规则通过，未进 judge）"
            if fl is None or jr.get("verdict") == "pass":
                ok_all += 1
            ref_txt = "；".join(f"p{f['page']} {[int(round(v)) for v in f['bbox']]}" for f in rf)
            pred_txt = "；".join(f"p{f['page']} {[int(round(v)) for v in f['bbox']]}" for f in pf) or "无"
            ri = b64(header(ref_crop(ti, rf), f"标准参考 · {cid}", COL_REF))
            if p:
                pi = b64(header(Image.open(W / TAG / p["full_image"]).convert("RGB"), f"我们的结果（A1-31 交付）· {cid}", COL_PRED))
            else:
                pi = b64(header(Image.new("RGB", (500, 120), "white"), "无预测", COL_PRED))
            badge = '<span class="ok">业务 pass</span>' if (fl is None or jr.get("verdict") == "pass") else '<span class="bad">业务 fail</span>'
            alias_tag = ' <span class="tag">T3 加试别名对齐</span>' if (ti == 3 and "加试" in cid) else ""
            cards.append(f'''<div class="q" id="{cid}">
<div class="qtitle">{cid}{alias_tag} {badge} <span class="meta">{esc(" ｜ ".join(offs))}</span></div>
<div class="meta">参考 bbox：{esc(ref_txt)}<br>预测 bbox：{esc(pred_txt)}</div>
<div class="meta">{rule_txt} ｜ judge v2: {jtxt}</div>
<img src="{ri}"><img src="{pi}" style="margin-top:8px">
</div>''')
        cards.append('</section>')
        nq = len(rq)
        nf = len([c for c in fl_by_id if c.startswith(f"T{ti}-Q") and int(c.split("-")[0][1:]) == ti])
        # recompute accurate counts for this task
        nf = 0; nrule = 0; njp = 0; njf = 0
        for key in rq:
            cid = f"T{ti}-Q{key[0]}-{key[1]}"
            if cid in fl_by_id:
                nf += 1
                if judge.get(cid, {}).get("verdict") == "pass": njp += 1
                else: njf += 1
            else:
                nrule += 1
        nok = nrule + njp
        ap = nok == nq
        stats_rows.append(f'<tr class="{"hl" if not ap else ""}"><td>T{ti:02d} {esc(name)}</td><td>{esc(ds)}</td><td>{nq}</td><td>{nrule}</td><td>{nf}</td><td>{njp} / {njf}</td><td>{nok}/{nq}</td></tr>')
        total["rq"] += nq; total["rule"] += nrule; total["flags"] += nf; total["jp"] += njp; total["jf"] += njf; total["ok"] += nok; total["allpass"] += int(ap)
        da = ds_stats[ds]
        da["tasks"] += 1; da["rq"] += nq; da["rule"] += nrule; da["flags"] += nf; da["jp"] += njp; da["jf"] += njf; da["ok"] += nok; da["allpass"] += int(ap)

    dsrows = []
    for ds in ("val_v1", "val_v2", "test_v3", "test_v4"):
        da = ds_stats[ds]
        dsrows.append(f'<tr><td>{esc(ds)}</td><td>{da["tasks"]}</td><td>{da["rq"]}</td><td>{da["rule"]}</td><td>{da["flags"]}</td><td>{da["jp"]} / {da["jf"]}</td><td>{da["ok"]}/{da["rq"]}（{da["ok"]/max(1,da["rq"])*100:.2f}%）</td><td>{da["allpass"]}/{da["tasks"]}</td></tr>')
    dsrows.append(f'<tr><td>合计</td><td>49</td><td>{total["rq"]}</td><td>{total["rule"]}</td><td>{total["flags"]}</td><td>{total["jp"]} / {total["jf"]}</td><td>{total["ok"]}/{total["rq"]}（{total["ok"]/total["rq"]*100:.2f}%）</td><td>{total["allpass"]}/49</td></tr>')

    body = f'''<h1>A1-31 全部 {n_total} 题人工复核：标准参考 vs 我们的结果（49 Task 回归）</h1>
<div class="top">用途：逐题对照标准参考裁图与 A1-31 交付裁图（同一原图比例、上下排列），判断偏移/空白边/残影是否业务可接受；T45-Q18-0（上一轮唯一 fail，已修复）置顶。每题给出：参考/预测片段 bbox、逐片段边缘偏移（预测边−参考边 px）、strict0 规则 miss/extra（基于涂白交付图）、judge v2 结论（原样）。<br>
范围：49 Task 回归 = 原 39 Task（val_v1 9 + val_v2 10 + test_v3 20）+ electronic_v4 降级回归集 test_v4 10 Task；合计 998 题 / 1065 参考片；使用 A1-31 冻结流程（qwen3.5-ocr + VLM prompt_v3_2 + 扩框后处理 + 涂白 strict0 + judge v2）。T3 加试1-4 已按 page3 坐标/顺序与 VLM 重复编号 1-4 别名对齐。</div>
<div class="nav"><b style="color:#a01d1d">Bad Case 直达：</b>{' · '.join(f'<a href="#{c}">{c}</a>' for c in (bad_cids or FOCUS_CIDS))} ｜ {' '.join(nav)} ｜ <a href="#table">汇总表</a></div>
<div class="stats"><div class="stat"><b>{total['ok']} / {total['rq']}（{total['ok']/total['rq']*100:.2f}%）</b>业务口径通过（strict0 规则 {total['rule']} + judge v2 pass {total['jp']}）</div>
<div class="stat"><b>{total['allpass']} / 49</b>Task 全题通过</div>
<div class="stat"><b>{total['flags']} / {total['rq']}</b>flags：judge v2 {total['jp']} pass / {total['jf']} fail</div>
<div class="stat"><b>注意</b>绿=标准参考，红=我们的结果；参考与结果均按原始像素比例渲染</div></div>
<section class="case" id="table"><div class="title">跨批次合计</div>
<table><thead><tr><th>数据集</th><th>Task</th><th>参考题</th><th>规则通过</th><th>flag</th><th>judge pass/fail</th><th>合计</th><th>Task 全通过</th></tr></thead><tbody>{''.join(dsrows)}</tbody></table></section>
<section class="case"><div class="title">逐 Task 汇总表</div>
<table><thead><tr><th>Task</th><th>数据集</th><th>参考题</th><th>strict0 规则通过</th><th>flag</th><th>judge pass/fail</th><th>合计</th></tr></thead><tbody>{''.join(stats_rows)}</tbody></table></section>
{''.join(cards)}'''
    css = '''*{box-sizing:border-box} body{margin:0;background:#f3f5f8;color:#1c2430;font-family:"Segoe UI","Microsoft YaHei",system-ui,sans-serif}
.wrap{max-width:1150px;margin:0 auto;padding:24px 18px 60px} h1{font-size:22px;margin:0 0 8px} .top{color:#4a5668;font-size:13.5px;line-height:1.7;margin-bottom:12px}
.nav{margin:8px 0 14px;font-size:13.5px} .nav a{color:#1f4e9c;text-decoration:none;margin-right:6px}
.stats{display:flex;flex-wrap:wrap;gap:10px;margin:10px 0 16px}
.stat{background:#fff;border:1px solid #dfe4ec;border-radius:10px;padding:8px 12px;font-size:12.5px;color:#5a6678} .stat b{display:block;font-size:15px;color:#1c2430}
.case{background:#fff;border:1px solid #dfe4ec;border-radius:14px;padding:14px 16px;margin:0 0 20px}
.title{font-size:18px;font-weight:700;margin-bottom:6px}
.q{border:1px solid #e6ebf2;border-radius:10px;padding:10px 12px;margin:12px 0;background:#fbfcfe}
.qtitle{font-size:15px;font-weight:700;margin-bottom:3px} .meta{font-size:12.5px;color:#5a6678;line-height:1.6}
.q img{display:block;width:100%;height:auto;border:1px solid #eef1f5;border-radius:6px}
.ok{color:#0b6b3a;font-weight:700} .bad{color:#a01d1d;font-weight:700}
.tag{display:inline-block;font-size:11px;padding:0 5px;border-radius:4px;background:#dbe7f7;color:#1f4e9c;font-weight:600}
table{width:100%;border-collapse:collapse;font-size:13px} th,td{border:1px solid #e2e7ee;padding:6px 8px;text-align:left} th{background:#f3f6fb}
tr.hl td{background:#fff1f1;color:#a01d1d;font-weight:700}'''
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(f'<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8"><title>A1-31 全部998题回归复核</title><style>{css}</style></head><body><div class="wrap">{body}</div></body></html>', encoding="utf8")
    print("wrote", OUT, round(OUT.stat().st_size / 1024 / 1024, 1), "MB", "questions", n_total, "total", total)


if __name__ == "__main__":
    main()
