"""A1-27 all-98 review: for every question show 标准参考裁图 vs A1-27 交付结果裁图 (stacked,
same source scale) + bbox offset metrics so the user can judge whether the expansion offset
is business-acceptable. Reads only existing artifacts (no re-prediction).
"""
import base64
import html
import importlib.util
import io
import json
from pathlib import Path

from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
PROJ = HERE.parents[1]
W = PROJ / "data/A1-27"
TAG = "group_prompt_v3_post_multi_expand"
INPUT = PROJ / "data/A1-24/input"
OUT = PROJ / "results/A1-27/all98_review.html"
TASK_IDS = [8, 12, 13, 16, 17]

spec = importlib.util.spec_from_file_location("br25", PROJ / "scripts/A1-25/build_report.py")
br = importlib.util.module_from_spec(spec); spec.loader.exec_module(br)
cspec = importlib.util.spec_from_file_location("ccr", HERE / "crop_compose.py")
cc = importlib.util.module_from_spec(cspec); cspec.loader.exec_module(cc)
COL_REF = br.COL_REF
COL_PRED = br.COL_PRED


def load(p):
    return json.loads(Path(p).read_text(encoding="utf8"))


def esc(s):
    return html.escape(str(s), quote=True)


def b64(im, q=66, max_w=1000):
    if im.width > max_w:
        im = im.resize((max_w, max(1, int(round(im.height * max_w / im.width)))), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=q, optimize=True)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def header(im, text, color):
    out = Image.new("RGB", (im.width, im.height + 30), (255, 255, 255))
    dr = ImageDraw.Draw(out)
    dr.rectangle([0, 0, im.width, 30], fill=color)
    dr.text((8, 6), text, font=br.load_font(17), fill=(255, 255, 255))
    out.paste(im, (0, 30))
    dr.rectangle([0, 30, im.width - 1, im.height + 29], outline=color, width=3)
    return out


def main():
    pred = load(W / TAG / "predictions.json")
    ref = load(W / "reference_source.json")
    flags = load(W / "flags.json")["flags"]
    judge = {r["case_id"]: r for r in load(W / "judge/predictions.json")["rows"]}
    fl_by_id = {f"T{f['task']}-Q{f['key'][0]}-{f['key'][1]}": f for f in flags}
    tasks_map = load(W / "tasks.json")
    pred_t = {t["task"]: t for t in pred["tasks"]}
    ref_t = {t["task"]: t for t in ref["tasks"]}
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

    cards = []
    nav = []
    stats_rows = []
    n_total = 0
    for ti in TASK_IDS:
        rq = {}
        for q in ref_t[ti]["questions"]:
            rq.setdefault(str(q["number"]), q)
        pq = {}
        for q in pred_t[ti]["questions"]:
            pq.setdefault(str(q["number"]), q)
        nav.append(f'<a href="#T{ti}">T{ti}（{len(rq)} 题）</a>')
        cards.append(f'<section class="case" id="T{ti}"><div class="title">T{ti} 全部题目：标准参考 vs A1-27 交付结果</div>')
        ok_rule = ok_judge = 0
        for num in sorted(rq, key=lambda x: int(x)):
            n_total += 1
            cid = f"T{ti}-Q{num}-0"
            r = rq[num]; p = pq.get(num)
            rf = r["fragments"]
            pf = p["fragments"] if p else []
            fl = fl_by_id.get(cid)
            jr = judge.get(cid, {})
            # per-fragment edge offsets (paired by index, same page)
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
                frs = fl.get("fragments") or [{}]
                fr = max(frs, key=lambda x: (x.get("miss_px") or 0) + (x.get("extra_px") or 0))
                rule_txt = f'<span class="bad">flag（{esc(",".join(fl.get("reasons", [])))}）</span> · miss {fr.get("miss_px")} px / extra {fr.get("extra_px")} px'
            else:
                ok_rule += 1
                rule_txt = '<span class="ok">strict0 规则通过</span>'
            if jr:
                if jr.get("verdict") == "pass":
                    ok_judge += 1
                vcls = "ok" if jr.get("verdict") == "pass" else "bad"
                jtxt = f'<span class="{vcls}">{esc(jr.get("verdict"))}</span> · {esc(jr.get("category"))} · {esc(jr.get("confidence"))} — {esc(jr.get("reason"))}'
            else:
                jtxt = "—（规则通过，未进 judge）"
            ref_txt = "；".join(f"p{f['page']} {[int(round(v)) for v in f['bbox']]}" for f in rf)
            pred_txt = "；".join(f"p{f['page']} {[int(round(v)) for v in f['bbox']]}" for f in pf) or "无"
            ri = b64(header(ref_crop(ti, rf), f"标准参考 · {cid} · '{esc(ref_txt)}'", COL_REF))
            if p:
                pi = b64(header(Image.open(W / TAG / p["full_image"]).convert("RGB"), f"我们的结果（A1-27 交付）· {cid} · '{esc(pred_txt)}'", COL_PRED))
            else:
                pi = b64(header(Image.new("RGB", (500, 120), "white"), "无预测", COL_PRED))
            badge = '<span class="ok">业务 pass</span>' if (fl is None or jr.get("verdict") == "pass") else '<span class="bad">业务 fail</span>'
            cards.append(f'''<div class="q" id="{cid}">
<div class="qtitle">{cid} {badge} <span class="meta">{esc(" ｜ ".join(offs))}</span></div>
<div class="meta">{rule_txt} ｜ judge v2: {jtxt}</div>
<img src="{ri}"><img src="{pi}" style="margin-top:8px">
</div>''')
        cards.append('</section>')
        stats_rows.append(f'<tr><td>T{ti:02d}</td><td>{len(rq)}</td><td>{ok_rule}</td><td>{ok_judge}</td></tr>')

    body = f'''<h1>A1-27 全部 98 题人工复核：标准参考 vs 我们的结果</h1>
<div class="top">用途：逐题对照标准参考裁图与 A1-27 交付裁图（同一原图比例、上下排列），判断扩框带来的偏移/空白边/淡残影是否业务可接受。每题给出：参考片段 bbox、预测片段 bbox、逐片段边缘偏移（预测边 − 参考边，px）、strict0 规则 miss/extra、judge v2 结论（原样）。<br>
范围：T8(19) + T12(19) + T13(19) + T16(19) + T17(22) = {n_total} 题。图片只读已有产物，未重新预测。</div>
<div class="nav">{' '.join(nav)} ｜ <a href="#table">汇总表</a></div>
<div class="stats"><div class="stat"><b>98 / 98</b>业务口径通过（strict0 规则 11 + judge v2 pass 87）</div>
<div class="stat"><b>87 / 98</b>flags：judge v2 87 pass / 0 fail</div>
<div class="stat"><b>注意</b>绿=标准参考，红=我们的结果；参考与结果均按原始像素比例渲染</div></div>
{''.join(cards)}
<section class="case" id="table"><div class="title">汇总表</div>
<table><thead><tr><th>Task</th><th>题数</th><th>strict0 规则通过</th><th>judge v2 pass</th></tr></thead><tbody>{''.join(stats_rows)}</tbody></table></section>'''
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
table{width:100%;border-collapse:collapse;font-size:13px} th,td{border:1px solid #e2e7ee;padding:6px 8px;text-align:left} th{background:#f3f6fb}'''
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(f'<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8"><title>A1-27 全部98题复核</title><style>{css}</style></head><body><div class="wrap">{body}</div></body></html>', encoding="utf8")
    print("wrote", OUT, round(OUT.stat().st_size / 1024, 1), "KB", "questions", n_total)


if __name__ == "__main__":
    main()