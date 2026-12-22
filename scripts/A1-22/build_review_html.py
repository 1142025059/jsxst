"""Build human-review page for A1-21 judge pilot (zero-tolerance flags)."""
import base64, io, json
from pathlib import Path
from PIL import Image

HERE = Path(__file__).resolve().parent
PROJ = HERE.parents[1]
D20 = PROJ / "data/A1-22"
OUT = PROJ / "results/A1-22"


def img_b64(path, max_w=760, q=80):
    im = Image.open(path).convert("RGB")
    if im.width > max_w:
        im = im.resize((max_w, int(round(im.height * max_w / im.width))), Image.LANCZOS)
    buf = io.BytesIO(); im.save(buf, "JPEG", quality=q, optimize=True)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def main():
    doc = json.loads((D20 / "judge/predictions.json").read_text(encoding="utf8"))
    rows = doc["rows"]
    n_flag = len(rows)
    n_pass = sum(1 for r in rows if r["verdict"] == "pass")
    n_fail = sum(1 for r in rows if r["verdict"] == "fail")
    fl_doc = json.loads((D20 / "flags.json").read_text(encoding="utf8"))
    rule_pass = fl_doc.get("rule_pass", 0)
    total = fl_doc.get("n_ref_questions", 203)
    STRUCT = {"fragment_count_mismatch", "page_sequence_mismatch", "missing_or_extra_question", "cross_page"}
    reasons_map = {f"T{fl['task']}-Q{fl['key'][0]}-{fl['key'][1]}": fl.get("reasons", []) for fl in fl_doc.get("flags", [])}
    struct_ids = {cid for cid, rs in reasons_map.items() if any(x in STRUCT for x in rs)}
    n_struct = len(struct_ids)
    accepted = rule_pass + sum(1 for r in rows if r["verdict"] == "pass" and r["case_id"] not in struct_ids)
    u = doc.get("total", {}).get("usage", {}) or {}
    hit = u.get("prompt_cache_hit_tokens", 0); miss = u.get("prompt_cache_miss_tokens", 0); out = u.get("completion_tokens", 0)
    usd = (hit * 0.003 + miss * 0.15 + out * 0.6) / 1e6
    calls = doc.get("total", {}).get("calls", len(rows))
    secs = doc.get("total", {}).get("seconds", 0)

    trs = []
    cards = []
    for r in rows:
        cid = r["case_id"]; ed = D20 / "judge/evidence" / cid
        v = r["verdict"]; cls = "pass" if v == "pass" else "fail"
        eff = "fail（结构）" if cid in struct_ids else v
        trs.append(
            f"<tr class='{'pass' if (v == 'pass' and cid not in struct_ids) else 'fail'}'><td><a href='#{cid}'><code>{cid}</code></a></td>"
            f"<td>{r['rule']['miss_px']} / {r['rule']['extra_px']}</td>"
            f"<td><b>{eff}</b></td><td>{r['category']}</td><td>{r['confidence']}</td><td>{r['reason']}</td>"
            f"<td>{r['seconds']}s</td></tr>"
        )
        cards.append(f"""
<section class="card {cls}" id="{cid}">
  <div class="chead">
    <div><div class="eyebrow">FLAG · {cid}</div>
      <h2>rule flag: miss {r['rule']['miss_px']}px · extra {r['rule']['extra_px']}px → judge <span class="v {cls}">{v}</span></h2></div>
    <div class="chips">
      <span class="chip">category: {r['category']}</span>
      <span class="chip">confidence: {r['confidence']}</span>
      <span class="chip">ref {r['rule']['ref_bbox']}</span>
      <span class="chip">pred {r['rule']['pred_bbox']}</span>
    </div>
  </div>
  <div class="reason"><b>judge 理由：</b>{r['reason']}</div>
  <div class="grid4">
    <figure><figcaption>① 参考裁图（ref crop）</figcaption><img src="{img_b64(ed/'1_ref.jpg')}"></figure>
    <figure><figcaption>② 待审预测裁图（pred crop）</figcaption><img src="{img_b64(ed/'2_pred.jpg')}"></figure>
  </div>
  <div class="grid4">
    <figure><figcaption>③ 整题标注（绿=ref 红=pred，洋红=extra，青=miss）</figcaption><img src="{img_b64(ed/'3_overview.jpg')}"></figure>
    <figure><figcaption>④ 差异放大</figcaption><img src="{img_b64(ed/'4_zoom.jpg')}"></figure>
  </div>
</section>""")

    css = """
:root{--bg:#0b0f17;--panel:#121826;--line:#253046;--text:#e7ecf5;--muted:#93a1b8}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);font-family:"Segoe UI","Microsoft YaHei",system-ui,sans-serif}
.wrap{max-width:1280px;margin:0 auto;padding:26px 20px 60px}
h1{font-size:23px;margin:0 0 8px}h2{font-size:17px;margin:4px 0 0}
.sub{color:var(--muted);font-size:14px;line-height:1.65}
.stats{display:flex;flex-wrap:wrap;gap:10px;margin:16px 0 20px}
.stat{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:10px 14px;font-size:13px}
.stat b{color:#fff;font-size:16px;display:block}
table{width:100%;border-collapse:collapse;font-size:12.5px;background:var(--panel);border:1px solid var(--line);border-radius:10px;overflow:hidden}
th,td{border-bottom:1px solid var(--line);padding:7px 9px;text-align:left;vertical-align:top}
th{background:#0e1422;color:#aebbd0}
tr.pass td:nth-child(3){color:#7ef2a8}tr.fail td:nth-child(3){color:#ff9a9a}
a{color:#9fc3ff;text-decoration:none}
.card{background:var(--panel);border:1px solid var(--line);border-left:5px solid #2b3550;border-radius:12px;padding:16px;margin:18px 0 24px}
.card.pass{border-left-color:#14c85a}.card.fail{border-left-color:#f53c3c}
.chead{display:flex;justify-content:space-between;gap:12px;flex-wrap:wrap;align-items:flex-start}
.eyebrow{font-size:11px;letter-spacing:.12em;color:var(--muted)}
.chips{display:flex;flex-wrap:wrap;gap:6px}
.chip{font-size:12px;background:#0e1422;border:1px solid var(--line);border-radius:999px;padding:4px 10px}
.v{padding:1px 10px;border-radius:999px;font-size:14px}
.v.pass{background:#0f3a22;color:#7ef2a8;border:1px solid #14c85a}
.v.fail{background:#3a1010;color:#ff9a9a;border:1px solid #f53c3c}
.reason{background:#0e1422;border:1px solid var(--line);border-radius:8px;padding:9px 12px;margin:10px 0 12px;font-size:13px;line-height:1.6}
.grid4{display:grid;grid-template-columns:1fr 1fr;gap:12px;margin-top:10px}
@media(max-width:900px){.grid4{grid-template-columns:1fr}}
figure{margin:0;background:#0a0e16;border:1px solid var(--line);border-radius:8px;overflow:hidden}
figcaption{font-size:12px;color:var(--muted);padding:7px 9px;border-bottom:1px solid var(--line)}
figure img{display:block;width:100%;height:auto}
code{color:#ffd28a}.note{background:#0e1422;border:1px solid var(--line);border-radius:10px;padding:12px 14px;font-size:13px;line-height:1.7;margin:14px 0}
"""

    html = f"""<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>A1-22 · electronic_v2 测试集：0 容差 flag + VLM judge 人工复核页</title>
<style>{css}</style></head><body><div class="wrap">
<h1>A1-22 · electronic_v2（10 Task / 31 页 / 203 题）规则 0 容差 flag + VLM judge 复审</h1>
<div class="sub">
规则前置：严格 0 容差（miss=extra=0，片数/页序一致，题号配对）→ <b>166/177 自动通过</b>（93.79%），其余 11 题进入复审。
本页 {n_flag} 题 = 规则 flag 队列；judge 模型 deepseek-flash（temp 0，thinking disabled，全程 {calls} 次调用，无重试）。
</div>
<div class="stats">
  <div class="stat"><b>{rule_pass} / {total}</b>规则 0 容差自动通过（{round(rule_pass / total * 100, 2)}%）</div>
  <div class="stat"><b>{n_flag}</b>进入 judge 的 flag（{round(n_flag / total * 100, 2)}%）</div>
  <div class="stat"><b>{n_pass} pass / {n_fail} fail</b>judge 结论</div>
  <div class="stat"><b>{rule_pass + n_pass} / {total}</b>规则+judge 口径通过（{round((rule_pass + n_pass) / total * 100, 2)}%）</div>
    <div class="stat"><b>{calls} calls · {secs:.1f}s</b>{u.get("prompt_tokens", 0)} 入（命中 {hit}）/ {out} 出 tokens；低峰 ≈ ${usd:.5f}</div>
</div>
<div class="note"><b>人工复核：</b>本页为规则 0 容差 flag 队列（11 题）与 deepseek-flash judge 结论。<b>规则口径下片数/页序不一致（结构失败）直接算错</b>：T3-Q1-0、T10-Q6-0 被 judge 判 pass 但结构失败（pred 多/少片段），仍判 fail；其余 5 个结构失败 T2-Q17/Q19、T3-Q2、T10-Q5 同时内容也错。judge 判 fail 的 T8-Q19（右边界截断“1/时”）、T8-Q20（左侧混入上题字）、T10-Q5（混入第6题图文）均成立；T6-Q12（miss 140 是参考框带入上题残行，本题完整）judge pass 合理。注意 judge 文字理由偶有方向读反，以图为准。</div>
<table><thead><tr><th>case</th><th>rule miss / extra</th><th>judge</th><th>category</th><th>conf</th><th>reason</th><th>耗时</th></tr></thead>
<tbody>{''.join(trs)}</tbody></table>
{''.join(cards)}
<div class="sub">生成脚本：scripts/A1-22/build_review_html.py ｜ 数据：data/A1-22/{{flags.json,judge/predictions.json,judge/evidence/}} ｜ 冻结：scripts/A1-22/frozen/judge/</div>
</div></body></html>"""
    (OUT / "judge_review.html").write_text(html, encoding="utf8")
    print("wrote", OUT / "judge_review.html", len(html) // 1024, "KB")


if __name__ == "__main__":
    main()
