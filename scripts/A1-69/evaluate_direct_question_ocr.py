"""A1-69 strict0 evaluation for direct qwen3.5-ocr question boxes on Task1 (no post-processing)."""
from __future__ import annotations

import base64
import html
import io
import json
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
PROJ = HERE.parents[1]
SERVICE = PROJ / "service"
DATA = PROJ / "data" / "A1-69"
OUT = PROJ / "results" / "A1-69"
TASK_ID = 31
INK = 170
sys.path.insert(0, str(SERVICE))
from app.config import DATA_DIR  # noqa: E402
from app.references import get_task_reference  # noqa: E402


def _norm_no(v) -> str:
    return str(v if v is not None else "").strip().rstrip(".．")


def _group(qs, key_name="number"):
    out, cnt = {}, {}
    for q in qs:
        n = _norm_no(q.get(key_name))
        c = cnt.get(n, 0)
        cnt[n] = c + 1
        out[(n, c)] = q
    return out


def _clip(b, W, H):
    x1, y1, x2, y2 = [int(round(float(v))) for v in b]
    return [max(0, min(W, x1)), max(0, min(H, y1)), max(0, min(W, x2)), max(0, min(H, y2))]


def _font(size=20):
    for fp in (r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\simhei.ttf", r"C:\Windows\Fonts\simsun.ttc"):
        try:
            return ImageFont.truetype(fp, size)
        except Exception:
            pass
    return ImageFont.load_default()


def _crop(im: Image.Image, bbox, pad=8):
    W, H = im.size
    x0, y0, x1, y1 = _clip(bbox, W, H)
    cx0, cy0, cx1, cy1 = x0 - pad, y0 - pad, x1 + pad, y1 + pad
    out = Image.new("RGB", (max(1, cx1 - cx0), max(1, cy1 - cy0)), "white")
    sx0, sy0 = max(0, cx0), max(0, cy0)
    sx1, sy1 = min(W, cx1), min(H, cy1)
    if sx1 > sx0 and sy1 > sy0:
        out.paste(im.crop((sx0, sy0, sx1, sy1)), (sx0 - cx0, sy0 - cy0))
    return out


def _pair_crops(ref_img: Image.Image, pred_img: Image.Image, ref_b, pred_b, target_w=760):
    rc = _crop(ref_img, ref_b)
    pc = _crop(pred_img, pred_b)
    gap = 14
    W = max(rc.width, pc.width)
    H = max(rc.height, pc.height)
    out = Image.new("RGB", (W, H * 2 + gap), "#f8fafc")
    out.paste(rc, (0, 0))
    out.paste(pc, (0, H + gap))
    if out.width < target_w:
        k = min(2.0, target_w / max(1, out.width))
        out = out.resize((int(out.width * k), int(out.height * k)), Image.Resampling.LANCZOS)
    return out


def _img_b64(im: Image.Image) -> str:
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=90)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def classify(f) -> str:
    if f["type"] == "missing_pred":
        return "漏题"
    if f["type"] == "extra_pred":
        return "多题"
    reasons = f["reasons"]
    if "fragment_count_mismatch" in reasons or "page_sequence_mismatch" in reasons:
        return "片段数/页序不一致"
    rb = f["ref_bbox"]; pb = f["pred_bbox"]
    parts = []
    if pb[2] < rb[2] - 5:
        parts.append("右边界偏窄")
    if pb[3] < rb[3] - 5:
        parts.append("下边界偏紧")
    if pb[0] > rb[0] + 5:
        parts.append("左边界偏紧")
    if pb[1] > rb[1] + 5:
        parts.append("上边界偏紧")
    if pb[2] > rb[2] + 5 or pb[3] > rb[3] + 5:
        parts.append("边界偏宽")
    if not parts:
        parts.append("边缘少量像素差（抗锯齿/边界取整）")
    return " + ".join(parts)


def main():
    doc = json.loads((DATA / "direct_question_ocr.json").read_text(encoding="utf8"))
    ref = get_task_reference(TASK_ID) or {}
    ref_qs = ref.get("questions") or []
    pred_qs = []
    for p in doc["pages"]:
        for q in p.get("questions") or []:
            pred_qs.append({
                "number": q.get("question_no"),
                "page": p["page"],
                "fragments": [{"page": p["page"], "bbox": q["bbox_px"]}],
            })
    R = _group(ref_qs)
    P = _group(pred_qs)
    imgs = {}
    inks = {}
    for p in ref.get("pages") or []:
        pg = int(p["page"])
        fp = DATA_DIR / str(p.get("preview_url") or "").replace("/media/", "", 1)
        im = Image.open(fp).convert("RGB")
        imgs[pg] = im
        inks[pg] = np.array(im.convert("L")) < INK

    flags = []
    results = []
    for key in list(dict.fromkeys(list(R.keys()) + list(P.keys()))):
        no, occ = key
        rq, pq = R.get(key), P.get(key)
        if rq is not None and pq is None:
            fl = {"question_no": no, "occurrence": occ, "type": "missing_pred",
                  "reasons": ["missing_pred_question"], "miss_px": 0, "extra_px": 0,
                  "ref_bbox": _clip(rq["fragments"][0]["bbox"], *imgs[int(rq["fragments"][0]["page"])].size),
                  "pred_bbox": None}
            flags.append(fl)
            results.append({"question_no": no, "occurrence": occ, "passed": False, **fl,
                            "category": classify(fl)})
            continue
        if rq is None and pq is not None:
            fl = {"question_no": no, "occurrence": occ, "type": "extra_pred",
                  "reasons": ["extra_pred_question"], "miss_px": 0, "extra_px": 0,
                  "ref_bbox": None, "pred_bbox": _clip(pq["fragments"][0]["bbox"], *imgs[int(pq["fragments"][0]["page"])].size)}
            flags.append(fl)
            results.append({"question_no": no, "occurrence": occ, "passed": False, **fl,
                            "category": classify(fl)})
            continue
        rf = rq.get("fragments") or []
        pf = pq.get("fragments") or []
        reasons = []
        if len(rf) != len(pf):
            reasons.append("fragment_count_mismatch")
        if [int(f["page"]) for f in rf] != [int(f["page"]) for f in pf]:
            reasons.append("page_sequence_mismatch")
        frag_details = []
        total_miss = total_extra = 0
        for fi, (a, b) in enumerate(zip(rf, pf)):
            pa, pb = int(a["page"]), int(b["page"])
            if pa != pb:
                frag_details.append({"fi": fi, "note": "cross_page", "page": pa, "pred_page": pb})
                continue
            im = imgs[pa]
            W, H = im.size
            ink = inks[pa]
            rb = _clip(a["bbox"], W, H)
            pb_ = _clip(b["bbox"], W, H)
            Rbox = np.zeros_like(ink); Rbox[rb[1]:rb[3], rb[0]:rb[2]] = True
            Pbox = np.zeros_like(ink); Pbox[pb_[1]:pb_[3], pb_[0]:pb_[2]] = True
            Rm = ink & Rbox
            Pm = ink & Pbox
            miss = int((Rm & ~Pm).sum())
            extra = int((Pm & ~Rbox).sum())
            total_miss += miss; total_extra += extra
            if miss or extra:
                reasons.append("ink_diff")
            frag_details.append({"fi": fi, "page": pa, "ref_bbox": rb, "pred_bbox": pb_,
                                 "miss_px": miss, "extra_px": extra,
                                 "ref_ink_px": int(Rm.sum())})
        if reasons:
            fl = {"question_no": no, "occurrence": occ, "type": "mismatch",
                  "reasons": list(dict.fromkeys(reasons)), "miss_px": total_miss, "extra_px": total_extra,
                  "ref_bbox": frag_details[0].get("ref_bbox") if frag_details else None,
                  "pred_bbox": frag_details[0].get("pred_bbox") if frag_details else None,
                  "fragments": frag_details}
            flags.append(fl)
            results.append({"question_no": no, "occurrence": occ, "passed": False, **fl,
                            "category": classify(fl)})
        else:
            results.append({"question_no": no, "occurrence": occ, "passed": True,
                            "ref_bbox": frag_details[0].get("ref_bbox") if frag_details else None,
                            "pred_bbox": frag_details[0].get("pred_bbox") if frag_details else None,
                            "miss_px": 0, "extra_px": 0})

    results.sort(key=lambda x: int(x["question_no"]) if str(x["question_no"]).isdigit() else 9999)
    flags.sort(key=lambda x: int(x["question_no"]) if str(x["question_no"]).isdigit() else 9999)
    reason_counts = dict(Counter(r for f in flags for r in f["reasons"]))
    passed = sum(1 for r in results if r["passed"])
    summary = {
        "task": "Task1",
        "total_ref_questions": len(R),
        "pred_questions": len(P),
        "passed": passed,
        "flagged": len(R) - passed,
        "missing_pred_questions": sum(1 for f in flags if f["type"] == "missing_pred"),
        "extra_pred_questions": sum(1 for f in flags if f["type"] == "extra_pred"),
        "pass_rate": round(passed / len(R) * 100, 2) if R else 0.0,
        "fully_passed": passed == len(R),
        "flag_count": len(flags),
        "reason_counts": reason_counts,
    }
    out_doc = {
        "experiment": "A1-69",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "rule": "strict0: pair by (number,occurrence); same fragment count/page sequence; miss=extra=0 on preview page ink<170",
        "summary": summary,
        "question_results": results,
        "flags": flags,
    }
    (DATA / "strict_evaluation.json").write_text(json.dumps(out_doc, ensure_ascii=False, indent=2), encoding="utf8")

    # Report HTML (self-contained)
    rows_html = []
    for r in results:
        ref_b = r.get("ref_bbox"); pred_b = r.get("pred_bbox")
        status = "<span class='pill pass'>通过</span>" if r["passed"] else "<span class='pill fail'>未通过</span>"
        rows_html.append(
            f"<tr class='{'ok' if r['passed'] else 'bad'}'>"
            f"<td>Q{html.escape(str(r['question_no']))}</td>"
            f"<td><code>{ref_b}</code></td><td><code>{pred_b}</code></td>"
            f"<td>{status}</td>"
            f"<td>{html.escape(', '.join(r.get('reasons') or []) or '-')}</td>"
            f"<td>{r.get('miss_px', 0)}</td><td>{r.get('extra_px', 0)}</td>"
            f"<td>{html.escape(r.get('category', '')) if not r['passed'] else '-'}</td></tr>"
        )
    flag_rows = []
    for f in flags:
        rb = f.get("ref_bbox"); pb = f.get("pred_bbox")
        flag_rows.append(
            f"<tr><td>Q{html.escape(str(f['question_no']))}</td>"
            f"<td>{html.escape(', '.join(f.get('reasons') or []))}</td>"
            f"<td>{f.get('miss_px', 0)}</td><td>{f.get('extra_px', 0)}</td>"
            f"<td><code>{rb}</code></td><td><code>{pb}</code></td>"
            f"<td>{html.escape(classify(f))}</td></tr>"
        )
    ev_cards = []
    for f in flags:
        if f.get("type") != "mismatch" or not f.get("ref_bbox") or not f.get("pred_bbox"):
            continue
        pg = int((f.get("fragments") or [{}])[0].get("page") or 1)
        im = imgs[pg]
        pair = _pair_crops(im, im, f["ref_bbox"], f["pred_bbox"])
        ev_cards.append(f"""
        <section class="ev-card">
          <div class="ev-head"><b>Q{html.escape(str(f['question_no']))}</b>
            <span class="badge">miss {f['miss_px']} px · extra {f['extra_px']} px</span>
            <span class="muted">{html.escape(classify(f))}</span>
          </div>
          <div class="ev-cols">
            <div class="ev-pane"><div class="ev-cap">标准标注裁剪图</div><img src="{_img_b64(_crop(im, f['ref_bbox']))}" /></div>
            <div class="ev-pane"><div class="ev-cap">OCR 原始框裁剪图</div><img src="{_img_b64(_crop(im, f['pred_bbox']))}" /></div>
          </div>
        </section>""")
    html_text = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>A1-69 · Task1 直接 qwen3.5-ocr 题目框严格评测</title>
<style>
  :root {{ --border:#e2e8f0; --muted:#64748b; --text:#0f172a; --primary:#2c49e0; --danger:#dc2626; --ok:#15803d; }}
  body {{ margin:0; background:#f5f7fb; color:var(--text); font-family:-apple-system,BlinkMacSystemFont,"Segoe UI","Microsoft YaHei",sans-serif; }}
  .wrap {{ max-width:1120px; margin:0 auto; padding:28px 20px 60px; }}
  h1 {{ margin:0 0 6px; font-size:24px; }}
  h2 {{ margin:26px 0 12px; font-size:18px; }}
  .subtitle {{ color:var(--muted); line-height:1.65; margin:0 0 16px; }}
  .cards {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(150px,1fr)); gap:12px; margin:16px 0 20px; }}
  .card {{ background:#fff; border:1px solid var(--border); border-radius:12px; padding:12px 14px; }}
  .card .k {{ font-size:12px; color:var(--muted); }}
  .card .v {{ font-size:22px; font-weight:800; margin-top:4px; }}
  .card.warn .v {{ color:var(--danger); }}
  .panel {{ background:#fff; border:1px solid var(--border); border-radius:14px; padding:14px; margin:12px 0; overflow-x:auto; }}
  table {{ width:100%; border-collapse:collapse; font-size:12.5px; }}
  th,td {{ border-bottom:1px solid var(--border); padding:7px 8px; text-align:left; vertical-align:top; }}
  th {{ background:#f8fafc; color:var(--muted); white-space:nowrap; }}
  tr.bad td {{ background:#fff1f2; }}
  tr.ok td:first-child {{ color:var(--ok); font-weight:700; }}
  code {{ font-family:ui-monospace,SFMono-Regular,Consolas,monospace; font-size:11.5px; }}
  .pill {{ display:inline-block; border-radius:999px; padding:1px 8px; font-size:11px; font-weight:700; }}
  .pill.pass {{ background:#dcfce7; color:#166534; }}
  .pill.fail {{ background:#fee2e2; color:#991b1b; }}
  .ev-card {{ background:#fff; border:1px solid var(--border); border-radius:12px; padding:12px; margin:10px 0; }}
  .ev-head {{ display:flex; gap:10px; align-items:center; flex-wrap:wrap; margin-bottom:8px; }}
  .badge {{ background:#fee2e2; color:#991b1b; border-radius:999px; padding:2px 9px; font-size:11.5px; font-weight:700; }}
  .ev-cols {{ display:grid; grid-template-columns:1fr 1fr; gap:12px; }}
  .ev-pane {{ min-width:0; }}
  .ev-cap {{ font-size:12px; color:var(--muted); margin-bottom:4px; }}
  .ev-pane img {{ max-width:100%; height:auto; border:1px solid var(--border); background:#fff; display:block; }}
  @media (max-width:680px) {{ .ev-cols {{ grid-template-columns:1fr; }} }}
</style></head><body><div class="wrap">
  <h1>A1-69 · Task1 直接 qwen3.5-ocr 题目框严格评测</h1>
  <p class="subtitle">直接使用 <code>qwen3.5-ocr</code> 原始返回的题目框（无后处理）与 Task1 标准标注做 strict0 评测：按题号配对，要求片段数/页序一致，预览页 <code>ink&lt;170</code> 上 miss / extra 均为 0 才通过。</p>
  <div class="cards">
    <div class="card"><div class="k">参考题目</div><div class="v">{summary['total_ref_questions']}</div></div>
    <div class="card"><div class="k">预测题目</div><div class="v">{summary['pred_questions']}</div></div>
    <div class="card"><div class="k">严格通过</div><div class="v">{summary['passed']}</div></div>
    <div class="card warn"><div class="k">未通过</div><div class="v">{summary['flagged']}</div></div>
    <div class="card"><div class="k">通过率</div><div class="v">{summary['pass_rate']}%</div></div>
    <div class="card"><div class="k">漏题 / 多题</div><div class="v">{summary['missing_pred_questions']} / {summary['extra_pred_questions']}</div></div>
  </div>
  <div class="panel"><b>flag 原因计数：</b><code>{html.escape(json.dumps(reason_counts, ensure_ascii=False))}</code>
    <span class="muted">（其余题通过；本次评测没有做任何后处理/框修正）</span></div>
  <h2>逐题结果</h2>
  <div class="panel"><table>
    <thead><tr><th>题号</th><th>标准标注 bbox</th><th>OCR 原始 bbox</th><th>结果</th><th>原因</th><th>miss px</th><th>extra px</th><th>归因</th></tr></thead>
    <tbody>{''.join(rows_html)}</tbody></table></div>
  <h2>未通过明细</h2>
  <div class="panel"><table>
    <thead><tr><th>题号</th><th>规则 flag</th><th>miss px</th><th>extra px</th><th>标准 bbox</th><th>OCR bbox</th><th>归因</th></tr></thead>
    <tbody>{''.join(flag_rows)}</tbody></table></div>
  <h2>逐题证据（左：标准标注裁剪；右：OCR 原始框裁剪）</h2>
  {''.join(ev_cards)}
  <p class="muted" style="margin-top:16px">生成时间：{html.escape(out_doc['created_at'])} · 实验目录：A1-69 · 原始 OCR 数据：data/A1-69/direct_question_ocr.json</p>
</div></body></html>"""
    (OUT / "strict_report.html").write_text(html_text, encoding="utf8")
    print(json.dumps({"summary": summary, "report": str(OUT / "strict_report.html")}, ensure_ascii=False))


if __name__ == "__main__":
    main()