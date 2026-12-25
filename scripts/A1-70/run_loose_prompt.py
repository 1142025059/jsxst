"""A1-70: targeted prompt experiment for qwen3.5-ocr overly-tight question boxes (Task1 only)."""
from __future__ import annotations

import base64
import html
import io
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image, ImageFont, ImageDraw

HERE = Path(__file__).resolve().parent
PROJ = HERE.parents[1]
SERVICE = PROJ / "service"
DATA = PROJ / "data" / "A1-70"
OUT = PROJ / "results" / "A1-70"
TASK_ID = 31
PAGES_DIR = SERVICE / "data" / "uploads" / "task_31" / "pages"
PAGE_FILES = [f"file001_p{i:03d}.jpg" for i in range(1, 5)]
INK = 170

sys.path.insert(0, str(SERVICE))
sys.path.insert(0, str(PROJ / "scripts" / "A1-13"))
sys.path.insert(0, str(PROJ / "scripts" / "A1-69"))

from app.config import ensure_runtime_env, DATA_DIR  # noqa: E402
from app.references import get_task_reference  # noqa: E402
from run_direct_question_ocr import _parse_questions  # noqa: E402

ensure_runtime_env()
from qwen_client import chat_images, extract_chat_text  # noqa: E402

MODEL = "qwen3.5-ocr"
MAX_TOKENS = 15000
PROMPT = (
    "请在这张试卷页面中定位每一道独立的试题，返回每道题完整题目的区域边界框。\n"
    "边界框要求：\n"
    "1. 必须完整覆盖该题的所有可见墨迹：题号、题干、所有选项（A/B/C/D 及其右侧内容）、换行续行、公式及上下标、配图及图注、答题括号。\n"
    "2. 判断边界时，请以该题实际最左、最右、最上、最下的墨迹为准；框的四周要稍微留出余量（归一化坐标约 8~15 个单位），宁可略宽，绝不能切掉任何文字或符号。\n"
    "3. 特别注意选择题的右侧选项、换行后的第二行/后续行、公式的上标/下标，以及分段函数、竖式、括号等容易贴边的部分，边界要包住最外侧墨迹。\n"
    "4. 只框当前题目，不要把下一道题（包括下一题题号或选项）框进来；大题标题（如“一、选择题”）不要单独当题目。\n"
    "5. 只输出合法 JSON 对象数组，每题一个独立对象，用逗号分隔，格式为 [{\"question_no\":\"1\",\"bbox_2d\":[x1,y1,x2,y2]}]；不要输出额外说明；question_no 只写题号数字，bbox_2d 为 0-1000 归一化坐标，按题号顺序输出。"
)


def run_page(pi: int, name: str) -> dict:
    p = PAGES_DIR / name
    w, h = Image.open(p).size
    t0 = time.perf_counter()
    content = ""
    try:
        r = chat_images(MODEL, [p], PROMPT, max_tokens=MAX_TOKENS)
        content = extract_chat_text(r)
        data = r.get("data")
        if not isinstance(data, dict):
            data = {}
        if r.get("status") != 200 or data.get("error"):
            raise RuntimeError(f"http_{r.get('status')}: {str(data.get('error') or '')[:200]}")
        finish = (data.get("choices") or [{}])[0].get("finish_reason")
        qs = _parse_questions(content, w, h)
        return {"page": pi, "file": name, "width": w, "height": h, "status": "ok",
                "questions": qs, "raw_text": content, "finish": finish,
                "usage": data.get("usage") or {}, "wall_seconds": round(time.perf_counter() - t0, 2)}
    except Exception as exc:
        return {"page": pi, "file": name, "width": w, "height": h, "status": "error",
                "error": f"{type(exc).__name__}: {exc}", "questions": [], "raw_text": content,
                "wall_seconds": round(time.perf_counter() - t0, 2)}


def _clip(b, W, H):
    x1, y1, x2, y2 = [int(round(float(v))) for v in b]
    return [max(0, min(W, x1)), max(0, min(H, y1)), max(0, min(W, x2)), max(0, min(H, y2))]


def _crop(im: Image.Image, bbox, pad=8):
    W, H = im.size
    x0, y0, x1, y1 = _clip(bbox, W, H)
    out = Image.new("RGB", (max(1, x1 - x0 + 2 * pad), max(1, y1 - y0 + 2 * pad)), "white")
    sx0, sy0, sx1, sy1 = max(0, x0 - pad), max(0, y0 - pad), min(W, x1 + pad), min(H, y1 + pad)
    out.paste(im.crop((sx0, sy0, sx1, sy1)), (sx0 - (x0 - pad), sy0 - (y0 - pad)))
    return out


def _b64(im: Image.Image) -> str:
    buf = io.BytesIO(); im.save(buf, "JPEG", quality=90)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def _norm(v):
    return str(v).strip().rstrip(".．")


def evaluate(doc, ref):
    R = {( _norm(q["number"]), 0): q for q in ref["questions"]}
    P = {}
    for p in doc["pages"]:
        for i, q in enumerate(p.get("questions") or []):
            P[(_norm(q["question_no"]), 0)] = {"page": p["page"], "bbox": q["bbox_px"]}
    imgs, inks = {}, {}
    for p in ref["pages"]:
        pg = int(p["page"]); fp = DATA_DIR / str(p["preview_url"]).replace("/media/", "", 1)
        im = Image.open(fp).convert("RGB"); imgs[pg] = im
        inks[pg] = np.array(im.convert("L")) < INK
    rows = []
    for k in sorted(R, key=lambda x: int(x[0]) if x[0].isdigit() else 9999):
        rq = R[k]; pq = P.get(k); rf = rq["fragments"][0]
        pg = int(rf["page"]); rb = _clip(rf["bbox"], *imgs[pg].size)
        if not pq:
            rows.append({"q": k[0], "page": pg, "passed": False, "miss": 0, "extra": 0,
                         "ref_bbox": rb, "pred_bbox": None, "reason": "漏题"})
            continue
        pb = _clip(pq["bbox"], *imgs[pg].size)
        ink = inks[pg]
        Rbox = np.zeros_like(ink); Rbox[rb[1]:rb[3], rb[0]:rb[2]] = True
        Pbox = np.zeros_like(ink); Pbox[pb[1]:pb[3], pb[0]:pb[2]] = True
        miss = int((ink & Rbox & ~Pbox).sum()); extra = int((ink & Pbox & ~Rbox).sum())
        rows.append({"q": k[0], "page": pg, "passed": miss == 0 and extra == 0,
                     "miss": miss, "extra": extra, "ref_bbox": rb, "pred_bbox": pb,
                     "reason": "" if miss == 0 and extra == 0 else ("右边界偏窄" if pb[2] < rb[2] - 5 else "边界墨迹差异")})
    passed = sum(1 for r in rows if r["passed"])
    return {"rows": rows, "passed": passed, "total": len(rows), "flagged": len(rows) - passed}


def main():
    DATA.mkdir(parents=True, exist_ok=True); OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    pages = []
    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(run_page, i, name) for i, name in enumerate(PAGE_FILES, 1)]
        for f in as_completed(futs):
            pages.append(f.result())
    pages.sort(key=lambda x: x["page"])
    doc = {"experiment": "A1-70", "task_id": TASK_ID, "raw_task": "Task1", "model": MODEL,
           "prompt": PROMPT, "created_at": datetime.now().isoformat(timespec="seconds"),
           "wall_seconds": round(time.perf_counter() - t0, 2), "pages": pages}
    (DATA / "loose_prompt.json").write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf8")
    ref = get_task_reference(TASK_ID) or {}
    ev = evaluate(doc, ref)
    base = json.loads((DATA.parent / "A1-69" / "strict_evaluation.json").read_text(encoding="utf8"))
    base_rows = {str(r["question_no"]): r for r in base["question_results"]}
    for r in ev["rows"]:
        b = base_rows.get(r["q"], {})
        r["base_passed"] = b.get("passed")
        r["base_miss"] = b.get("miss_px", 0)
        r["base_extra"] = b.get("extra_px", 0)

    rows_html = []
    for r in ev["rows"]:
        st = "<span class='pill pass'>通过</span>" if r["passed"] else "<span class='pill fail'>未通过</span>"
        bst = "通过" if r["base_passed"] else "未通过"
        rows_html.append(
            f"<tr class='{'ok' if r['passed'] else 'bad'}'><td>Q{html.escape(r['q'])}</td>"
            f"<td>{bst}</td><td>{r['base_miss']} / {r['base_extra']}</td>"
            f"<td>{st}</td><td>{r['miss']} / {r['extra']}</td>"
            f"<td>{html.escape(r['reason'] or '-')}</td></tr>")

    imgs = {}
    for p in ref["pages"]:
        pg = int(p["page"]); fp = DATA_DIR / str(p["preview_url"]).replace("/media/", "", 1)
        imgs[pg] = Image.open(fp).convert("RGB")
    ev_cards = []
    for r in ev["rows"]:
        if r["passed"] or not r.get("pred_bbox"):
            continue
        im = imgs[r["page"]]
        ev_cards.append(
            f"<section class='ev-card'><div class='ev-head'><b>Q{html.escape(r['q'])}</b>"
            f"<span class='badge'>miss {r['miss']} px · extra {r['extra']} px</span></div>"
            f"<div class='ev-cols'><div><div class='cap'>标准标注裁剪图</div>"
            f"<img src='{_b64(_crop(im, r['ref_bbox']))}' /></div>"
            f"<div><div class='cap'>新提示词 OCR 框裁剪图</div>"
            f"<img src='{_b64(_crop(im, r['pred_bbox']))}' /></div></div></section>")

    base_passed = base["summary"]["passed"]
    html_text = f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>A1-70 · qwen3.5-ocr 提示词防过紧实验（Task1）</title>
<style>
body{{margin:0;background:#f5f7fb;color:#0f172a;font-family:-apple-system,BlinkMacSystemFont,"Segoe UI","Microsoft YaHei",sans-serif}}
.wrap{{max-width:1080px;margin:0 auto;padding:28px 20px 60px}}h1{{font-size:23px;margin:0 0 6px}}h2{{font-size:18px;margin:24px 0 10px}}
.sub{{color:#64748b;line-height:1.65;margin:0 0 14px}}.cards{{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px;margin:14px 0}}
.card{{background:#fff;border:1px solid #e2e8f0;border-radius:12px;padding:12px 14px}}.card .k{{font-size:12px;color:#64748b}}.card .v{{font-size:22px;font-weight:800;margin-top:4px}}
.panel{{background:#fff;border:1px solid #e2e8f0;border-radius:14px;padding:14px;margin:12px 0;overflow-x:auto}}
table{{width:100%;border-collapse:collapse;font-size:13px}}th,td{{border-bottom:1px solid #e2e8f0;padding:7px 8px;text-align:left}}th{{background:#f8fafc;color:#64748b}}
tr.bad td{{background:#fff1f2}}.pill{{display:inline-block;border-radius:999px;padding:1px 8px;font-size:11px;font-weight:700}}
.pill.pass{{background:#dcfce7;color:#166534}}.pill.fail{{background:#fee2e2;color:#991b1b}}
.prompt{{white-space:pre-wrap;background:#f8fafc;border:1px solid #e2e8f0;border-radius:8px;padding:12px;font-size:13px;line-height:1.65}}
.ev-card{{background:#fff;border:1px solid #e2e8f0;border-radius:12px;padding:12px;margin:10px 0}}.ev-head{{display:flex;gap:10px;align-items:center;margin-bottom:8px}}
.badge{{background:#fee2e2;color:#991b1b;border-radius:999px;padding:2px 9px;font-size:11.5px;font-weight:700}}
.ev-cols{{display:grid;grid-template-columns:1fr 1fr;gap:12px}}.cap{{font-size:12px;color:#64748b;margin-bottom:4px}}
.ev-cols img{{max-width:100%;height:auto;border:1px solid #e2e8f0;display:block}}
</style></head><body><div class="wrap">
<h1>A1-70 · qwen3.5-ocr 提示词防过紧实验（Task1）</h1>
<p class="sub">只改提示词（要求按最外侧墨迹留余量、覆盖右侧选项/换行/公式上下标，并强制合法 JSON 数组），其他条件与 A1-69 相同；不做任何后处理，直接用 strict0 评估。</p>
<div class="cards">
  <div class="card"><div class="k">A1-69 旧提示词</div><div class="v">{base_passed} / {ev['total']}</div></div>
  <div class="card"><div class="k">A1-70 新提示词</div><div class="v">{ev['passed']} / {ev['total']}</div></div>
  <div class="card"><div class="k">新提示词未通过</div><div class="v">{ev['flagged']}</div></div>
  <div class="card"><div class="k">新提示词通过率</div><div class="v">{ev['passed']/ev['total']*100:.2f}%</div></div>
</div>
<h2>新提示词</h2><div class="prompt">{html.escape(PROMPT)}</div>
<h2>对比逐题结果</h2>
<div class="panel"><table><thead><tr><th>题号</th><th>A1-69 旧提示</th><th>旧 miss / extra</th><th>A1-70 新提示</th><th>新 miss / extra</th><th>新提示归因</th></tr></thead><tbody>{''.join(rows_html)}</tbody></table></div>
<h2>新提示词仍未通过的题（左：标准标注；右：新 OCR 原始框）</h2>{''.join(ev_cards) or '<p class="sub">全部通过。</p>'}
<p class="sub">生成时间：{html.escape(doc['created_at'])} · 仅 Task1 4 页定向实验，非大规模回归。</p>
</div></body></html>"""
    (OUT / "report.html").write_text(html_text, encoding="utf8")
    print(json.dumps({"summary": {"base_passed": base_passed, "new_passed": ev["passed"], "total": ev["total"],
                                  "flagged": ev["flagged"], "flagged_qs": [r["q"] for r in ev["rows"] if not r["passed"]],
                                  "page_status": [(p["page"], p["status"], len(p["questions"]), p.get("error")) for p in pages]},
                      "report": str(OUT / "report.html")}, ensure_ascii=False))


if __name__ == "__main__":
    main()