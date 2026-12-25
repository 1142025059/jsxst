"""A1-69: Task1 direct question-level bbox prompt with qwen3.5-ocr (raw, no post-processing)."""
from __future__ import annotations

import base64
import html
import io
import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
PROJ = HERE.parents[1]
SERVICE = PROJ / "service"
DATA = PROJ / "data" / "A1-69"
OUT = PROJ / "results" / "A1-69"
TASK_ID = 31
PAGES_DIR = SERVICE / "data" / "uploads" / "task_31" / "pages"
PAGE_FILES = [f"file001_p{i:03d}.jpg" for i in range(1, 5)]

sys.path.insert(0, str(SERVICE))
sys.path.insert(0, str(PROJ / "scripts" / "A1-13"))

from app.config import ensure_runtime_env  # noqa: E402
from app.references import get_task_reference  # noqa: E402

ensure_runtime_env()
from qwen_client import chat_images, extract_chat_text  # noqa: E402

MODEL = "qwen3.5-ocr"
MAX_TOKENS = 15000
PROMPT = (
    "请在这张试卷页面中定位每一道独立的试题，返回每道题的题目区域边界框。"
    "边界框应覆盖该题完整内容（题号、题干、选项、公式、配图等，包含跨行内容），"
    "不要包含相邻题目，也不要把大题标题（如“一、选择题”）单独当作题目。"
    "请只输出 JSON 数组，格式为 [{\"question_no\":\"1\",\"bbox_2d\":[x1,y1,x2,y2]}]，"
    "question_no 只写题号数字，bbox_2d 为 0-1000 归一化坐标，按题号顺序输出。"
)


def _pair_to_question(idx: int, no, b, w: int, h: int) -> dict:
    x0, y0, x1, y1 = [float(v) for v in b]
    x0, x1 = sorted((min(x0, x1), max(x0, x1)))
    y0, y1 = sorted((min(y0, y1), max(y0, y1)))
    return {
        "seq": idx,
        "question_no": str(no).strip().strip('"').rstrip(".．"),
        "bbox_norm": [round(x0, 2), round(y0, 2), round(x1, 2), round(y1, 2)],
        "bbox_px": [round(x0 / 1000 * w, 1), round(y0 / 1000 * h, 1),
                    round(x1 / 1000 * w, 1), round(y1 / 1000 * h, 1)],
    }


def _parse_questions(content: str, w: int, h: int) -> list[dict]:
    """Parse raw model output without geometric post-processing.

    qwen3.5-ocr sometimes emits a flat array whose repeated `question_no`/`bbox_2d`
    pairs are not wrapped in separate objects; in that case read every returned pair
    in order so all raw boxes can be visualized, and flag the raw-JSON issue.
    """
    s = (content or "").strip()
    s = s.replace("```json", "").replace("```", "").strip()
    i, j = s.find("["), s.rfind("]")
    raw_pairs = []
    for m in re.finditer(r'"question_no"\s*:\s*("?[^",}\]]+"?)', s):
        tail = s[m.end():m.end() + 160]
        bm = re.search(r'"bbox_2d"\s*:\s*\[([^\]]+)\]', tail)
        if not bm:
            continue
        try:
            vals = [float(v) for v in bm.group(1).split(",")]
        except Exception:
            continue
        if len(vals) == 4:
            raw_pairs.append((m.group(1), vals))
    out = []
    parsed_json = None
    if i >= 0 and j > i:
        try:
            parsed_json = json.loads(s[i:j + 1])
        except Exception:
            parsed_json = None
    if isinstance(parsed_json, list) and len(parsed_json) >= len(raw_pairs):
        for idx, it in enumerate(parsed_json):
            if not isinstance(it, dict):
                continue
            b = it.get("bbox_2d") or it.get("bbox")
            if not (isinstance(b, (list, tuple)) and len(b) == 4):
                continue
            no = it.get("question_no") or it.get("number") or it.get("no") or it.get("id") or str(idx + 1)
            out.append(_pair_to_question(idx, no, b, w, h))
        return out
    for idx, (no, b) in enumerate(raw_pairs):
        out.append(_pair_to_question(idx, no, b, w, h))
    if not out:
        raise ValueError("no_json_array")
    return out


def run_page(pi: int, name: str) -> dict:
    p = PAGES_DIR / name
    w, h = Image.open(p).size
    t0 = time.perf_counter()
    try:
        r = chat_images(MODEL, [p], PROMPT, max_tokens=MAX_TOKENS)
        content = extract_chat_text(r)
        data = r.get("data")
        if not isinstance(data, dict):
            data = {}
        if r.get("status") != 200 or data.get("error"):
            raise RuntimeError(f"http_{r.get('status')}: {str(data.get('error') or '')[:200]}")
        finish = (data.get("choices") or [{}])[0].get("finish_reason")
        questions = _parse_questions(content, w, h)
        return {
            "page": pi, "file": name, "width": w, "height": h,
            "status": "ok", "questions": questions,
            "raw_text": content, "finish": finish,
            "usage": data.get("usage") or {}, "seconds": r.get("seconds"),
            "wall_seconds": round(time.perf_counter() - t0, 2),
            "request_meta": r.get("request_meta") or {},
        }
    except Exception as exc:
        return {
            "page": pi, "file": name, "width": w, "height": h,
            "status": "error", "error": f"{type(exc).__name__}: {exc}",
            "questions": [], "raw_text": locals().get("content", ""),
            "wall_seconds": round(time.perf_counter() - t0, 2),
        }


def _font(size: int = 30):
    for fp in (r"C:\Windows\Fonts\msyhbd.ttc", r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\simhei.ttf"):
        try:
            return ImageFont.truetype(fp, size)
        except Exception:
            pass
    return ImageFont.load_default()


def _label(draw, x, y, text, color, W, H, font):
    box = draw.textbbox((0, 0), text, font=font)
    tw, th = box[2] - box[0], box[3] - box[1]
    lx = x - tw - 14
    ly = y
    if lx < 0:
        lx = max(0, min(W - tw - 12, x + 4))
        ly = y - th - 10
        if ly < 0:
            ly = min(H - th - 8, y + 4)
    draw.rectangle([lx, ly, lx + tw + 10, ly + th + 8], fill=color)
    draw.text((lx + 5, ly + 2), text, fill=(255, 255, 255), font=font)


def render_overlay(page: dict, boxes: list[dict] | None = None, color=(220, 38, 38), label_prefix="Q", out_size=None) -> Image.Image:
    im = Image.open(PAGES_DIR / page["file"]).convert("RGB")
    draw = ImageDraw.Draw(im)
    W, H = im.size
    font = _font(max(24, int(W * 0.018)))
    for q in (boxes if boxes is not None else page["questions"]):
        b = q["bbox_px"]
        x0, y0, x1, y1 = b
        draw.rectangle([x0, y0, x1, y1], outline=color, width=5)
        label = f"{label_prefix}{q.get('question_no', '?')}"
        _label(draw, x0 + 4, y0, label, color, W, H, font)
    if out_size:
        im = im.resize(out_size, Image.Resampling.LANCZOS)
    return im


def _img_b64(im: Image.Image) -> str:
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=88)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def build_html(doc: dict, ref: dict) -> str:
    ref_qs = ref.get("questions") or []
    ref_by_page: dict[int, list] = {}
    for q in ref_qs:
        for f in q.get("fragments") or []:
            ref_by_page.setdefault(int(f["page"]), []).append(
                {"question_no": q.get("number"), "bbox_px": f["bbox"]})
    total = sum(len(p.get("questions") or []) for p in doc["pages"])
    ok_pages = sum(1 for p in doc["pages"] if p.get("status") == "ok")
    err_pages = len(doc["pages"]) - ok_pages
    cards = []
    for p in doc["pages"]:
        raw_im = render_overlay(p, color=(220, 38, 38), out_size=(1100, 1556))
        ref_im = render_overlay(p, boxes=ref_by_page.get(p["page"], []), color=(22, 163, 74),
                                label_prefix="Q", out_size=(1100, 1556))
        rows = "".join(
            f"<tr><td>Q{html.escape(str(q['question_no']))}</td>"
            f"<td><code>{q['bbox_norm']}</code></td><td><code>{q['bbox_px']}</code></td></tr>"
            for q in p.get("questions") or []
        )
        err = (f"<div class='err'>解析失败：{html.escape(p.get('error', ''))}</div>"
               if p.get("status") != "ok" else "")
        raw_preview = html.escape((p.get("raw_text") or "").strip())
        q_occ = len(re.findall(r'"question_no"', p.get("raw_text") or ""))
        malformed = (q_occ > 1 and '},{"question_no"' not in (p.get("raw_text") or "")
                     and '}, {"question_no"' not in (p.get("raw_text") or ""))
        raw_note = ("<div class='err' style='background:#fffbeb;border-color:#fde68a;color:#92400e'>"
                    "原始返回不是合法 JSON 对象数组（重复的 question_no/bbox_2d 直接平铺在同一对象里，未用 {} 分隔）；"
                    "本页按原始顺序提取返回的每一对 question_no/bbox_2d 来绘制，未做框合并/筛选。</div>"
                    if malformed else "")
        cards.append(f"""
<section class="page-card">
  <div class="page-head">
    <h3>第 {p['page']} 页 <span class="muted">{html.escape(p['file'])} · {p['width']}×{p['height']}</span></h3>
    <div class="page-meta">原始 OCR 题框 <b>{len(p.get('questions') or [])}</b> 个 · 标准标注本题页 <b>{len(ref_by_page.get(p['page'], []))}</b> 个片段</div>
  </div>
  {err}{raw_note}
  <img class="overlay" src="{_img_b64(raw_im)}" alt="page {p['page']} raw qwen OCR question boxes" />
  <details class="sub-details">
    <summary>查看标准标注对照（绿框，仅用于肉眼比较）</summary>
    <img class="overlay" src="{_img_b64(ref_im)}" alt="page {p['page']} reference boxes" />
  </details>
  <details class="sub-details" open>
    <summary>原始 OCR 返回（无后处理）</summary>
    <table>
      <thead><tr><th>question_no</th><th>bbox_norm (0-1000)</th><th>bbox_px</th></tr></thead>
      <tbody>{rows or '<tr><td colspan="3" class="muted">无有效框</td></tr>'}</tbody>
    </table>
    <pre>{raw_preview}</pre>
  </details>
</section>""")
    return f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>A1-69 · Task1 直接 qwen3.5-ocr 题目框选（原始结果）</title>
<style>
  :root {{ --border:#e2e8f0; --muted:#64748b; --text:#0f172a; --primary:#2c49e0; --danger:#dc2626; }}
  body {{ margin:0; background:#f5f7fb; color:var(--text); font-family:-apple-system,BlinkMacSystemFont,"Segoe UI","Microsoft YaHei",sans-serif; }}
  .wrap {{ max-width:1180px; margin:0 auto; padding:28px 20px 60px; }}
  h1 {{ margin:0 0 6px; font-size:24px; }}
  h2 {{ margin:28px 0 12px; font-size:18px; }}
  h3 {{ margin:0; font-size:17px; }}
  .muted {{ color:var(--muted); font-weight:400; font-size:13px; }}
  .subtitle {{ color:var(--muted); line-height:1.65; margin:0 0 18px; }}
  .cards {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(170px,1fr)); gap:12px; margin:16px 0 20px; }}
  .card {{ background:#fff; border:1px solid var(--border); border-radius:12px; padding:12px 14px; }}
  .card .k {{ font-size:12px; color:var(--muted); }}
  .card .v {{ font-size:22px; font-weight:800; margin-top:4px; }}
  .prompt-box {{ background:#fff; border:1px solid var(--border); border-radius:12px; padding:12px 14px; font-size:13px; line-height:1.6; white-space:pre-wrap; }}
  .page-card {{ background:#fff; border:1px solid var(--border); border-radius:14px; padding:16px; margin:14px 0; }}
  .page-head {{ display:flex; justify-content:space-between; align-items:flex-start; gap:16px; flex-wrap:wrap; margin-bottom:10px; }}
  .page-meta {{ font-size:13px; color:var(--muted); }}
  .overlay {{ width:100%; height:auto; display:block; border:1px solid var(--border); border-radius:8px; margin-top:8px; }}
  .err {{ background:#fef2f2; border:1px solid #fecaca; color:#991b1b; border-radius:8px; padding:8px 10px; margin:6px 0; font-size:13px; }}
  .sub-details {{ margin-top:12px; }}
  .sub-details summary {{ cursor:pointer; color:var(--primary); font-weight:700; font-size:13px; }}
  table {{ width:100%; border-collapse:collapse; margin-top:8px; font-size:12px; }}
  th,td {{ border-bottom:1px solid var(--border); padding:5px 7px; text-align:left; vertical-align:top; }}
  th {{ background:#f8fafc; color:var(--muted); }}
  code {{ font-family:ui-monospace,SFMono-Regular,Consolas,monospace; }}
  pre {{ max-height:360px; overflow:auto; background:#f8fafc; border:1px solid var(--border); border-radius:8px; padding:10px; white-space:pre-wrap; word-break:break-all; font-size:11px; }}
</style></head>
<body><div class="wrap">
  <h1>A1-69 · Task1 直接用 qwen3.5-ocr 输出题目框（原始结果）</h1>
  <p class="subtitle">直接提示 <code>qwen3.5-ocr</code> 输出每道试题的 bbox_2d；报告只展示模型原始返回框选结果，没有候选块、分组、清洗、扩框或任何后处理。</p>
  <div class="cards">
    <div class="card"><div class="k">模型</div><div class="v">{MODEL}</div></div>
    <div class="card"><div class="k">页数 / 成功页</div><div class="v">{len(doc['pages'])} / {ok_pages}</div></div>
    <div class="card"><div class="k">原始题目框总数</div><div class="v">{total}</div></div>
    <div class="card"><div class="k">标准标注题目数</div><div class="v">{len(ref_qs)}</div></div>
    <div class="card"><div class="k">解析失败页</div><div class="v">{err_pages}</div></div>
  </div>
  <h2>使用提示词（原样）</h2>
  <div class="prompt-box">{html.escape(PROMPT)}</div>
  <h2>逐页原始 OCR 框选结果</h2>
  {''.join(cards)}
  <p class="muted">生成时间：{html.escape(doc.get('created_at') or '')} · 说明：红框为 qwen3.5-ocr 直接返回的题目框；标准标注对照仅作视觉参考，不影响原始 OCR 结果。</p>
</div></body></html>"""


def main() -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    if "--rebuild" in sys.argv:
        doc = json.loads((DATA / "direct_question_ocr.json").read_text(encoding="utf8"))
        for p in doc["pages"]:
            if p.get("status") == "ok":
                p["questions"] = _parse_questions(p.get("raw_text") or "", p["width"], p["height"])
    else:
        t0 = time.perf_counter()
        pages = []
        with ThreadPoolExecutor(max_workers=4) as ex:
            futs = [ex.submit(run_page, i, name) for i, name in enumerate(PAGE_FILES, 1)]
            for f in as_completed(futs):
                pages.append(f.result())
        pages.sort(key=lambda x: x["page"])
        doc = {
            "experiment": "A1-69",
            "task_id": TASK_ID,
            "raw_task": "Task1",
            "model": MODEL,
            "prompt": PROMPT,
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "wall_seconds": round(time.perf_counter() - t0, 2),
            "pages": pages,
        }
    (DATA / "direct_question_ocr.json").write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf8")
    ref = get_task_reference(TASK_ID) or {}
    html_text = build_html(doc, ref)
    (OUT / "report.html").write_text(html_text, encoding="utf8")
    print(json.dumps({
        "pages": [(p["page"], p["status"], len(p.get("questions") or []), p.get("error")) for p in doc["pages"]],
        "total_boxes": sum(len(p.get("questions") or []) for p in doc["pages"]),
        "wall_seconds": doc.get("wall_seconds"),
        "report": str(OUT / "report.html"),
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()