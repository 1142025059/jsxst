"""A1-57: parallel qwen3.5-ocr line extraction for electronic_v6 (10 Task / 30 pages)."""
import json, re, sys, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from PIL import Image
HERE = Path(__file__).resolve().parent
PROJ = HERE.parents[1]
sys.path.insert(0, str(PROJ / "scripts/A1-13"))
from qwen_client import chat_images, extract_chat_text

INPUT = PROJ / "data/A1-61/base/input"
OUT = PROJ / "data/A1-61/base/ocr_qwen35"
TASKS = {int(k): v for k, v in json.loads((PROJ / "data/A1-61/base/tasks.json").read_text(encoding="utf8")).items()}
PROMPT = ("定位所有的文字行，并且返回每个文字行的边界框和文字内容。请只输出 JSON 数组，"
          "格式为 [{\"bbox_2d\":[x1,y1,x2,y2],\"text\":\"...\"}]，其中坐标为 0-1000 归一化坐标，"
          "按阅读顺序排列。")
MAX_TOKENS = 15000
WORKERS = 6


RETRY_PROMPT = (PROMPT + " 注意：每个文字行只输出一次，禁止重复输出同一行；"
                "即使遇到公式也要继续识别完整页，并确保最终 JSON 数组完整闭合。")


def fix_json_escapes(s):
    return re.sub(r'(?<!\\)\\(?!["\\/bfnrtu])', r'\\\\', s)


def _dedupe_lines(lines):
    out, seen = [], set()
    for ln in lines:
        key = (tuple(round(float(v), 3) for v in ln.get("bbox_norm") or []), str(ln.get("text", "")))
        if key in seen:
            continue
        seen.add(key)
        out.append(ln)
    return out


def parse_loc(content, w, h):
    s = content.strip()
    s = re.sub(r"^```(?:json)?\s*", "", s)
    s = re.sub(r"\s*```$", "", s)
    if not s.startswith("["):
        i, j = s.find("["), s.rfind("]")
        s = s[i:j + 1] if i >= 0 and j > i else s
    s = fix_json_escapes(s)
    arr = json.loads(s)
    lines = []
    for it in arr:
        b = it.get("bbox_2d") or it.get("bbox")
        if not (isinstance(b, (list, tuple)) and len(b) == 4):
            continue
        x0, y0, x1, y1 = [float(v) for v in b]
        x0, x1 = sorted((x0, x1)); y0, y1 = sorted((y0, y1))
        lines.append(dict(bbox_px=[round(x0 / 1000 * w, 1), round(y0 / 1000 * h, 1),
                                   round(x1 / 1000 * w, 1), round(y1 / 1000 * h, 1)],
                          bbox_norm=[x0, y0, x1, y1], text=str(it.get("text", "")), angle=None))
    # A degenerating OCR loop can repeat the exact same bbox+text dozens of times.
    counts = {}
    for ln in lines:
        key = (tuple(round(float(v), 3) for v in ln["bbox_norm"]), ln["text"])
        counts[key] = counts.get(key, 0) + 1
    if counts and max(counts.values()) >= 3:
        raise ValueError("degenerate_repeated_lines")
    return _dedupe_lines(lines)


def _ocr_image(p, w, h, prompt):
    r = chat_images("qwen3.5-ocr", [p], prompt, max_tokens=MAX_TOKENS)
    content = extract_chat_text(r)
    data = r.get("data")
    if not isinstance(data, dict):
        data = {}
    if r.get("status") != 200 or data.get("error"):
        raise RuntimeError(f"ocr_http_{r.get('status')}: {str(data.get('error') or '')[:160]}")
    finish = (data.get("choices") or [{}])[0].get("finish_reason")
    lines = parse_loc(content, w, h)
    return lines, r, content, finish, data


def _split_ocr_fallback(p, w, h, tag):
    """If whole-page OCR keeps degenerating, OCR top/bottom halves and merge coordinates."""
    im = Image.open(p).convert("RGB")
    mid = h // 2
    top_path = OUT / f"_split_{tag}_top.jpg"
    bot_path = OUT / f"_split_{tag}_bot.jpg"
    try:
        im.crop((0, 0, w, mid)).save(top_path, quality=92)
        im.crop((0, mid, w, h)).save(bot_path, quality=92)
        top_lines, r1, c1, f1, d1 = _ocr_image(top_path, w, mid, RETRY_PROMPT)
        bot_lines, r2, c2, f2, d2 = _ocr_image(bot_path, w, h - mid, RETRY_PROMPT)
    finally:
        try:
            top_path.unlink(missing_ok=True)
            bot_path.unlink(missing_ok=True)
        except Exception:
            pass
    lines = []
    for ln in top_lines:
        bn = list(ln["bbox_norm"])
        ny0 = bn[1] * mid / h
        ny1 = bn[3] * mid / h
        lines.append(dict(bbox_px=list(ln["bbox_px"]), bbox_norm=[bn[0], round(ny0, 2), bn[2], round(ny1, 2)],
                          text=ln.get("text", ""), angle=None))
    for ln in bot_lines:
        px = list(ln["bbox_px"])
        px[1] = round(px[1] + mid, 1)
        px[3] = round(px[3] + mid, 1)
        bn = list(ln["bbox_norm"])
        ny0 = (bn[1] / 1000 * (h - mid) + mid) / h * 1000
        ny1 = (bn[3] / 1000 * (h - mid) + mid) / h * 1000
        lines.append(dict(bbox_px=px, bbox_norm=[bn[0], round(ny0, 2), bn[2], round(ny1, 2)],
                          text=ln.get("text", ""), angle=None))
    lines = _dedupe_lines(lines)
    usage = {}
    for d in (d1, d2):
        u = d.get("usage") or {}
        for k, v in u.items():
            if isinstance(v, (int, float)):
                usage[k] = usage.get(k, 0) + v
    seconds = round(float(r1.get("seconds") or 0) + float(r2.get("seconds") or 0), 3)
    return (lines, r1, c1, f"{f1},{f2}", {"usage": usage}, seconds, "split_fallback")


def run_page(ti, pi, name):
    tag = f"t{ti}_p{pi}"
    dst = OUT / f"{tag}_loc.json"
    if dst.exists():
        d = json.loads(dst.read_text(encoding="utf8"))
        if d.get("lines") and not d.get("error"):
            return dict(task=ti, page=pi, tag=tag, cached=True, lines=len(d["lines"]))
    p = INPUT / name; w, h = Image.open(p).size
    t0 = time.perf_counter(); content = ""
    last_err = None
    last_finish = None
    for prompt in (PROMPT, RETRY_PROMPT):
        try:
            lines, r, content, finish, data = _ocr_image(p, w, h, prompt)
            doc = dict(engine="qwen3.5-ocr", mode="loc", image=name, width=w, height=h,
                       lines=lines, seconds=r["seconds"], wall_seconds=round(time.perf_counter() - t0, 2),
                       finish=finish, usage=data.get("usage"), request=r["request_meta"],
                       raw_text=content)
            dst.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf8")
            return dict(task=ti, page=pi, tag=tag, lines=len(lines), finish=finish, seconds=r["seconds"])
        except Exception as e:
            last_err = e
    # Whole-page retry still failed (often repetition/truncated JSON): split top/bottom and merge.
    try:
        lines, r, content, finish, data, seconds, mode_note = _split_ocr_fallback(p, w, h, tag)
        doc = dict(engine="qwen3.5-ocr", mode="loc", image=name, width=w, height=h,
                   lines=lines, seconds=seconds, wall_seconds=round(time.perf_counter() - t0, 2),
                   finish=finish, usage=data.get("usage"), request=r["request_meta"],
                   note=mode_note, raw_text=content)
        dst.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf8")
        return dict(task=ti, page=pi, tag=tag, lines=len(lines), finish=finish, seconds=seconds, note=mode_note)
    except Exception as e:
        last_err = e
    doc = dict(engine="qwen3.5-ocr", mode="loc", image=name, width=w, height=h,
               error=f"{type(last_err).__name__}: {last_err}", wall_seconds=round(time.perf_counter() - t0, 2),
               raw_text=content)
    dst.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf8")
    return dict(task=ti, page=pi, tag=tag, error=doc["error"])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [(ti, pi, name) for ti, imgs in TASKS.items() for pi, name in enumerate(imgs, 1)]
    summary = []
    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        futs = [ex.submit(run_page, *j) for j in jobs]
        for f in as_completed(futs):
            r = f.result(); summary.append(r)
            print(r["tag"], "cached" if r.get("cached") else f"lines={r.get('lines')} finish={r.get('finish')} sec={r.get('seconds')} err={r.get('error')}", flush=True)
    summary.sort(key=lambda r: (r["task"], r["page"]))
    (OUT / "summary.json").write_text(json.dumps(dict(rows=summary), ensure_ascii=False, indent=2), encoding="utf8")
    errs = [r for r in summary if r.get("error")]
    print("OCR DONE", len(summary), "errors", len(errs), flush=True)


if __name__ == "__main__":
    main()
