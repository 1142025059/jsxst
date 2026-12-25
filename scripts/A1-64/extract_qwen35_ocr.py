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
# Optional latency acceleration for dense pages: split at a clean horizontal
# blank band and OCR the two halves in parallel. Off by default; toggled by the
# workflow strategy's `ocr_split_accel` option.
SPLIT_ACCEL = False
SPLIT_MIN_INK_RATIO = 0.025
SPLIT_MIN_GAP_PX = 8
SPLIT_CENTRAL_LO = 0.32
SPLIT_CENTRAL_HI = 0.68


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


def _find_split_y(p):
    """Return a clean horizontal blank-band y near the page middle, or None."""
    try:
        import numpy as np
    except Exception:
        return None
    try:
        from PIL import Image
        a = np.asarray(Image.open(p).convert("L"))
    except Exception:
        return None
    h, w = a.shape[:2]
    if h < 1000 or w < 400:
        return None
    if float((a < 180).mean()) < SPLIT_MIN_INK_RATIO:
        return None
    blank = (a < 180).sum(axis=1) == 0
    lo, hi = int(h * SPLIT_CENTRAL_LO), int(h * SPLIT_CENTRAL_HI)
    runs = []
    start = None
    for y in range(lo, hi):
        if blank[y] and start is None:
            start = y
        elif not blank[y] and start is not None:
            runs.append((start, y - 1))
            start = None
    if start is not None:
        runs.append((start, hi - 1))
    cand = [r for r in runs if r[1] - r[0] + 1 >= SPLIT_MIN_GAP_PX]
    if not cand:
        return None
    best = min(cand, key=lambda r: abs((r[0] + r[1]) / 2 - h / 2))
    return int(round((best[0] + best[1]) / 2))


def _add_usage(dst, src):
    if not isinstance(src, dict):
        return
    for k, v in src.items():
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            dst[k] = dst.get(k, 0) + v
        elif isinstance(v, dict):
            sub = dst.setdefault(k, {})
            if isinstance(sub, dict):
                _add_usage(sub, v)


def _shift_lines_to_page(lines, oy, full_w, full_h):
    out = []
    for ln in lines:
        x0, y0, x1, y1 = ln["bbox_px"]
        px = [x0, y0 + oy, x1, y1 + oy]
        norm = [x0 / full_w * 1000.0, (y0 + oy) / full_h * 1000.0,
                x1 / full_w * 1000.0, (y1 + oy) / full_h * 1000.0]
        out.append(dict(ln, bbox_px=[round(v, 1) for v in px],
                        bbox_norm=[round(v, 3) for v in norm]))
    return out


def _ocr_chunk_with_retries(cp, w, h):
    last_err = None
    content = ""
    for prompt in (PROMPT, RETRY_PROMPT):
        try:
            lines, r, content, finish, data = _ocr_image(cp, w, h, prompt)
            return lines, r, content, finish, data
        except Exception as e:
            last_err = e
    raise last_err


def _try_split_ocr(p, w, h, name):
    """Cut a dense page at a blank band and OCR top/bottom halves in parallel."""
    y = _find_split_y(p)
    if not y or not (0 < y < h):
        return None
    tmp_paths = []
    t0 = time.perf_counter()
    stem = Path(p).stem
    try:
        with Image.open(p) as im:
            rgb = im.convert("RGB")
            halves = [(rgb.crop((0, 0, w, y)), 0, y), (rgb.crop((0, y, w, h)), y, h - y)]
        for idx, (chunk, oy, ch) in enumerate(halves):
            cp = OUT / f"_split_{stem}_{idx}.jpg"
            chunk.save(cp, format="JPEG", quality=95)
            tmp_paths.append((cp, oy, ch))

        def job(item):
            cp, oy, ch = item
            lines, r, content, finish, data = _ocr_chunk_with_retries(cp, w, ch)
            return oy, ch, lines, r, content, finish, data

        with ThreadPoolExecutor(max_workers=2) as ex:
            results = list(ex.map(job, tmp_paths))

        all_lines, usage, chunks = [], {}, []
        raw_parts = []
        for oy, ch, lines, r, content, finish, data in sorted(results, key=lambda x: x[0]):
            shifted = _shift_lines_to_page(lines, oy, w, h)
            all_lines.extend(shifted)
            _add_usage(usage, data.get("usage"))
            chunks.append({
                "y0": oy, "y1": oy + ch, "lines": len(shifted),
                "seconds": r["seconds"], "finish": finish,
                "usage": data.get("usage"), "raw_text": content,
            })
            raw_parts.append(content)
        all_lines.sort(key=lambda ln: (ln["bbox_px"][1], ln["bbox_px"][0]))
        secs = [float(c["seconds"] or 0.0) for c in chunks]
        return dict(
            engine="qwen3.5-ocr", mode="loc", image=name, width=w, height=h,
            lines=all_lines, seconds=round(max(secs) if secs else 0.0, 3),
            wall_seconds=round(time.perf_counter() - t0, 2), finish="stop",
            usage=usage, request={"model": "qwen3.5-ocr", "split_accel": True,
                                  "split_y": y, "chunks": chunks},
            raw_text="\n".join(raw_parts), split=True, calls=len(chunks),
        )
    finally:
        for cp, _, _ in tmp_paths:
            try:
                cp.unlink()
            except Exception:
                pass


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
    if SPLIT_ACCEL:
        try:
            split_doc = _try_split_ocr(p, w, h, name)
            if split_doc:
                dst.write_text(json.dumps(split_doc, ensure_ascii=False, indent=2), encoding="utf8")
                return dict(task=ti, page=pi, tag=tag, lines=len(split_doc["lines"]),
                            finish=split_doc["finish"], seconds=split_doc["seconds"], split=True)
        except Exception:
            # Any split failure falls back to the normal full-page OCR path.
            pass
    for prompt in (PROMPT, RETRY_PROMPT):
        try:
            lines, r, content, finish, data = _ocr_image(p, w, h, prompt)
            doc = dict(engine="qwen3.5-ocr", mode="loc", image=name, width=w, height=h,
                       lines=lines, seconds=r["seconds"], wall_seconds=round(time.perf_counter() - t0, 2),
                       finish=finish, usage=data.get("usage"), request=r["request_meta"],
                       raw_text=content, calls=1)
            dst.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf8")
            return dict(task=ti, page=pi, tag=tag, lines=len(lines), finish=finish, seconds=r["seconds"])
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
