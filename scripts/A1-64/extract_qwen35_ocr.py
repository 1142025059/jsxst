"""A1-57: parallel qwen3.5-ocr line extraction for electronic_v6 (10 Task / 30 pages)."""
import json, re, sys, threading, time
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
SPLIT_COL_MARGIN = 0.15
SPLIT_COL_MIN_GAP_PX = 10
SPLIT_COL_MAX_CUTS = 2
SPLIT_COL_MIN_WIDTH_RATIO = 0.18
SPLIT_MAX_CHUNKS = 6
# Cross-run content-addressed OCR cache directory (module-instance scoped).
# None by default (offline scripts unaffected); the service workflow strategy sets it
# to service/data/ocr_global_cache so identical page images reuse identical OCR boxes.
GLOBAL_CACHE_DIR = None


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


_OCR_SEM = None
_OCR_SEM_LOCK = threading.Lock()


def _ocr_semaphore():
    global _OCR_SEM
    with _OCR_SEM_LOCK:
        if _OCR_SEM is None:
            _OCR_SEM = threading.BoundedSemaphore(max(2, WORKERS * 2))
    return _OCR_SEM


def _ocr_image(p, w, h, prompt):
    with _ocr_semaphore():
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


def _blank_runs(mask):
    runs, start = [], None
    for i, is_blank in enumerate(mask):
        if is_blank and start is None:
            start = i
        elif not is_blank and start is not None:
            runs.append((start, i - 1))
            start = None
    if start is not None:
        runs.append((start, len(mask) - 1))
    return runs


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
    return _find_horizontal_split_y(a)


def _find_horizontal_split_y(a):
    """Full-page horizontal blank-band y near page middle (legacy fallback)."""
    import numpy as np
    h, w = a.shape[:2]
    if h < 1000 or w < 400:
        return None
    if float((a < 180).mean()) < SPLIT_MIN_INK_RATIO:
        return None
    blank = (a < 180).sum(axis=1) == 0
    lo, hi = int(h * SPLIT_CENTRAL_LO), int(h * SPLIT_CENTRAL_HI)
    runs = []
    for s, e in _blank_runs(blank):
        cs, ce = max(s, lo), min(e, hi)
        if ce >= cs and ce - cs + 1 >= SPLIT_MIN_GAP_PX:
            runs.append((cs, ce))
    if not runs:
        return None
    best = min(runs, key=lambda r: abs((r[0] + r[1]) / 2 - h / 2))
    return int(round((best[0] + best[1]) / 2))


def _find_column_bounds(a):
    """Detect 2-3 clean full-height vertical columns by near-blank gutters.

    Returns column x-bounds ``[0, cut1, ..., w]`` or ``None``. A gutter must
    be nearly ink-free over the full page height, so no glyph/figure crosses it.
    """
    import numpy as np
    h, w = a.shape[:2]
    if h < 800 or w < 800:
        return None
    ink = a < 180
    total_ink = int(ink.sum())
    if total_ink <= 0:
        return None
    col_ink = ink.sum(axis=0)
    # Tolerate a few stray scan-noise pixels inside a gutter, but never a stroke.
    tol = max(1, int(round(h * 0.0005)))
    near_blank = col_ink <= tol
    min_gap = max(SPLIT_COL_MIN_GAP_PX, int(round(w * 0.005)))
    lo, hi = int(w * SPLIT_COL_MARGIN), int(w * (1 - SPLIT_COL_MARGIN))
    cand = []
    for s, e in _blank_runs(near_blank):
        cs, ce = max(s, lo), min(e, hi)
        if ce - cs + 1 < min_gap:
            continue
        c = (cs + ce) / 2.0
        left_ink = int(ink[:, :int(c)].sum())
        right_ink = total_ink - left_ink
        # A real gutter separates substantial content on both sides.
        if left_ink < total_ink * 0.1 or right_ink < total_ink * 0.1:
            continue
        cand.append((ce - cs + 1, c))
    if not cand:
        return None
    cand.sort(reverse=True)
    cuts = []
    for _width, c in cand:
        if any(abs(c - x) < w * SPLIT_COL_MIN_WIDTH_RATIO for x in cuts):
            continue
        cuts.append(c)
        if len(cuts) >= SPLIT_COL_MAX_CUTS:
            break
    if not cuts:
        return None
    cuts.sort()
    bounds = [0] + [int(round(c)) for c in cuts] + [w]
    for xa, xb in zip(bounds, bounds[1:]):
        if xb - xa < w * SPLIT_COL_MIN_WIDTH_RATIO:
            return None
        if int(ink[:, xa:xb].sum()) < max(50, total_ink * 0.02):
            return None
    return bounds if len(bounds) >= 3 else None


def _find_strip_split_y(ink, xa, xb):
    """Horizontal blank band inside one column strip, or None."""
    import numpy as np
    h, w = ink.shape
    sub = ink[:, xa:xb]
    tot = int(sub.sum())
    if tot <= 0:
        return None
    row_blank = sub.sum(axis=1) == 0
    lo, hi = int(h * 0.25), int(h * 0.75)
    runs = []
    for s, e in _blank_runs(row_blank):
        cs, ce = max(s, lo), min(e, hi)
        if ce >= cs and ce - cs + 1 >= SPLIT_MIN_GAP_PX:
            runs.append((cs, ce))
    if not runs:
        return None
    ys, _xs = np.where(sub)
    target = float(ys.mean()) if len(ys) else h / 2.0
    target = max(h * 0.3, min(h * 0.7, target))
    best = min(runs, key=lambda r: abs((r[0] + r[1]) / 2 - target))
    y = int(round((best[0] + best[1]) / 2))
    top = int(sub[:y, :].sum())
    bot = tot - top
    if top < tot * 0.15 or bot < tot * 0.15:
        return None
    return y


def _plan_split_chunks(a):
    """Plan OCR chunks along clean column gutters; fall back to horizontal mid cut.

    Vertical column strips keep full page height and natural line width, avoiding
    narrow strip cuts that push the OCR model into per-character fragment output.
    """
    h, w = a.shape[:2]
    if h < 800 or w < 400:
        return None
    if float((a < 180).mean()) < SPLIT_MIN_INK_RATIO:
        return None
    bounds = _find_column_bounds(a)
    if bounds and 2 <= len(bounds) - 1 <= SPLIT_COL_MAX_CUTS + 1:
        chunks = [(xa, 0, xb, h) for xa, xb in zip(bounds, bounds[1:])]
        if 2 <= len(chunks) <= SPLIT_MAX_CHUNKS:
            return chunks
    y = _find_horizontal_split_y(a)
    if y and 0 < y < h:
        return [(0, 0, w, y), (0, y, w, h)]
    return None


# Degenerate OCR chunk detection & inline fragment merge (general geometry only).
DEGEN_MIN_LINES = 25
DEGEN_TINY_RATIO = 0.55
DEGEN_TINY_AREA_RATIO = 0.40
FRAG_MAX_WH_RATIO = 2.05
FRAG_MIN_CHAIN = 5


def _estimate_font(lines):
    """Estimate body text height robustly from long text lines (not narrow char boxes)."""
    import statistics
    tall = []
    for ln in lines:
        x0, y0, x1, y1 = ln["bbox_px"]
        w, h = x1 - x0, y1 - y0
        if h > 1 and w >= 3.0 * h and len(str(ln.get("text") or "").strip()) >= 4:
            tall.append(h)
    if len(tall) >= 8:
        return float(statistics.median(tall))
    hs = [ln["bbox_px"][3] - ln["bbox_px"][1] for ln in lines if ln["bbox_px"][3] - ln["bbox_px"][1] > 1]
    if not hs:
        return 18.0
    return float(statistics.median(hs))


def _merge_inline_fragments(lines, font=None):
    """Merge degenerate per-character narrow OCR fragments into line-run boxes.

    Only narrow boxes (w/h <= FRAG_MAX_WH_RATIO) forming a continuous horizontal
    chain of >= FRAG_MIN_CHAIN boxes with tiny gaps (<= max(20, 1.35*font)) inside
    one y band are merged. Normal text lines and separated labels do not form such
    chains, so options/columns are never merged together. Callers should apply this
    per OCR chunk before shifting to page coordinates to stay inside column bounds.
    """
    if not lines or len(lines) < 8:
        return list(lines), 0
    import statistics  # noqa: F401
    font = float(font or _estimate_font(lines))
    max_gap = max(20.0, 1.35 * font)
    min_chain = FRAG_MIN_CHAIN

    def is_frag(ln):
        x0, y0, x1, y1 = ln["bbox_px"]
        w, h = x1 - x0, y1 - y0
        if w < 3 or h < 3:
            return False
        return (w / h) <= FRAG_MAX_WH_RATIO and h <= max(60.0, 3.5 * font)

    frags = sorted([ln for ln in lines if is_frag(ln)],
                   key=lambda l: ((l["bbox_px"][1] + l["bbox_px"][3]) / 2.0, l["bbox_px"][0]))
    bands = []
    for ln in frags:
        x0, y0, x1, y1 = ln["bbox_px"]
        yc = (y0 + y1) / 2.0
        placed = False
        if bands:
            b = bands[-1]
            v_ov = min(y1, b["y1"]) - max(y0, b["y0"])
            min_h = max(1.0, min(y1 - y0, b["y1"] - b["y0"]))
            if v_ov >= 0.5 * min_h or abs(yc - b["yc"]) <= max(4.0, 0.45 * font):
                b["items"].append(ln)
                b["y0"] = min(i["bbox_px"][1] for i in b["items"])
                b["y1"] = max(i["bbox_px"][3] for i in b["items"])
                b["yc"] = sum((i["bbox_px"][1] + i["bbox_px"][3]) / 2.0 for i in b["items"]) / len(b["items"])
                placed = True
        if not placed:
            bands.append({"y0": y0, "y1": y1, "yc": yc, "items": [ln]})

    merged_boxes, drop_ids, n_groups = [], set(), 0
    for b in bands:
        items = sorted(b["items"], key=lambda l: l["bbox_px"][0])
        cur, prev, chains = [], None, []
        for it in items:
            if prev is None:
                cur = [it]
            else:
                gap = it["bbox_px"][0] - prev["bbox_px"][2]
                if -0.25 * font <= gap <= max_gap:
                    cur.append(it)
                else:
                    if len(cur) >= min_chain:
                        chains.append(cur)
                    cur = [it]
            prev = it
        if len(cur) >= min_chain:
            chains.append(cur)

        for ch in chains:
            ch_sorted = sorted(ch, key=lambda l: (l["bbox_px"][0], l["bbox_px"][1]))
            parts = []
            prev_r = None
            for l in ch_sorted:
                t = str(l.get("text") or "").strip()
                if not t:
                    continue
                if prev_r is not None:
                    gap = l["bbox_px"][0] - prev_r["bbox_px"][2]
                    prev_t = parts[-1] if parts else ""
                    if gap >= 0.35 * font or prev_t.endswith("$") or t.startswith("$"):
                        parts.append(" ")
                parts.append(t)
                prev_r = l
            txt = "".join(parts).strip()
            if not txt:
                continue
            x0 = min(l["bbox_px"][0] for l in ch_sorted)
            y0 = min(l["bbox_px"][1] for l in ch_sorted)
            x1 = max(l["bbox_px"][2] for l in ch_sorted)
            y1 = max(l["bbox_px"][3] for l in ch_sorted)
            for l in ch_sorted:
                drop_ids.add(id(l))
            merged_boxes.append(dict(ch_sorted[0], bbox_px=[round(x0, 1), round(y0, 1), round(x1, 1), round(y1, 1)], text=txt))
            n_groups += 1

    out = [ln for ln in lines if id(ln) not in drop_ids] + merged_boxes
    out.sort(key=lambda ln: (ln["bbox_px"][1], ln["bbox_px"][0]))
    return out, n_groups


def _is_degenerate_chunk(lines):
    """Detect per-character fragment degeneration in one OCR chunk.

    Uses both narrow-tiny box count ratio AND their share of total box area, so
    normal pages containing a few short labels/scores (high count ratio, tiny area)
    are never misclassified as degenerate.
    """
    n = len(lines or [])
    if n < DEGEN_MIN_LINES:
        return False
    tiny, total_area, tiny_area = 0, 0.0, 0.0
    for ln in lines:
        x0, y0, x1, y1 = ln["bbox_px"]
        w, h = max(0.0, x1 - x0), max(0.0, y1 - y0)
        a = w * h
        total_area += a
        t = str(ln.get("text") or "").strip()
        if len(t) <= 2 and h > 0 and (w / h) <= 1.8:
            tiny += 1
            tiny_area += a
    if total_area <= 0:
        return False
    return (tiny / float(n)) >= DEGEN_TINY_RATIO and (tiny_area / total_area) >= DEGEN_TINY_AREA_RATIO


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


def _shift_lines_to_page(lines, ox, oy, full_w, full_h):
    out = []
    for ln in lines:
        x0, y0, x1, y1 = ln["bbox_px"]
        px = [x0 + ox, y0 + oy, x1 + ox, y1 + oy]
        norm = [(x0 + ox) / full_w * 1000.0, (y0 + oy) / full_h * 1000.0,
                (x1 + ox) / full_w * 1000.0, (y1 + oy) / full_h * 1000.0]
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
    """Cut a dense page along clean column gutters (or horizontal band) and OCR in parallel.

    Each chunk runs a local deterministic inline-fragment merge (no cross-gutter merge).
    If a chunk is detected as per-character degenerate and local merge cannot recover it,
    retries the full page once as a runtime self-healing fallback (uses no extra API when
    local merge succeeds).
    """
    import numpy as np
    with Image.open(p) as im:
        rgb = im.convert("RGB")
        gray = np.asarray(im.convert("L"))
    chunks_plan = _plan_split_chunks(gray)
    if not chunks_plan or len(chunks_plan) < 2:
        return None
    tmp_paths = []
    t0 = time.perf_counter()
    stem = Path(p).stem
    try:
        for idx, (x0, y0, x1, y1) in enumerate(chunks_plan):
            chunk = rgb.crop((x0, y0, x1, y1))
            cp = OUT / f"_split_{stem}_{idx}.jpg"
            chunk.save(cp, format="JPEG", quality=95)
            tmp_paths.append((cp, x0, y0, x1 - x0, y1 - y0))

        def job(item):
            cp, ox, oy, cw, ch = item
            raw_lines, r, content, finish, data = _ocr_chunk_with_retries(cp, cw, ch)
            # Drop zero-width / zero-height border artifacts before measuring and merging.
            raw_lines = [ln for ln in raw_lines
                         if (ln["bbox_px"][2] - ln["bbox_px"][0]) >= 3 and (ln["bbox_px"][3] - ln["bbox_px"][1]) >= 3]
            raw_degen = _is_degenerate_chunk(raw_lines)
            merged, n_groups = _merge_inline_fragments(raw_lines)
            still_degen = _is_degenerate_chunk(merged)
            return dict(ox=ox, oy=oy, cw=cw, ch=ch, raw_n=len(raw_lines), lines=merged,
                        merge_groups=n_groups, raw_degen=raw_degen, still_degen=still_degen,
                        r=r, content=content, finish=finish, data=data)

        with ThreadPoolExecutor(max_workers=min(SPLIT_MAX_CHUNKS, len(tmp_paths))) as ex:
            results = list(ex.map(job, tmp_paths))

        # Runtime self-healing: if any chunk stayed degenerate after local merge, retry full page once.
        if any(res["still_degen"] for res in results):
            try:
                full_lines, r, content, finish, data = _ocr_image(p, w, h, PROMPT)
                if full_lines and not _is_degenerate_chunk(full_lines):
                    return dict(
                        engine="qwen3.5-ocr", mode="loc", image=name, width=w, height=h,
                        lines=full_lines, seconds=r["seconds"],
                        wall_seconds=round(time.perf_counter() - t0, 2), finish=finish,
                        usage=data.get("usage"),
                        request=dict(r.get("request_meta") or {}, split_accel=True,
                                     split_mode="full_page_retry_after_degenerate_chunk"),
                        raw_text=content, split=False, recovered_from="degenerate_chunk", calls=len(chunks_plan) + 1,
                    )
            except Exception:
                pass
            # Full-page retry also failed to recover: fall back to normal run_page retry loop.
            return None

        all_lines, usage, chunks = [], {}, []
        raw_parts = []
        for res in sorted(results, key=lambda x: (x["oy"], x["ox"])):
            ox, oy, cw, ch = res["ox"], res["oy"], res["cw"], res["ch"]
            r, content, finish, data = res["r"], res["content"], res["finish"], res["data"]
            shifted = _shift_lines_to_page(res["lines"], ox, oy, w, h)
            all_lines.extend(shifted)
            _add_usage(usage, data.get("usage"))
            chunks.append({
                "x0": ox, "x1": ox + cw, "y0": oy, "y1": oy + ch,
                "lines": len(shifted), "raw_lines": res["raw_n"], "merge_groups": res["merge_groups"],
                "local_merge_repaired": bool(res["raw_degen"] and not res["still_degen"]),
                "seconds": r["seconds"], "finish": finish,
                "usage": data.get("usage"), "raw_text": content,
            })
            raw_parts.append(content)
        all_lines.sort(key=lambda ln: (ln["bbox_px"][1], ln["bbox_px"][0]))
        secs = [float(c["seconds"] or 0.0) for c in chunks]
        is_col_split = len(chunks_plan) >= 2 and all(c[1] == 0 and c[3] == h for c in chunks_plan)
        split_mode = "columns" if is_col_split else "horizontal"
        return dict(
            engine="qwen3.5-ocr", mode="loc", image=name, width=w, height=h,
            lines=all_lines, seconds=round(max(secs) if secs else 0.0, 3),
            wall_seconds=round(time.perf_counter() - t0, 2), finish="stop",
            usage=usage, request={"model": "qwen3.5-ocr", "split_accel": True,
                                  "split_mode": split_mode, "split_chunks": chunks},
            raw_text="\n".join(raw_parts), split=True, calls=len(chunks),
        )
    finally:
        for cp, *_ in tmp_paths:
            try:
                cp.unlink()
            except Exception:
                pass


def _global_ocr_cache_key(p):
    import hashlib
    h = hashlib.sha256()
    h.update(Path(p).read_bytes())
    h.update(b"|qwen3.5-ocr|split=" + (b"1" if SPLIT_ACCEL else b"0"))
    h.update(b"|prompt=" + hashlib.sha256((PROMPT + RETRY_PROMPT).encode("utf8")).hexdigest().encode("ascii"))
    sig = f"{SPLIT_MIN_INK_RATIO},{SPLIT_MIN_GAP_PX},{SPLIT_CENTRAL_LO},{SPLIT_CENTRAL_HI},{SPLIT_COL_MARGIN},{SPLIT_COL_MIN_GAP_PX},{SPLIT_COL_MAX_CUTS},{SPLIT_COL_MIN_WIDTH_RATIO},{SPLIT_MAX_CHUNKS}"
    h.update(b"|split_cfg=" + sig.encode("ascii"))
    return h.hexdigest()


def _global_ocr_cache_path(p):
    if not GLOBAL_CACHE_DIR:
        return None
    return Path(GLOBAL_CACHE_DIR) / f"{_global_ocr_cache_key(p)}.json"


def _peek_global_ocr_cache(p):
    """Read-only precheck for task-level 'all-hit or all-rerun' decision.

    Returns the cached doc only when it has valid lines and a positive original OCR wall time
    to reuse for timing; otherwise returns None (forcing a full-task OCR rerun).
    """
    cf = _global_ocr_cache_path(p)
    if cf is None or not cf.exists():
        return None
    try:
        doc = json.loads(cf.read_text(encoding="utf8"))
        if not doc.get("lines") or doc.get("error"):
            return None
        w_sec = float(doc.get("wall_seconds") or doc.get("seconds") or 0.0)
        if w_sec <= 0:
            return None
        return doc
    except Exception:
        return None


def _global_ocr_cache_read(p, dst):
    """Reuse cached OCR result AND its original OCR timing.

    Never double-count tokens/cost/real API calls from a previous run's response,
    but keep `seconds` and `wall_seconds` so timing statistics reflect a real OCR run.
    """
    doc_src = _peek_global_ocr_cache(p)
    if doc_src is None:
        return None
    try:
        doc = dict(doc_src)
        orig_wall = float(doc.get("wall_seconds") or doc.get("seconds") or 0.0)
        doc["usage"] = {}
        doc["calls"] = 0
        doc["ocr_reused_wall_seconds"] = orig_wall
        doc["ocr_global_cache_hit"] = True
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf8")
        return doc
    except Exception:
        return None


def _global_ocr_cache_write(p, doc, overwrite=False):
    """Write OCR doc to global cache.

    - overwrite=False (default): first-write-wins atomic insert via os.link.
    - overwrite=True (task-level full rerun): atomic replace so all pages of this
      configuration in cache come from the SAME complete OCR run (no mixed generations).
    """
    if not GLOBAL_CACHE_DIR or not isinstance(doc, dict) or doc.get("error") or not doc.get("lines"):
        return False
    import os
    try:
        cf_dir = Path(GLOBAL_CACHE_DIR)
        cf_dir.mkdir(parents=True, exist_ok=True)
        ck = _global_ocr_cache_key(p)
        cf = cf_dir / f"{ck}.json"
        clean_doc = {k: v for k, v in doc.items()
                     if k not in ("ocr_global_cache_hit", "ocr_reused_wall_seconds")}
        tmp = cf_dir / f"{ck}.{os.getpid()}.{threading.get_ident()}.tmp"
        tmp.write_text(json.dumps(clean_doc, ensure_ascii=False, indent=2), encoding="utf8")
        if overwrite:
            for _ in range(4):
                try:
                    os.replace(str(tmp), str(cf))
                    return True
                except PermissionError:
                    time.sleep(0.05)
                except OSError:
                    break
            try:
                tmp.unlink(missing_ok=True)
            except Exception:
                pass
            return False
        if cf.exists():
            tmp.unlink(missing_ok=True)
            return False
        try:
            os.link(str(tmp), str(cf))
            tmp.unlink(missing_ok=True)
            return True
        except FileExistsError:
            tmp.unlink(missing_ok=True)
            return False
        except OSError:
            # Fallback when hard links are unavailable: exclusive create.
            try:
                with open(str(cf), "x", encoding="utf8") as fh:
                    json.dump(clean_doc, fh, ensure_ascii=False, indent=2)
                tmp.unlink(missing_ok=True)
                return True
            except FileExistsError:
                tmp.unlink(missing_ok=True)
                return False
    except Exception:
        return False


def run_page(ti, pi, name, force_rerun=False):
    tag = f"t{ti}_p{pi}"
    dst = OUT / f"{tag}_loc.json"
    p = INPUT / name
    if not force_rerun:
        if dst.exists():
            d = json.loads(dst.read_text(encoding="utf8"))
            if d.get("lines") and not d.get("error"):
                return dict(task=ti, page=pi, tag=tag, cached=True, lines=len(d["lines"]),
                            seconds=d.get("seconds"))
        hit_doc = _global_ocr_cache_read(p, dst)
        if hit_doc is not None:
            return dict(task=ti, page=pi, tag=tag, cached=True, global_cache_hit=True,
                        lines=len(hit_doc["lines"]), finish=hit_doc.get("finish"),
                        seconds=hit_doc.get("seconds"))
    w, h = Image.open(p).size
    t0 = time.perf_counter(); content = ""
    last_err = None
    if SPLIT_ACCEL:
        try:
            split_doc = _try_split_ocr(p, w, h, name)
            if split_doc:
                dst.write_text(json.dumps(split_doc, ensure_ascii=False, indent=2), encoding="utf8")
                _global_ocr_cache_write(p, split_doc, overwrite=force_rerun)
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
            _global_ocr_cache_write(p, doc, overwrite=force_rerun)
            return dict(task=ti, page=pi, tag=tag, lines=len(lines), finish=finish, seconds=r["seconds"])
        except Exception as e:
            last_err = e
    doc = dict(engine="qwen3.5-ocr", mode="loc", image=name, width=w, height=h,
               error=f"{type(last_err).__name__}: {last_err}", wall_seconds=round(time.perf_counter() - t0, 2),
               raw_text=content)
    dst.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf8")
    return dict(task=ti, page=pi, tag=tag, error=doc["error"])


def _run_task_full_rerun(ti, jobs_ti):
    """Full-task OCR rerun: clear any stale per-page outputs and OCR every page live."""
    for _, pi, _ in jobs_ti:
        dst = OUT / f"t{ti}_p{pi}_loc.json"
        try:
            dst.unlink(missing_ok=True)
        except Exception:
            pass
    summary = []
    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        futs = [ex.submit(run_page, ti, pi, name, True) for ti, pi, name in jobs_ti]
        for f in as_completed(futs):
            r = f.result()
            r["cache_mode"] = "full_rerun"
            summary.append(r)
    summary.sort(key=lambda r: (r["task"], r["page"]))
    return summary


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [(ti, pi, name) for ti, imgs in TASKS.items() for pi, name in enumerate(imgs, 1)]
    jobs_by_task = {}
    for ti, pi, name in jobs:
        jobs_by_task.setdefault(ti, []).append((ti, pi, name))

    summary = []
    cache_modes = {}
    for ti in sorted(jobs_by_task):
        jobs_ti = jobs_by_task[ti]
        # Per-task rule: either ALL pages hit the global cache, or ALL pages rerun OCR live.
        prechecked = [GLOBAL_CACHE_DIR is not None and _peek_global_ocr_cache(INPUT / name) is not None
                      for _, _, name in jobs_ti]
        task_rows = None
        if all(prechecked) and jobs_ti:
            task_rows = []
            for t_i, p_i, name in jobs_ti:
                tag = f"t{t_i}_p{p_i}"
                hit_doc = _global_ocr_cache_read(INPUT / name, OUT / f"{tag}_loc.json")
                if hit_doc is None:
                    task_rows = None
                    break
                task_rows.append(dict(task=t_i, page=p_i, tag=tag, cached=True, global_cache_hit=True,
                                      lines=len(hit_doc["lines"]), finish=hit_doc.get("finish"),
                                      seconds=hit_doc.get("seconds"), cache_mode="full_hit"))
            if task_rows is not None:
                task_rows.sort(key=lambda r: (r["task"], r["page"]))
                cache_modes[str(ti)] = "full_hit"
                summary.extend(task_rows)
                print(f"task t{ti}: OCR global cache FULL HIT ({len(task_rows)}/{len(jobs_ti)} pages, "
                      f"0 API calls, original OCR timing reused)", flush=True)
                continue

        # Any miss (or invalid cached timing) -> full-task rerun (never partial hit).
        cache_modes[str(ti)] = "full_rerun"
        rerun_rows = _run_task_full_rerun(ti, jobs_ti)
        summary.extend(rerun_rows)
        for r in rerun_rows:
            print(r["tag"], f"lines={r.get('lines')} finish={r.get('finish')} sec={r.get('seconds')} err={r.get('error')}",
                  flush=True)
        print(f"task t{ti}: OCR FULL RERUN ({len(rerun_rows)} pages rerun live after partial/zero cache hit)", flush=True)

    summary.sort(key=lambda r: (r["task"], r["page"]))
    (OUT / "summary.json").write_text(
        json.dumps(dict(rows=summary, cache_modes=cache_modes), ensure_ascii=False, indent=2), encoding="utf8")
    errs = [r for r in summary if r.get("error")]
    print("OCR DONE", len(summary), "errors", len(errs), flush=True)


if __name__ == "__main__":
    main()
