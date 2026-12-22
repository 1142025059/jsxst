"""Image-only exam segmentation, v5 (A1-05): general rule enhancements over frozen v4.

Same RapidOCR engine/params/cache protocol as v4. Changes are generic:
 1) cross-column / cross-page number continuity check with tail/top gutter probes;
 2) local 2x OCR probes generalized: intra-column gaps, column-top expected number,
    previous-column tail expected number, top region before first marker;
 3) page margin decoration-line filtering (long vertical strokes near page edges);
 4) connected-component boundary guard (keep superscripts/fractions/piecewise tops
    with the anchor line; never cut through a component);
 5) multi-region questions: fragments list supports arbitrary column/page/top
    continuation, including marker-less pure-continuation columns;
 6) automatic anomaly detection (ANOMALIES) for unresolved gaps, marker-less columns,
    number jumps/resets, cut-on-ink, post-probe recoveries, etc.
No per-paper hard-coded rules; all thresholds are relative to font size / page size.
"""
from pathlib import Path
from hashlib import sha256
from itertools import groupby
from io import BytesIO
from PIL import Image
import numpy as np
import json
import re
import sys

try:
    import cv2
except Exception:  # pragma: no cover - fallback still works without component guard
    cv2 = None

CACHE = Path(__file__).resolve().parent.parents[1] / 'data/A1-05/ocr_cache'
engine = None
ANOMALIES = []
ANOMALY_DEFS = {
    "probe_recovered": ("info", "局部 2x 二次 OCR 补回题号"),
    "probe_unresolved": ("warning", "缺口 2–4 但局部 OCR 未找回缺失题号"),
    "cross_column_missing_resolved": ("info", "跨栏/跨页缺号经尾部/顶部局部 OCR 补回"),
    "cross_column_missing_unresolved": ("warning", "跨栏/跨页缺号未解决"),
    "number_jump_or_reset": ("warning", "题号出现大跳号、回退或重新编号"),
    "no_anchor_with_content": ("warning", "有正文但无题号锚点"),
    "continuation_column": ("info", "无题号栏作为上一题的多区域续片追加"),
    "heading_without_marker": ("warning", "大题标题后有正文但未发现后续题号锚点"),
    "margin_lines_filtered": ("info", "页面边缘长竖线/装饰线已过滤"),
    "cut_on_ink": ("warning", "题边界切分线落在墨迹行上"),
    "component_guard_shift": ("info", "连通域边界保护移动了切分线"),
    "overlap_boundary_resolved": ("info", "重叠边界按横向空白分区：上一题尾片 + 当前题多片"),
}


def _anom(page, column, code, detail, severity=None):
    if severity is None:
        severity = ANOMALY_DEFS.get(code, ("warning", ""))[0]
    ANOMALIES.append(dict(page=int(page), column=int(column), code=code,
                          severity=severity, detail=str(detail)))


def columns(mask):
    h, w = mask.shape
    sparse = mask.sum(axis=0) < 4
    cuts = [0]
    for blank, g in groupby(range(w), key=lambda x: sparse[x]):
        span = list(g)
        if blank and len(span) > w * .009 and span[0] > cuts[-1] + w * .2 and span[-1] < w * .8:
            cuts.append(span[len(span) // 2])
    return list(zip(cuts, cuts[1:] + [w]))


def clean_margin(mask, frac=0.03):
    """Clear long vertical strokes near left/right page edges (decoration/binding lines).
    Generic: only columns within `frac` of page width whose ink extent is tall and dense."""
    h, w = mask.shape
    out = mask.copy()
    m = max(6, int(round(w * frac)))
    idx = list(range(0, min(m, w))) + list(range(max(0, w - m), w))
    seeds = []
    for j in idx:
        ys = np.flatnonzero(out[:, j])
        if len(ys) == 0:
            continue
        extent = int(ys[-1] - ys[0] + 1)
        # long thin strokes near the page edge: allow dotted/broken lines (lower density)
        if extent >= 0.30 * h and len(ys) >= 0.12 * extent:
            seeds.append(j)
    cleared = set()
    # if a long line is found near an edge, clear its narrow local band (anti-aliased/dotted pixels)
    for side in ("left", "right"):
        g = [j for j in seeds if (j < w / 2 if side == "left" else j >= w / 2)]
        if not g:
            continue
        lo = max(0, min(g) - 6)
        hi = min(w - 1, max(g) + 6)
        if side == "left":
            hi = min(hi, m - 1)
        else:
            lo = max(lo, w - m)
        for j in range(lo, hi + 1):
            cleared.add(j)
    if cleared:
        for j in sorted(cleared):
            out[:, j] = False
    return out, sorted(cleared)


def components(mask, min_area=6):
    if cv2 is None:
        return None
    n, labels, stats, _ = cv2.connectedComponentsWithStats(np.ascontiguousarray(mask.astype('uint8')))
    if n <= 1:
        return np.zeros((0, 5), dtype=np.int32)
    c = stats[1:].astype(np.int32)
    keep = c[:, 4] >= min_area
    c = c[keep]
    # [x0, y0, x1, y1, area]
    return np.stack([c[:, 0], c[:, 1], c[:, 0] + c[:, 2], c[:, 1] + c[:, 3], c[:, 4]], axis=1)


def ocr(im):
    global engine
    buf = BytesIO()
    im.save(buf, 'PNG')
    data = buf.getvalue()
    CACHE.mkdir(exist_ok=True, parents=True)
    path = CACHE / (sha256(data).hexdigest() + '.json')
    if not path.exists():
        from rapidocr_onnxruntime import RapidOCR
        if engine is None:
            engine = RapidOCR(intra_op_num_threads=2, inter_op_num_threads=1)
        rows, _ = engine(data)
        path.write_text(json.dumps(rows or [], ensure_ascii=False), encoding='utf8')
    return json.loads(path.read_text(encoding='utf8'))


QWEN_LINES = {}  # page(1-based) -> dict(width,height,lines) from qwen3.5-ocr; replaces main column OCR rows


def _qwen_rows_for_column(doc, l, r):
    w = max(1, r - l)
    rows = []
    for ln in doc.get("lines", []):
        x0, y0, x1, y1 = ln["bbox_px"]
        ov = max(0.0, min(x1, r) - max(x0, l))
        if ov < 0.5 * max(1.0, x1 - x0):
            continue
        bx0, bx1 = max(l, x0), min(r, x1)
        by0, by1 = max(0.0, y0), min(float(doc.get("height", 10**9)), y1)
        if bx1 - bx0 < 2 or by1 - by0 < 2:
            continue
        quad = [[bx0 - l, by0], [bx1 - l, by0], [bx1 - l, by1], [bx0 - l, by1]]
        rows.append([quad, str(ln.get("text", "")), 1.0])
    rows.sort(key=lambda z: (z[0][0][1], z[0][0][0]))
    return rows


def layout(im, page=0):
    mask0 = np.array(im.convert('L')) < 170
    mask, cleared = clean_margin(mask0)
    if cleared:
        _anom(page, 0, "margin_lines_filtered",
              f"cleared {len(cleared)} edge columns near page margins (x={cleared[0]}..{cleared[-1]})")
    q = QWEN_LINES.get(page)
    for l, r in columns(mask):
        if q is not None:
            yield l, r, mask[:, l:r], _qwen_rows_for_column(q, l, r)
        else:
            col = im.crop((l, 0, r, im.height))
            yield l, r, mask[:, l:r], ocr(col)


def runs(bits):
    for yes, ii in groupby(range(len(bits)), key=lambda i: bool(bits[i])):
        if yes:
            seq = list(ii)
            yield seq[0], seq[-1] + 1


def parse_marker_text(s):
    s = re.sub(r'\s+', '', s)
    m = re.match(r'^([一二三四五六七八九十]+)[、.．](.*)$', s)
    if m:
        return 'cn', m.group(1), m.group(2)
    m = re.match(r'^(\d{1,2})(?:[、．]|\.(?!\d))(.*)$', s)
    if m:
        return 'ar', m.group(1), m.group(2)
    return None


CN_DIGIT = {'一': 1, '二': 2, '三': 3, '四': 4, '五': 5, '六': 6, '七': 7, '八': 8, '九': 9}


def cn_to_int(s):
    if s == '十':
        return 10
    if '十' in s:
        a, b = s.split('十', 1)
        tens = CN_DIGIT.get(a, 1) if a else 1
        ones = CN_DIGIT.get(b, 0) if b else 0
        if (a and a not in CN_DIGIT) or (b and b not in CN_DIGIT):
            return None
        return tens * 10 + ones
    if len(s) == 1 and s in CN_DIGIT:
        return CN_DIGIT[s]
    return None


def num_val(x):
    try:
        return int(str(x))
    except (TypeError, ValueError):
        return None


def font_size(rows):
    sizes = [abs(b[3][1] - b[0][1]) for b, t, c in rows if len(t.strip()) > 2]
    return int(np.median(sizes)) if sizes else 0


def pixel_footer(mask, font):
    h, w = mask.shape
    if not font:
        return h
    has_ink = mask.any(axis=1)
    clusters, start, last = [], None, None
    for y, v in enumerate(has_ink):
        if v:
            if start is None:
                start = y
            last = y
        elif start is not None and y - last >= 2:
            clusters.append((start, last))
            start = None
    if start is not None:
        clusters.append((start, last))
    if not clusters:
        return h
    a, b = clusters[-1]
    gap = a - clusters[-2][1] if len(clusters) >= 2 else a
    xs = np.nonzero(mask[a:b + 1].any(axis=0))[0]
    wfrac = (xs.max() - xs.min() + 1) / w if len(xs) else 0
    hh = b - a + 1
    if a >= .82 * h and hh <= 1.15 * font and (wfrac <= .45 or gap >= 1.5 * font):
        return a
    return h


def _patch_ocr(mask, top, end, left, right, font):
    h, w = mask.shape
    a = max(0, top - font // 2)
    b = min(h, end + font // 2)
    x0 = max(0, left)
    x1 = min(w, right)
    sub = mask[a:b, x0:x1]
    if not sub.size:
        return [], a, x0
    roi = Image.fromarray((~sub).astype('uint8') * 255).convert('RGB')
    lines = ocr(roi.resize((roi.width * 2, roi.height * 2)))
    return lines, a, x0


def _accept_marker(lines, expected, font):
    """Accept a local-scan line if OCR text starts with expected Arabic marker."""
    for b, t, c in lines:
        if c < 0.78 or b[0][0] > 2 * font:
            continue
        s = re.sub(r'\s+', '', t.strip())
        hit = re.match(r'^(\d{1,2})(?:[.．、]|$)', s)
        if hit and int(hit[1]) == int(expected):
            return True
    return False


def _gap_probe(mask, numbered, font):
    """Intra-column gaps between adjacent recognized markers (same as v4)."""
    h, w = mask.shape
    markers = []
    for (y, q, x), (ny, nq, nx) in zip(numbered, numbered[1:]):
        if not 1 < int(nq) - int(q) <= 4:
            continue
        left = max(0, min(x, nx) - font // 4)
        strip = mask[:, left:max(x, nx) + int(.85 * font)]
        got_all = True
        found_any = []
        for top, end in runs(strip.any(axis=1)):
            if top < y + font or top >= ny - font // 2 or not .35 * font < end - top < 1.45 * font:
                continue
            lines, a, x0 = _patch_ocr(mask, top, end, left, min(w, left + font * 11), font)
            for b, t, c in lines:
                if b[0][0] > font or c < 0.8:
                    continue
                hit = re.match(r'^(\d{1,2})(?:[.．、]|$)', t.strip())
                if hit and int(q) < int(hit[1]) < int(nq) and not any(v == hit[1] and y < z < ny for z, v, _ in markers):
                    markers.append((top, hit[1], left))
                    found_any.append(hit[1])
                    break
        if len(found_any) < int(nq) - int(q) - 1:
            got_all = False
        if not got_all and found_any:
            pass
    return markers


def anchors(mask, rows, page=0, col=0):
    h, w = mask.shape
    font = font_size(rows)
    footer_ocr = h
    for quad, text, _ in rows:
        x, y = map(int, quad[0])
        s = text.strip()
        if y > .82 * h and ('页' in s and '第' in s or (re.fullmatch(r'\d{1,4}', s) and .36 * w < x < .65 * w and y > .94 * h)):
            footer_ocr = min(footer_ocr, y)
    footer = min(footer_ocr, pixel_footer(mask, font))
    if font == 0:
        return [], footer, font

    ar, cn = [], []
    for b, t, c in rows:
        x, y = map(int, b[0])
        if x > .40 * w:
            continue
        p = parse_marker_text(t)
        if not p:
            continue
        kind, val, rest = p
        item = dict(y=y, x=x, num=val, text=t.strip(), rest=rest)
        (ar if kind == 'ar' else cn).append(item)

    kept = []
    if ar:
        xs = sorted(c['x'] for c in ar)
        tol = max(1.15 * font, 14)
        best = []
        for x in xs:
            cl = [v for v in xs if abs(v - x) <= tol]
            if len(cl) > len(best):
                best = cl
        center = float(np.median(best))
        kept = sorted([c for c in ar if abs(c['x'] - center) <= tol], key=lambda c: c['y'])

    numbered = []
    last = None
    for c in kept:
        v = int(c['num'])
        if last is None or v == last + 1 or 1 < v - last <= 4:
            numbered.append((c['y'], c['num'], c['x']))
            last = v

    if numbered:
        extra = _gap_probe(mask, numbered, font)
        if extra:
            _anom(page, col, "probe_recovered",
                  f"intra-column gap probe recovered {[x[1] for x in extra]} between {[n[1] for n in numbered]}")
            gaps_expect = sum(max(0, int(nq) - int(q) - 1) for (_, q, _), (_, nq, _) in zip(numbered, numbered[1:]) if 1 < int(nq) - int(q) <= 4)
            if len(extra) < gaps_expect:
                _anom(page, col, "probe_unresolved",
                      f"intra-column gap expects {gaps_expect} missing markers, recovered {len(extra)}")
        barriers = [(c['y'], None, c['x']) for c in cn]
        markers_raw = sorted(numbered + [(y, q, x) for y, q, x in extra] + barriers, key=lambda z: z[0])
        return markers_raw, footer, font

    if len(cn) >= 2:
        seq = []
        for c in sorted(cn, key=lambda c: c['y']):
            v = cn_to_int(c['num'])
            if v is None or not c['rest']:
                continue
            if not seq:
                if v == 1:
                    seq.append((c, v))
            elif v == seq[-1][1] + 1:
                seq.append((c, v))
        if len(seq) >= 2:
            is_jiashe = any('加试' in str(t) for _, t, _ in rows)
            out = []
            for c, v in seq:
                num = f'加试{v}' if is_jiashe else c['num']
                out.append((c['y'], num, c['x']))
            return out, footer, font

    return [], footer, font


def probe_top_column(mask, rows, expected, font, page=0, col=0, top_limit=0):
    """Expected-number guided search at top-left gutter (generalized from v4)."""
    if not font or expected is None:
        return None
    h, w = mask.shape
    has_ink = mask.any(axis=1)
    clusters = []
    for top, end in runs(has_ink):
        if top < top_limit:
            continue
        if end - top >= max(4, font // 4):
            clusters.append((top, end))
        if len(clusters) >= 3:
            break
    if not clusters:
        return None
    for top, end in clusters[:2]:
        end2 = min(end, top + int(2.2 * font))
        xs = np.nonzero(mask[top:end2].any(axis=0))[0]
        if not len(xs):
            continue
        left = max(0, int(xs.min()) - font // 4)
        right = min(w, left + font * 11)
        lines, a, x0 = _patch_ocr(mask, top, end2, left, right, font)
        for b, t, c in lines:
            if c < 0.78:
                continue
            if b[0][0] > 2 * font:
                continue
            hit = parse_marker_text(t.strip())
            if hit and hit[0] == 'ar' and int(hit[1]) == int(expected):
                return (top, str(expected), left)
    return None


def probe_gutter_region(mask, rows, top_limit, bot_limit, expected, font, xs, page=0, col=0, max_runs=6):
    """Search a vertical gutter strip between top_limit..bot_limit for an expected marker via 2x OCR.
    xs: list of known marker x positions to estimate gutter, or None."""
    if not font or expected is None:
        return None
    h, w = mask.shape
    top_limit = max(0, int(top_limit))
    bot_limit = min(h, int(bot_limit))
    if bot_limit - top_limit < max(4, font // 2):
        return None
    if xs:
        left = max(0, min(xs) - font // 4)
        right = min(w, max(xs) + int(.85 * font))
    else:
        # fallback: use leftmost OCR rows in region
        cand = []
        for b, t, c in rows:
            x, y = map(int, b[0])
            if top_limit <= y <= bot_limit and x <= .4 * w:
                cand.append(x)
        if not cand:
            return None
        left = max(0, min(cand) - font // 4)
        right = min(w, max(cand) + int(.85 * font))
    strip = mask[:, left:right]
    tried = 0
    for top, end in runs(strip.any(axis=1)):
        if top < top_limit or end > bot_limit + font:
            continue
        if not .35 * font < end - top < 1.45 * font:
            continue
        tried += 1
        if tried > max_runs:
            break
        lines, a, x0 = _patch_ocr(mask, top, end, left, min(w, left + font * 11), font)
        if _accept_marker(lines, expected, font):
            return (top, str(expected), left)
    return None


def boundary(mask, y, font, comps=None, page=0, col=0):
    """Boundary above anchor y: blank-gap/min-ink candidate + conservative CC guard.
    Guard only protects components that overlap the anchor line itself or small
    superscript/fraction fragments sitting immediately above the anchor top."""
    if y >= len(mask):
        return y
    a = max(0, y - 2 * font)
    b = min(len(mask), y + int(.3 * font))
    ink = mask[a:b].sum(axis=1)
    gaps = [(a + i, a + j) for i, j in runs(ink == 0) if j - i >= 2]
    if gaps:
        start, end = gaps[-1]
        cut = (start + end) // 2
    else:
        floor = max(0, y - font // 2)
        cut = floor + int(mask[floor:b].sum(axis=1).argmin())
    prelim = cut

    if comps is None or not font or len(comps) == 0:
        return cut

    # components that actually overlap the anchor text row (top y .. y+1.3f)
    near = comps[(comps[:, 1] <= y + int(1.30 * font)) & (comps[:, 3] >= y)]
    # small superscript / fraction fragments sitting just above anchor top
    sup_h = int(0.55 * font)
    sup = comps[(comps[:, 3] < y) & (comps[:, 3] >= y - int(0.18 * font)) &
                ((comps[:, 3] - comps[:, 1]) <= sup_h)]
    sel = np.concatenate([near, sup], axis=0) if (len(near) or len(sup)) else np.zeros((0, 5), dtype=np.int32)
    if len(sel):
        line_top = max(int(sel[:, 1].min()), y - int(1.20 * font))
        if line_top < prelim:
            # only move the cut if there is a clean blank gap above the protected top
            a2 = max(0, line_top - 2 * font)
            b2 = max(a2 + 1, min(len(mask), line_top + 1))
            ink2 = mask[a2:b2].sum(axis=1)
            gaps2 = [(a2 + i, a2 + j) for i, j in runs(ink2 == 0) if j - i >= 2]
            if gaps2:
                g0, g1 = gaps2[-1]
                new_cut = (g0 + g1) // 2
                if new_cut < cut:
                    _anom(page, col, "component_guard_shift",
                          f"anchor y={y}: protected line top {line_top}, cut {cut} -> {new_cut}")
                    cut = new_cut
            elif line_top > 0 and not mask[line_top - 1].any():
                _anom(page, col, "component_guard_shift",
                      f"anchor y={y}: protected line top {line_top}, cut {cut} -> {line_top - 1}")
                cut = line_top - 1

    # never let the cut pass through a component of the current anchor line
    cur = comps[(comps[:, 1] < cut) & (comps[:, 3] > cut) & (comps[:, 3] >= y)]
    if len(cur):
        t = int(cur[:, 1].min())
        cut = max(0, min(cut, t - 1))

    if cut < len(mask) and mask[cut].any():
        _anom(page, col, "cut_on_ink", f"cut row y={cut} still has ink (anchor y={y})")
    return max(0, cut)

def _col_has_content(c):
    return bool(c["rows"]) and c["footer"] > 2 * max(4, c["font"])


def _numeric_markers(markers):
    return [(i, m) for i, m in enumerate(markers) if m[1] is not None and str(m[1]).isdigit()]


def _insert_marker(c, marker):
    c["markers"] = sorted(c["markers"] + [marker], key=lambda z: z[0])


def _resolve_overlaps(records, mask, l, r, page, colno, font):
    """Same-column vertical overlap between two questions: allow overlapping rectangles.
    In the band [boundary, current_anchor) find connected components; cluster them by
    x whitespace gaps. A prev-question overflow cluster (enough ink, ends near the anchor)
    and a current-question top cluster (extends into current body, enough ink), separated
    horizontally, are split: prev gets a clipped tail fragment below the boundary; current
    is rebuilt into x-separated fragments."""
    if cv2 is None or len(records) < 2:
        return
    H, W = mask.shape
    for k in range(len(records) - 1):
        pr, cr = records[k], records[k + 1]
        if pr["num"] in (None, "continue") or cr["num"] in (None, "continue"):
            continue
        bc = int(cr["top"])
        ay = cr["anchor_y"]
        if ay is None or bc >= ay - 4:
            continue
        n, labels, stats, _ = cv2.connectedComponentsWithStats(np.ascontiguousarray(mask.astype("uint8")))
        if n <= 1:
            continue
        st = stats.astype(np.int32)
        idx = np.arange(1, n)
        x0 = st[idx, 0]; y0 = st[idx, 1]; ww = st[idx, 2]; hh = st[idx, 3]; area = st[idx, 4]
        x1 = x0 + ww; y1 = y0 + hh
        band = (y0 < ay - int(0.20 * font)) & (y1 > bc) & (area >= 6)
        if not band.any():
            continue
        bidx = np.where(band)[0]
        # cluster band components by x intervals
        order = bidx[np.argsort(x0[bidx])]
        xgap = max(12, int(2.50 * font))
        clusters = []
        for i in order:
            if clusters and int(x0[i]) <= clusters[-1]["x1"] + xgap:
                cl = clusters[-1]
                cl["x1"] = max(cl["x1"], int(x1[i]))
                cl["y1max"] = max(cl["y1max"], int(y1[i]))
                cl["y0min"] = min(cl["y0min"], int(y0[i]))
                cl["area"] = cl["area"] + int(area[i])
                cl["ids"].append(i)
            else:
                clusters.append(dict(x0=int(x0[i]), x1=int(x1[i]), y1max=int(y1[i]),
                                     y0min=int(y0[i]), area=int(area[i]), ids=[i]))
        # merge clusters whose expanded intervals overlap again
        clusters.sort(key=lambda z: z["x0"])
        merged = True
        while merged and len(clusters) > 1:
            merged = False
            out = []
            for cl in clusters:
                if out and cl["x0"] <= out[-1]["x1"] + xgap:
                    last = out[-1]
                    last["x1"] = max(last["x1"], cl["x1"])
                    last["y1max"] = max(last["y1max"], cl["y1max"])
                    last["y0min"] = min(last["y0min"], cl["y0min"])
                    last["area"] += cl["area"]
                    last["ids"].extend(cl["ids"])
                    merged = True
                else:
                    out.append(cl)
            clusters = out
        if len(clusters) < 2:
            continue
        # candidate prev overflow: doesn't extend deep into current body; meaningful ink
        prev_cands = [cl for cl in clusters
                      if cl["y1max"] <= ay + int(0.50 * font) and cl["area"] >= int(0.75 * font * font)]
        # candidate current top: extends into body; meaningful ink
        cur_cands = [cl for cl in clusters
                     if cl["y1max"] > ay + int(1.00 * font) and cl["area"] >= int(1.00 * font * font)]
        pair = None
        for pcl in prev_cands:
            for ccl in cur_cands:
                if pcl is ccl:
                    continue
                if pcl["x1"] + xgap <= ccl["x0"] or ccl["x1"] + xgap <= pcl["x0"]:
                    pair = (pcl, ccl)
                    break
            if pair:
                break
        if not pair:
            continue
        pcl, ccl = pair
        prev_ids = idx[pcl["ids"]]
        # previous question tail clipped at the boundary row
        tx0, tx1 = pcl["x0"], pcl["x1"]
        ty1 = pcl["y1max"]
        tail = [max(l, l + tx0 - 4), max(bc, 0), min(r, l + tx1 + 5), min(H, ty1 + 4)]
        if tail[2] <= tail[0] or tail[3] <= tail[1]:
            continue
        # rebuild current question from its segment with previous-overflow components erased
        mask_clean = mask.copy()
        mask_clean[np.isin(labels, prev_ids)] = False
        top, bot = int(cr["top"]), int(cr["bot"])
        sub = mask_clean[top:bot]
        if not sub.any():
            continue
        n2, lab2, st2, _ = cv2.connectedComponentsWithStats(np.ascontiguousarray(sub.astype("uint8")))
        comps = []
        for i in range(1, n2):
            xx, yy, w2, h2, aa = [int(v) for v in st2[i]]
            if aa < 6:
                continue
            comps.append((xx, xx + w2, yy, yy + h2))
        if not comps:
            continue
        comps.sort(key=lambda z: z[0])
        gap = max(10, int(0.90 * font))
        frs = []
        for a0, a1, b0, b1 in comps:
            placed = False
            for cl in frs:
                if a0 <= cl["x1"] + gap and a1 >= cl["x0"] - gap:
                    cl["x0"] = min(cl["x0"], a0); cl["x1"] = max(cl["x1"], a1)
                    cl["y0"] = min(cl["y0"], b0); cl["y1"] = max(cl["y1"], b1)
                    placed = True
                    break
            if not placed:
                frs.append(dict(x0=a0, x1=a1, y0=b0, y1=b1))
        merged = True
        while merged and len(frs) > 1:
            merged = False
            frs.sort(key=lambda z: z["x0"])
            out = []
            for cl in frs:
                if out and cl["x0"] <= out[-1]["x1"] + gap:
                    last = out[-1]
                    last["x0"] = min(last["x0"], cl["x0"]); last["x1"] = max(last["x1"], cl["x1"])
                    last["y0"] = min(last["y0"], cl["y0"]); last["y1"] = max(last["y1"], cl["y1"])
                    merged = True
                else:
                    out.append(cl)
            frs = out
        frags = []
        for cl in sorted(frs, key=lambda z: z["x0"]):
            box = [max(l, l + int(cl["x0"]) - 4), max(top, top + int(cl["y0"]) - 3),
                   min(r, l + int(cl["x1"]) + 5), min(bot, top + int(cl["y1"]) + 4)]
            if box[2] > box[0] and box[3] > box[1]:
                frags.append(dict(page=page, column=colno, bbox=box))
        if not frags:
            continue
        pr["q"]["fragments"].append(dict(page=page, column=colno, bbox=tail))
        cr["q"]["fragments"][cr["frag_index"]:cr["frag_index"] + 1] = frags
        _anom(page, colno, "overlap_boundary_resolved",
              f"boundary y={bc} before anchor y={ay}: Q{pr['q']['number']} tail {tail}; "
              f"Q{cr['q']['number']} rebuilt into {len(frags)} x-cluster fragments "
              f"(prev x{tx0}-{tx1}, cur-top x{ccl['x0']}-{ccl['x1']})")

def split_with_anomalies(paths):
    """Returns (questions, anomalies). Reads images only; no external annotation."""
    global ANOMALIES
    ANOMALIES = []
    # ---------- pass 1: per column OCR + anchors + components ----------
    cols = []
    for page, path in enumerate(paths, 1):
        with Image.open(path) as im:
            for colno, (l, r, mask, rows) in enumerate(layout(im, page=page), 1):
                markers, footer, font = anchors(mask, rows, page=page, col=colno)
                comps = components(mask)
                cols.append(dict(page=page, col=colno, l=l, r=r, mask=mask, rows=rows,
                                 markers=list(markers), footer=footer, font=font, comps=comps))

    # ---------- pass 2: cross-column / cross-page number continuity ----------
    prev_num = None
    prev_col = None  # last column that had a numeric marker (may still be previous when current has none)
    for idx, c in enumerate(cols):
        nums = _numeric_markers(c["markers"])
        non_numeric_markers = [m for m in c["markers"] if m[1] is not None and not str(m[1]).isdigit()]
        font = c["font"]
        if not nums and non_numeric_markers:
            # e.g. Chinese-numbered page after promotion: no Arabic continuity semantics
            continue
        if not c["markers"]:
            if not _col_has_content(c):
                continue
            # marker-less column: try expected top probe first
            expected = (prev_num + 1) if prev_num is not None else 1
            top_marker = None
            if font:
                top_marker = probe_top_column(c["mask"], c["rows"], expected, font,
                                              page=c["page"], col=c["col"])
            if top_marker:
                _insert_marker(c, top_marker)
                _anom(c["page"], c["col"], "probe_recovered",
                      f"marker-less column top probe recovered {top_marker[1]}")
                nums = _numeric_markers(c["markers"])
            else:
                _anom(c["page"], c["col"], "no_anchor_with_content",
                      f"column has {len(c['rows'])} OCR rows but no marker; will treat entire column as continuation of previous question")
                # does not change prev_num; continuation handled in pass 3
                continue
        if not nums:
            continue
        first_i, first_m = nums[0]
        first_num = int(first_m[1])
        first_y, first_x = int(first_m[0]), int(first_m[2])
        # gap from global previous number (or page-set start)
        start_expected = 1 if prev_num is None else prev_num + 1
        if first_num > start_expected and first_num - start_expected <= 3:
            missing = list(range(start_expected, first_num))
            # search previous column tail first, then current column top region
            for exp in missing:
                got = None
                target = None
                if prev_col is not None and font:
                    pnums = _numeric_markers(prev_col["markers"])
                    if pnums:
                        ly = max(m[0] for _, m in pnums)
                        xs = [m[2] for _, m in pnums]
                        got = probe_gutter_region(prev_col["mask"], prev_col["rows"],
                                                  ly + prev_col["font"], prev_col["footer"] - 1,
                                                  exp, prev_col["font"], xs,
                                                  page=prev_col["page"], col=prev_col["col"])
                        target = prev_col
                if got is None and font and first_y > int(1.2 * font):
                    xs = [m[2] for _, m in nums]
                    got = probe_gutter_region(c["mask"], c["rows"], 0, first_y - 1,
                                              exp, font, xs, page=c["page"], col=c["col"])
                    target = c
                if got is not None:
                    _insert_marker(target, got)
                    _anom(target["page"], target["col"], "cross_column_missing_resolved",
                          f"recovered Q{exp} via {'prev-column tail' if target is prev_col else 'current-column top'} 2x OCR")
                else:
                    _anom(c["page"], c["col"], "cross_column_missing_unresolved",
                          f"gap {prev_num}->{first_num}: expected Q{exp} not found in prev-column tail or current-column top")
        elif first_num < start_expected or first_num - start_expected > 3:
            if prev_num is not None:
                _anom(c["page"], c["col"], "number_jump_or_reset",
                      f"first marker {first_num} vs expected {start_expected} (prev={prev_num})")

        # update global prev_num/prev_col from this column's (possibly updated) numeric markers
        nums2 = _numeric_markers(c["markers"])
        if nums2:
            last_m = max((m for _, m in nums2), key=lambda m: m[0])
            prev_num = int(last_m[1])
            prev_col = c
    # heading followed by content but no marker after it (evaluated on final markers,
    # so cross-column/tail probe recoveries do not leave false warnings)
    for c in cols:
        if c["markers"] and c["font"]:
            hd = [m for m in c["markers"] if m[1] is None]
            any_mark_y = max([m[0] for m in c["markers"] if m[1] is not None], default=-1)
            for hy, _, hx in hd:
                if hy > any_mark_y and c["footer"] - hy > 2 * c["font"]:
                    _anom(c["page"], c["col"], "heading_without_marker",
                          f"section heading at y={hy} followed by content to footer {c['footer']} with no marker after it")

    # ---------- pass 3: build questions/fragments (multi-region continuation) ----------
    questions = []
    for idx, c in enumerate(cols):
        mask, rows, footer, font = c["mask"], c["rows"], c["footer"], c["font"]
        markers = sorted(c["markers"], key=lambda z: z[0])
        page, colno, l, r = c["page"], c["col"], c["l"], c["r"]
        fnt = font or 32
        if not any(q for _, q, _ in markers):
            # pure continuation column: append whole usable column as another spatial region
            if questions and _col_has_content(c) and rows:
                top = 0
                bot = boundary(mask, footer, fnt, c["comps"], page=page, col=colno)
                yy, xx = np.nonzero(mask[top:bot])
                if len(xx) and (yy.max() - yy.min() >= fnt and len(xx) >= fnt * 2):
                    box = [max(l, l + int(xx.min()) - 4), max(top, top + int(yy.min()) - 3),
                           min(r, l + int(xx.max()) + 5), min(bot, top + int(yy.max()) + 4)]
                    questions[-1]["fragments"].append(dict(page=page, column=colno, bbox=box))
                    _anom(page, colno, "continuation_column",
                          f"marker-less column appended as fragment #{len(questions[-1]['fragments'])} of Q{questions[-1]['number']}")
            continue
        edges = []
        for y, q, x in markers:
            cut = boundary(mask, y, fnt, c["comps"], page=page, col=colno)
            hits = [b for b, s, _ in rows
                    if re.match(r'^[一二三四五六七八九十]+[、.．]', re.sub(r'\s+', '', s))
                    and cut <= max(pt[1] for pt in b) and 0 < y - min(pt[1] for pt in b) < 2 * fnt]
            if q and hits:
                hx0 = max(0, int(min(pt[0] for b in hits for pt in b)) - 2)
                hx1 = min(mask.shape[1], int(max(pt[0] for b in hits for pt in b)) + 2)
                hy0 = max(0, int(min(pt[1] for b in hits for pt in b)) - 2)
                hy1 = min(y, int(max(pt[1] for b in hits for pt in b) + 4) + 1)
                sub = mask[hy0:hy1, hx0:hx1]
                active = np.flatnonzero(sub.any(axis=1))
                if len(active):
                    hb_ink = hy0 + int(active[-1])
                    if cut <= hb_ink:
                        cut = max(cut, min(y - 1, hb_ink + 1))
            edges.append((cut, q, y))
        edges.append((boundary(mask, footer, fnt, c["comps"], page=page, col=colno), None, None))
        prev = questions[-1] if questions else None
        if prev and edges and edges[0][1]:
            pv, cv = num_val(prev["number"]), num_val(edges[0][1])
            heading_above = any(
                int(b[0][1]) < edges[0][0] and re.match(r'^[一二三四五六七八九十]+[、.．]', re.sub(r'\s+', '', s))
                for b, s, _ in rows
            )
            if pv is not None and cv is not None and cv == pv + 1 and not heading_above:
                edges.insert(0, (0, 'continue', 0))
        records = []
        for (top, num, ay), (bot, _, _) in zip(edges, edges[1:]):
            if not num or top >= bot:
                continue
            yy, xx = np.nonzero(mask[top:bot])
            if not len(xx):
                continue
            if num == 'continue':
                if yy.max() - yy.min() < fnt or len(xx) < fnt * 2:
                    continue
            else:
                questions.append(dict(id=len(questions) + 1, number=num, fragments=[]))
            box = [max(l, l + int(xx.min()) - 4), max(top, top + int(yy.min()) - 3),
                   min(r, l + int(xx.max()) + 5), min(bot, top + int(yy.max()) + 4)]
            questions[-1]["fragments"].append(dict(page=page, column=colno, bbox=box))
            records.append(dict(top=top, bot=bot, num=num, anchor_y=ay, q=questions[-1],
                                frag_index=len(questions[-1]["fragments"]) - 1))
        _resolve_overlaps(records, mask, l, r, page, colno, fnt)

    return questions, list(ANOMALIES)


def split(paths):
    qs, _ = split_with_anomalies(paths)
    return qs


if __name__ == '__main__':
    if len(sys.argv) < 2:
        raise SystemExit('python split_images_v5.py page1.jpg [page2.jpg ...]')
    out, anoms = split_with_anomalies(sys.argv[1:])
    print(json.dumps(dict(questions=out, anomalies=anoms), ensure_ascii=False, indent=2))
