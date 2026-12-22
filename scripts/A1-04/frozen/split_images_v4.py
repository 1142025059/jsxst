"""Image-only exam segmentation, v4 candidate (A1-03) built on frozen v3.
Changes vs v3:
 1) anchor candidates: boundary-aware regex (rejects decimals like 25.0),
    left-aligned x-cluster filter, sequence consistency (prev+1 or gap 2..4);
 2) Chinese numeral question markers promoted when no Arabic anchors exist
    (e.g. 加试卷 一、二、三、四、 -> 加试1..4);
 3) pixel footer detection (bottom trailing short cluster) combined with OCR footer;
 4) expected-number guided top-of-column gutter local OCR when a column has content
    but no anchor (OCR missed a formula-line number).
One invocation per ordered batch.
"""
from pathlib import Path
from hashlib import sha256
from itertools import groupby
from io import BytesIO
from PIL import Image
import numpy as np
import json, re, sys

CACHE = Path(__file__).resolve().parent.parents[1] / 'data/A1-03/ocr_cache'
engine = None


def columns(mask):
    h, w = mask.shape
    sparse = mask.sum(axis=0) < 4
    cuts = [0]
    for blank, g in groupby(range(w), key=lambda x: sparse[x]):
        span = list(g)
        if blank and len(span) > w * .009 and span[0] > cuts[-1] + w * .2 and span[-1] < w * .8:
            cuts.append(span[len(span) // 2])
    return list(zip(cuts, cuts[1:] + [w]))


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


def layout(im):
    mask = np.array(im.convert('L')) < 170
    for l, r in columns(mask):
        col = im.crop((l, 0, r, im.height))
        yield l, r, mask[:, l:r], ocr(col)


def runs(bits):
    for yes, ii in groupby(range(len(bits)), key=lambda i: bool(bits[i])):
        if yes:
            seq = list(ii)
            yield seq[0], seq[-1] + 1


def parse_marker_text(s):
    """Return ('ar', num, rest) / ('cn', numeral, rest) or None.
    Boundary-aware: rejects decimals such as 25.0; allows '10.' end or '10.已知...'."""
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
    """Bottom trailing short isolated cluster(s) as footer boundary; h if none."""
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
    # only the bottom-most ink cluster can be the page footer; never strip multiple trailing clusters
    a, b = clusters[-1]
    gap = a - clusters[-2][1] if len(clusters) >= 2 else a
    xs = np.nonzero(mask[a:b + 1].any(axis=0))[0]
    wfrac = (xs.max() - xs.min() + 1) / w if len(xs) else 0
    hh = b - a + 1
    if a >= .82 * h and hh <= 1.15 * font and (wfrac <= .45 or gap >= 1.5 * font):
        return a
    return h


def _patch_ocr(mask, top, end, left, right, font):
    """Crop a mask patch (black text on white after invert), 2x upscale, local OCR."""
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


def _gap_probe(mask, numbered, font):
    """Existing v3 gap repair, applied after sequence filtering."""
    h, w = mask.shape
    markers = []
    for (y, q, x), (ny, nq, nx) in zip(numbered, numbered[1:]):
        if not 1 < int(nq) - int(q) <= 4:
            continue
        left = max(0, min(x, nx) - font // 4)
        strip = mask[:, left:max(x, nx) + int(.85 * font)]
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
                    break
    return markers


def anchors(mask, rows):
    h, w = mask.shape
    font = font_size(rows)
    # OCR footer (same text rule as v3) + pixel footer (new)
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

    # --- x-cluster filter for Arabic candidates ---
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

    # --- sequence consistency (first candidate accepted; then +1 or gap 2..4) ---
    numbered = []
    last = None
    for c in kept:
        v = int(c['num'])
        if last is None or v == last + 1 or 1 < v - last <= 4:
            numbered.append((c['y'], c['num'], c['x']))
            last = v

    if numbered:
        extra = _gap_probe(mask, numbered, font)
        barriers = [(c['y'], None, c['x']) for c in cn]   # section headings still cut previous question
        markers_raw = sorted(numbered + [(y, q, x) for y, q, x in extra] + barriers, key=lambda z: z[0])
        return markers_raw, footer, font

    # --- no Arabic sequence: try promoting Chinese question markers (e.g. 加试) ---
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


def probe_top_column(mask, rows, expected, font):
    """Expected-number guided search at the top-left gutter of a column that has content but no anchor."""
    if not font or expected is None:
        return None
    h, w = mask.shape
    # first ink cluster near top of column (skip tiny noise clusters)
    has_ink = mask.any(axis=1)
    clusters = []
    for top, end in runs(has_ink):
        if end - top >= max(4, font // 4):
            clusters.append((top, end))
        if len(clusters) >= 3:
            break
    if not clusters:
        return None
    for top, end in clusters[:2]:
        # limit patch to first line-ish band (avoid swallowing multiple lines)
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
            # ROI was upscaled 2x; accept number near left edge (allow 2x units)
            if b[0][0] > 2 * font:
                continue
            hit = parse_marker_text(t.strip())
            if hit and hit[0] == 'ar' and int(hit[1]) == int(expected):
                # refill at first line top; left = computed gutter left
                return (top, str(expected), left)
    return None


def boundary(mask, y, font):
    if y == len(mask):
        return y
    a = max(0, y - 2 * font)
    b = min(len(mask), y + int(.3 * font))
    ink = mask[a:b].sum(axis=1)
    gaps = [(a + i, a + j) for i, j in runs(ink == 0) if j - i >= 2]
    if gaps:
        start, end = gaps[-1]
        return (start + end) // 2
    floor = max(0, y - font // 2)
    return floor + int(mask[floor:b].sum(axis=1).argmin())


def split(paths):
    questions = []
    for page, path in enumerate(paths, 1):
        with Image.open(path) as im:
            for col, (l, r, mask, rows) in enumerate(layout(im), 1):
                markers, footer, font = anchors(mask, rows)
                if not any(q for _, q, _ in markers):
                    prev_q = questions[-1] if questions else None
                    pv = num_val(prev_q['number']) if prev_q else None
                    expected = pv + 1 if pv is not None else 1
                    top_marker = probe_top_column(mask, rows, expected, font)
                    if top_marker:
                        markers = sorted(markers + [top_marker], key=lambda z: z[0])
                if not any(q for _, q, _ in markers):
                    continue
                fnt = font or 32
                edges = []
                for y, q, x in markers:
                    cut = boundary(mask, y, fnt)
                    if q and any(re.match(r'^[一二三四五六七八九十]+[、.．]', s)
                                 and cut <= b[2][1] and 0 < y - b[0][1] < 2 * fnt for b, s, _ in rows):
                        left = mask[:y + 1, :x + fnt * 4]
                        active = np.flatnonzero(left.any(axis=1))
                        if len(active):
                            cut = max(cut, int(active[-1]) + 1)
                    edges.append((cut, q))
                edges.append((boundary(mask, footer, fnt), None))
                prev = questions[-1] if questions else None
                if prev and edges[0][1]:
                    pv, cv = num_val(prev['number']), num_val(edges[0][1])
                    heading_above = any(
                        int(b[0][1]) < edges[0][0] and re.match(r'^[一二三四五六七八九十]+[、.．]', re.sub(r'\s+', '', s))
                        for b, s, _ in rows
                    )
                    if pv is not None and cv is not None and cv == pv + 1 and not heading_above:
                        edges.insert(0, (0, 'continue'))
                for (top, num), (bot, _) in zip(edges, edges[1:]):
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
                    questions[-1]['fragments'].append(dict(page=page, column=col, bbox=box))
    return questions


if __name__ == '__main__':
    if len(sys.argv) < 2:
        raise SystemExit('python split_images_v4.py page1.jpg [page2.jpg ...]')
    print(json.dumps(dict(questions=split(sys.argv[1:])), ensure_ascii=False, indent=2))
