"""Tencent Cloud async question-split strategy.

Post-processing on top of the raw API response is deliberately limited to:
1. flattening grouped `Question[].ResultList` containers when the outer item has
   no direct text/option/figure/table, while keeping nested sub-questions of a
   normal parent question attached to that parent;
2. merging all Coord entries inside the same ResultList item into fragments of
   that question (the API representation for cross-column / cross-page items);
3. merging duplicate overlapping partial items, then merging a standalone
   option-only ResultList item into its overlapping / adjacent host question;
4. numbering questions sequentially 1..N in recognition order.

No box expansion, blanking, or other heuristic geometry post-processing is done.
"""
from __future__ import annotations

import base64
import datetime as _dt
import hashlib
import hmac
import io
import json
import re
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from PIL import Image

from ..config import (
    DATA_DIR,
    TENCENT_KEY_NAMES,
    TENCENT_PRICE_PER_PAGE_CNY,
    TENCENT_REGION_NAMES,
    TENCENT_SID_NAMES,
    ensure_runtime_env,
    get_env,
)
from .common import StrategyError, StrategyResult, make_usage

HOST = "ocr.tencentcloudapi.com"
ENDPOINT = f"https://{HOST}/"
SERVICE = "ocr"
VERSION = "2018-11-19"
MAX_B64_BYTES = 10 * 1024 * 1024


def _sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _hmac_sha256(key: bytes, msg: str) -> bytes:
    return hmac.new(key, msg.encode("utf-8"), hashlib.sha256).digest()


def sign_tc3(secret_id: str, secret_key: str, action: str, payload: str,
             timestamp: int | None = None, region: str = "") -> dict[str, str]:
    ts = int(timestamp if timestamp is not None else time.time())
    date = _dt.datetime.fromtimestamp(ts, _dt.timezone.utc).strftime("%Y-%m-%d")
    content_type = "application/json; charset=utf-8"
    signed_headers = "content-type;host"
    canonical_headers = f"content-type:{content_type}\nhost:{HOST}\n"
    canonical_request = "\n".join([
        "POST", "/", "", canonical_headers, signed_headers,
        _sha256_hex(payload.encode("utf-8")),
    ])
    credential_scope = f"{date}/{SERVICE}/tc3_request"
    string_to_sign = "\n".join([
        "TC3-HMAC-SHA256", str(ts), credential_scope,
        _sha256_hex(canonical_request.encode("utf-8")),
    ])
    secret_date = _hmac_sha256(("TC3" + secret_key).encode("utf-8"), date)
    secret_service = _hmac_sha256(secret_date, SERVICE)
    secret_signing = _hmac_sha256(secret_service, "tc3_request")
    signature = hmac.new(secret_signing, string_to_sign.encode("utf-8"), hashlib.sha256).hexdigest()
    headers = {
        "Host": HOST,
        "Content-Type": content_type,
        "Authorization": (
            f"TC3-HMAC-SHA256 Credential={secret_id}/{credential_scope}, "
            f"SignedHeaders={signed_headers}, Signature={signature}"
        ),
        "X-TC-Action": action,
        "X-TC-Timestamp": str(ts),
        "X-TC-Version": VERSION,
    }
    if region:
        headers["X-TC-Region"] = region
    return headers


def _post_json(headers: dict[str, str], payload: str, timeout: int) -> tuple[int | None, str, float, str | None]:
    req = urllib.request.Request(ENDPOINT, data=payload.encode("utf-8"), headers=headers, method="POST")
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.read().decode("utf-8", errors="replace"), time.perf_counter() - t0, None
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read().decode("utf-8", errors="replace"), time.perf_counter() - t0, None
    except Exception as exc:  # network error on submit is uncertain: never auto-retry submit
        return None, "", time.perf_counter() - t0, f"{type(exc).__name__}: {exc}"


def _make_pdf_bytes(page_previews: list[Path], width_cap: int = 1600, quality: int = 84) -> tuple[bytes, int]:
    """Build one multi-page PDF from ordered preview page images (keeps page order)."""
    doc = fitz_open()
    try:
        for src in page_previews:
            im = Image.open(src).convert("RGB")
            if im.width > width_cap:
                im = im.resize((width_cap, max(1, round(im.height * width_cap / im.width))), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            im.save(buf, "JPEG", quality=quality, optimize=True)
            # Keep page size proportional to pixels; coordinates are returned relative to API page W/H.
            page = doc.new_page(width=im.width * 0.75, height=im.height * 0.75)
            page.insert_image(page.rect, stream=buf.getvalue())
        return doc.tobytes(garbage=3, deflate=True), doc.page_count
    finally:
        doc.close()


def fitz_open():
    import fitz

    return fitz.open()


def _request_pdf_base64(page_previews: list[Path]) -> tuple[str, int, bytes]:
    attempts = [(1600, 84), (1200, 76), (1000, 70)]
    last_size = 0
    for width_cap, quality in attempts:
        pdf_bytes, page_count = _make_pdf_bytes(page_previews, width_cap=width_cap, quality=quality)
        b64 = base64.b64encode(pdf_bytes).decode("ascii")
        last_size = len(b64)
        if len(b64) <= MAX_B64_BYTES:
            return b64, page_count, pdf_bytes
    raise StrategyError(f"合成 PDF 后 Base64 仍超过 10MB（{last_size} bytes），无法提交腾讯云异步接口")


def _element_text(elements: list[dict] | None) -> str:
    if not elements:
        return ""
    parts = [(e.get("Text") or "").strip() for e in elements if isinstance(e, dict)]
    return "\n".join(p for p in parts if p).strip()


def _join_texts(*parts: str) -> str:
    return "\n".join(p.strip() for p in parts if p and p.strip()).strip()


def _item_direct_texts(item: dict[str, Any]) -> tuple[str, str, str, str]:
    return (
        _element_text(item.get("Question")),
        _element_text(item.get("Option")),
        _element_text(item.get("Figure")),
        _element_text(item.get("Table")),
    )


def _nested_result_nodes(item: dict[str, Any]) -> list[dict[str, Any]]:
    """Return nested ResultList items carried by Question[] nodes."""
    nested: list[dict[str, Any]] = []
    for qnode in item.get("Question") or []:
        if not isinstance(qnode, dict):
            continue
        for sub in qnode.get("ResultList") or []:
            if isinstance(sub, dict):
                nested.append(sub)
    return nested


def _collect_nested_texts(nodes: list[dict[str, Any]], depth: int = 0) -> tuple[str, str, str, str]:
    if not nodes or depth > 8:
        return "", "", "", ""
    q_parts: list[str] = []
    o_parts: list[str] = []
    f_parts: list[str] = []
    t_parts: list[str] = []
    for node in nodes:
        q, o, f, t = _item_direct_texts(node)
        q_parts.append(q)
        o_parts.append(o)
        f_parts.append(f)
        t_parts.append(t)
        dq, do, df, dt = _collect_nested_texts(_nested_result_nodes(node), depth + 1)
        q_parts.append(dq)
        o_parts.append(do)
        f_parts.append(df)
        t_parts.append(dt)
    return (
        _join_texts(*q_parts),
        _join_texts(*o_parts),
        _join_texts(*f_parts),
        _join_texts(*t_parts),
    )


def _quad_bounds(quad: dict[str, Any]) -> tuple[float, float, float, float] | None:
    try:
        xs = [float(quad[p]["X"]) for p in ("LeftTop", "RightTop", "RightBottom", "LeftBottom")]
        ys = [float(quad[p]["Y"]) for p in ("LeftTop", "RightTop", "RightBottom", "LeftBottom")]
    except Exception:
        return None
    return min(xs), min(ys), max(xs), max(ys)


def _make_fragment(
    quad: dict[str, Any],
    page: int,
    page_meta: dict[int, dict[str, Any]],
    coord_index: int,
) -> dict[str, Any] | None:
    bounds = _quad_bounds(quad)
    if bounds is None:
        return None
    x0, y0, x1, y1 = bounds
    meta = page_meta.get(page) or next(iter(page_meta.values()), {"Width": 1000.0, "Height": 1.0})
    W = max(1.0, float(meta["Width"]))
    H = max(1.0, float(meta["Height"]))
    return {
        "page": page,
        "bbox_norm": [round(x0 / W, 6), round(y0 / H, 6), round(x1 / W, 6), round(y1 / H, 6)],
        "bbox_api": [round(x0, 2), round(y0, 2), round(x1, 2), round(y1, 2)],
        "coord_page_index": page,
        "coord_index": coord_index,
    }


def _quads_to_fragments(
    quads: list[dict[str, Any]] | None,
    coord_pages: list[Any] | None,
    default_page: int,
    page_meta: dict[int, dict[str, Any]],
    coord_index_start: int = 0,
) -> list[dict[str, Any]]:
    fragments: list[dict[str, Any]] = []
    pages = coord_pages or []
    for k, quad in enumerate(quads or []):
        if not isinstance(quad, dict):
            continue
        cp = int(pages[k]) if k < len(pages) and pages[k] is not None else default_page
        frag = _make_fragment(quad, cp, page_meta, coord_index_start + k)
        if frag is not None:
            fragments.append(frag)
    fragments.sort(key=lambda f: (f["page"], f["bbox_norm"][1], f["bbox_norm"][0]))
    return fragments


def _figure_fragments(
    item: dict[str, Any],
    default_page: int,
    page_meta: dict[int, dict[str, Any]],
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for idx, fig in enumerate(item.get("Figure") or []):
        if not isinstance(fig, dict):
            continue
        quad = fig.get("Coord")
        if not isinstance(quad, dict):
            continue
        cp = int(fig.get("PageIndex") or default_page)
        frag = _make_fragment(quad, cp, page_meta, idx)
        if frag is not None:
            out.append(frag)
    out.sort(key=lambda f: (f["page"], f["bbox_norm"][1], f["bbox_norm"][0]))
    return out


def _fragment_covered_by_any(src: dict[str, Any], hosts: list[dict[str, Any]], threshold: float = 0.75) -> bool:
    sb = src.get("bbox_norm") or []
    if len(sb) != 4:
        return False
    area = _box_area(sb)
    if area <= 0:
        return False
    for host in hosts or []:
        if int(host.get("page") or 0) != int(src.get("page") or 0):
            continue
        hb = host.get("bbox_norm") or []
        if len(hb) != 4:
            continue
        if _intersection_area(sb, hb) / area >= threshold:
            return True
    return False


def _append_fragment_if_uncovered(host_frags: list[dict[str, Any]], frag: dict[str, Any], threshold: float = 0.75) -> bool:
    if _fragment_covered_by_any(frag, host_frags, threshold):
        return False
    host_frags.append(dict(frag))
    return True


def _extend_group_left_margin(
    children: list[dict[str, Any]],
    parent_frags: list[dict[str, Any]],
    page_meta: dict[int, dict[str, Any]],
) -> None:
    """Nested Question coords omit the printed question-number margin; reuse the
    empty parent container's left edge for children in the same column."""
    parent_left: dict[int, float] = {}
    for pf in parent_frags:
        page = int(pf.get("page") or 0)
        if page not in parent_left or pf["bbox_norm"][0] < parent_left[page]:
            parent_left[page] = float(pf["bbox_norm"][0])
    if not parent_left:
        return
    for child in children:
        for frag in child.get("fragments") or []:
            page = int(frag.get("page") or 0)
            if page not in parent_left:
                continue
            left = float(parent_left[page])
            delta = float(frag["bbox_norm"][0]) - left
            if 0.0 <= delta <= 0.08:
                frag["bbox_norm"][0] = round(left, 6)
                meta = page_meta.get(page) or {}
                if meta and "bbox_api" in frag:
                    frag["bbox_api"][0] = round(left * max(1.0, float(meta.get("Width") or 1000)), 2)


_FIGURE_TEXT_RE = re.compile(r"(如图|图中|图示|图所示|见图|图\s*[0-9一二三四五六])")


def _text_mentions_figure(text: str) -> bool:
    return bool(_FIGURE_TEXT_RE.search(text or ""))


def _assign_group_figures(children: list[dict[str, Any]]) -> None:
    """Flattened container children carry only their own text Coord. Figures are
    sometimes attached to the last nested item; reassign such a figure when the
    original owner does not mention a figure and a sibling that does owns the
    overlapping vertical range."""
    pending: list[list[dict[str, Any]]] = [list(c.get("figure_fragments") or []) for c in children]
    if not any(pending):
        for child in children:
            child.pop("figure_fragments", None)
        return
    moves: list[tuple[int, int, int]] = []
    for owner_idx, figs in enumerate(pending):
        for fi, fig in enumerate(figs):
            owner_text = str(children[owner_idx].get("text") or "")
            if _text_mentions_figure(owner_text):
                continue
            best_idx = owner_idx
            best_score = 0.0
            owner_score = 0.0
            fb = fig.get("bbox_norm") or []
            if len(fb) != 4:
                continue
            for ci, child in enumerate(children):
                if not child.get("fragments"):
                    continue
                mentions = _text_mentions_figure(str(child.get("text") or ""))
                score = 0.0
                for cf in child.get("fragments") or []:
                    if int(cf.get("page") or 0) != int(fig.get("page") or 0):
                        continue
                    cb = cf.get("bbox_norm") or []
                    if len(cb) != 4:
                        continue
                    v_overlap = max(0.0, min(fb[3], cb[3]) - max(fb[1], cb[1]))
                    h_gap = max(0.0, fb[0] - cb[2], cb[0] - fb[2])
                    h_factor = 1.0 if h_gap <= 0.08 else 0.1
                    score = max(score, v_overlap * h_factor * (2.0 if mentions else 1.0))
                if ci == owner_idx:
                    owner_score = score
                if score > best_score:
                    best_score = score
                    best_idx = ci
            best_mentions = _text_mentions_figure(str(children[best_idx].get("text") or ""))
            if best_idx != owner_idx and best_mentions and best_score > owner_score:
                moves.append((owner_idx, fi, best_idx))
    for owner_idx, fi, target_idx in sorted(moves, key=lambda m: (m[0], m[1]), reverse=True):
        if fi < len(pending[owner_idx]):
            pending[target_idx].append(pending[owner_idx].pop(fi))
    for idx, child in enumerate(children):
        frags = child.setdefault("fragments", [])
        for fig in sorted(pending[idx], key=lambda f: (f["page"], f["bbox_norm"][1], f["bbox_norm"][0])):
            _append_fragment_if_uncovered(frags, fig, 0.75)
        child.pop("figure_fragments", None)


def _parse_result_item(
    item: dict[str, Any],
    qi_page: int,
    page_meta: dict[int, dict[str, Any]],
    source: dict[str, Any],
    depth: int = 0,
) -> list[dict[str, Any]]:
    q_text, opt_text, fig_text, table_text = _item_direct_texts(item)
    nested_nodes = _nested_result_nodes(item)
    has_direct = any((q_text, opt_text, fig_text, table_text)) or bool(item.get("Figure"))

    # Empty outer wrapper around nested ResultList items: flatten children instead
    # of turning the outer bounding box into one empty question.
    if nested_nodes and not has_direct and depth <= 8:
        parent_frags = _quads_to_fragments(
            item.get("Coord"), item.get("CoordPageIndex"), qi_page, page_meta
        )
        children: list[dict[str, Any]] = []
        base_path = list(source.get("nested_path") or [])
        for ni, sub in enumerate(nested_nodes, 1):
            child_source = dict(source)
            child_source["nested_path"] = base_path + [ni]
            children.extend(_parse_result_item(sub, qi_page, page_meta, child_source, depth + 1))
        if children:
            _extend_group_left_margin(children, parent_frags, page_meta)
            _assign_group_figures(children)
            return children

    if nested_nodes:
        sq, so, sf, st = _collect_nested_texts(nested_nodes)
        q_text = _join_texts(q_text, sq)
        opt_text = _join_texts(opt_text, so)
        fig_text = _join_texts(fig_text, sf)
        table_text = _join_texts(table_text, st)

    combined_text = _join_texts(q_text, opt_text, fig_text, table_text)
    fragments = _quads_to_fragments(
        item.get("Coord"), item.get("CoordPageIndex"), qi_page, page_meta
    )
    if not fragments and nested_nodes:
        for sub in nested_nodes:
            fragments.extend(_quads_to_fragments(
                sub.get("Coord"), sub.get("CoordPageIndex"), qi_page, page_meta
            ))
        fragments.sort(key=lambda f: (f["page"], f["bbox_norm"][1], f["bbox_norm"][0]))

    raw = {
        "page": fragments[0]["page"] if fragments else qi_page,
        "fragments": fragments,
        "figure_fragments": _figure_fragments(item, qi_page, page_meta),
        "text": combined_text,
        "question_text": q_text,
        "option_text": opt_text,
        "figure_text": fig_text,
        "table_text": table_text,
        "source": source,
    }
    return [raw]


def _center_text_key(text: str) -> str:
    return re.sub(r"[\W_]+", "", text or "", flags=re.UNICODE)


def _item_total_area(item: dict[str, Any]) -> float:
    return sum(_box_area(f.get("bbox_norm") or []) for f in item.get("fragments") or [])


def _is_duplicate_pair(a: dict[str, Any], b: dict[str, Any]) -> bool:
    if _is_option_only_item(a) or _is_option_only_item(b):
        return False
    ta = _center_text_key(str(a.get("text") or ""))
    tb = _center_text_key(str(b.get("text") or ""))
    if not ta or not tb:
        return False
    shorter, longer = (ta, tb) if len(ta) <= len(tb) else (tb, ta)
    if len(shorter) < 8 or shorter not in longer:
        return False
    cov_ab = _fragment_coverage(a.get("fragments") or [], b.get("fragments") or [])
    cov_ba = _fragment_coverage(b.get("fragments") or [], a.get("fragments") or [])
    return max(cov_ab, cov_ba) >= 0.75


def _merge_duplicate_items(raw_items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    kept: list[dict[str, Any]] = []
    for item in raw_items:
        match_idx: int | None = None
        for idx in range(len(kept) - 1, -1, -1):
            host = kept[idx]
            if int(host.get("page") or 0) != int(item.get("page") or 0):
                continue
            if _is_duplicate_pair(host, item):
                match_idx = idx
                break
        if match_idx is None:
            kept.append(item)
            continue

        host = kept[match_idx]
        ht = _center_text_key(str(host.get("text") or ""))
        it = _center_text_key(str(item.get("text") or ""))
        host_score = (len(ht), _item_total_area(host), len(host.get("fragments") or []))
        item_score = (len(it), _item_total_area(item), len(item.get("fragments") or []))
        if item_score > host_score:
            keep_cur, absorb = item, host
        else:
            keep_cur, absorb = host, item
        frags = keep_cur.setdefault("fragments", [])
        for frag in absorb.get("fragments") or []:
            _append_fragment_if_uncovered(frags, frag, 0.8)
        frags.sort(key=lambda f: (f["page"], f["bbox_norm"][1], f["bbox_norm"][0]))
        keep_cur.setdefault("merged_duplicate_sources", []).append(absorb.get("source"))
        if absorb.get("merged_duplicate_sources"):
            keep_cur["merged_duplicate_sources"].extend(absorb["merged_duplicate_sources"])
        kept[match_idx] = keep_cur
    return kept


_LEADING_QUESTION_NO_RE = re.compile(r"^\s*\d{1,2}\s*[\.、．]")
_OPTION_LINE_RE = re.compile(r"^\s*[（(]?\s*([A-DＡ-Ｄ])\s*[）)]?\s*[\.．:：)）]\s*")
_OPTION_LABEL_RE = re.compile(r"(?<![A-Za-z0-9])([A-DＡ-Ｄ])\s*[\.、．:：]")


def _norm_option_label(ch: str) -> str:
    if ch in "ＡＢＣＤ":
        return chr(ord("A") + ord(ch) - ord("Ａ"))
    return ch.upper()


def _extract_option_labels(text: str) -> set[str]:
    return {_norm_option_label(m.group(1)) for m in _OPTION_LABEL_RE.finditer(text or "")}


def _is_option_only_item(item: dict[str, Any]) -> bool:
    """True when a ResultList item contains only option text (no question stem)."""
    q_text = str(item.get("question_text") or "").strip()
    opt_text = str(item.get("option_text") or "").strip()
    text = str(item.get("text") or "").strip()
    if not text:
        return False
    if _LEADING_QUESTION_NO_RE.match(q_text or text):
        return False
    if opt_text and not q_text:
        return True
    return bool(_OPTION_LINE_RE.match(q_text or text))


def _box_area(b: list[float]) -> float:
    return max(0.0, float(b[2]) - float(b[0])) * max(0.0, float(b[3]) - float(b[1]))


def _intersection_area(a: list[float], b: list[float]) -> float:
    w = max(0.0, min(float(a[2]), float(b[2])) - max(float(a[0]), float(b[0])))
    h = max(0.0, min(float(a[3]), float(b[3])) - max(float(a[1]), float(b[1])))
    return w * h


def _fragment_coverage(src_frags: list[dict[str, Any]], host_frags: list[dict[str, Any]]) -> float:
    """Area-weighted fraction of src fragments covered by any host fragment."""
    total = 0.0
    covered = 0.0
    for sf in src_frags or []:
        sb = sf.get("bbox_norm") or []
        if len(sb) != 4:
            continue
        area = _box_area(sb)
        if area <= 0:
            continue
        total += area
        best = 0.0
        for hf in host_frags or []:
            if int(hf.get("page") or 0) != int(sf.get("page") or 0):
                continue
            hb = hf.get("bbox_norm") or []
            if len(hb) != 4:
                continue
            best = max(best, _intersection_area(sb, hb) / area)
        covered += area * min(1.0, best)
    return covered / total if total > 0 else 0.0


def _adjacent_option_below(host: dict[str, Any], opt: dict[str, Any]) -> bool:
    """Fallback: option-only item sits immediately below the preceding question."""
    hfrags = sorted(host.get("fragments") or [], key=lambda f: (f["page"], f["bbox_norm"][1], f["bbox_norm"][0]))
    ofrags = sorted(opt.get("fragments") or [], key=lambda f: (f["page"], f["bbox_norm"][1], f["bbox_norm"][0]))
    if not hfrags or not ofrags:
        return False
    hf, of = hfrags[-1], ofrags[0]
    if int(hf["page"]) != int(of["page"]):
        return False
    hb, ob = hf["bbox_norm"], of["bbox_norm"]
    h = max(float(hb[3]) - float(hb[1]), float(ob[3]) - float(ob[1]), 1e-6)
    gap = float(ob[1]) - float(hb[3])
    if not (-0.3 * h <= gap <= 2.5 * h):
        return False
    overlap_x = min(float(hb[2]), float(ob[2])) - max(float(hb[0]), float(ob[0]))
    min_w = max(1e-6, min(float(hb[2]) - float(hb[0]), float(ob[2]) - float(ob[0])))
    return overlap_x / min_w >= 0.2


def _merge_option_into_host(host: dict[str, Any], opt: dict[str, Any]) -> None:
    """Absorb an option-only shard into its host without duplicating existing options."""
    existing = {
        (int(f.get("page") or 0), tuple(round(float(v), 4) for v in f.get("bbox_norm") or []))
        for f in host.get("fragments") or []
    }
    for f in opt.get("fragments") or []:
        key = (int(f.get("page") or 0), tuple(round(float(v), 4) for v in f.get("bbox_norm") or []))
        if key not in existing:
            host.setdefault("fragments", []).append(dict(f))
            existing.add(key)
    host["fragments"] = sorted(
        host.get("fragments") or [],
        key=lambda f: (f["page"], f["bbox_norm"][1], f["bbox_norm"][0]),
    )

    host_text = str(host.get("text") or "")
    host_labels = _extract_option_labels(host_text)
    blocks: list[tuple[str | None, str]] = []
    for raw_line in str(opt.get("text") or "").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        m = _OPTION_LINE_RE.match(line)
        if m:
            blocks.append((_norm_option_label(m.group(1)), line))
        elif blocks:
            label, block = blocks[-1]
            blocks[-1] = (label, block + "\n" + line)
        else:
            blocks.append((None, line))

    additions: list[str] = []
    for label, block in blocks:
        if label and label in host_labels:
            continue
        if block and block in host_text:
            continue
        additions.append(block)
        if label:
            host_labels.add(label)
    if additions:
        host["text"] = (host_text + "\n" + "\n".join(additions)).strip()
    host.setdefault("merged_option_sources", []).append(opt.get("source"))


def normalize_result_items(raw_items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Merge duplicate/option-only shards into host questions and assign sequential numbers."""
    raw_items = _merge_duplicate_items(raw_items)
    option_flags = [_is_option_only_item(item) for item in raw_items]
    merged_into: dict[int, list[tuple[int, dict[str, Any]]]] = {}
    dropped: set[int] = set()

    for oi, opt in enumerate(raw_items):
        if not option_flags[oi]:
            continue
        best_idx: int | None = None
        best_cov = 0.0
        for hi, host in enumerate(raw_items):
            if hi == oi or option_flags[hi]:
                continue
            cov = _fragment_coverage(opt.get("fragments") or [], host.get("fragments") or [])
            if cov > best_cov:
                best_cov = cov
                best_idx = hi

        host_idx: int | None = None
        if best_idx is not None and best_cov >= 0.75:
            host_idx = best_idx
        else:
            prev_idx = next((j for j in range(oi - 1, -1, -1) if not option_flags[j]), None)
            if prev_idx is not None:
                prev = raw_items[prev_idx]
                opt_labels = _extract_option_labels(opt.get("text") or "")
                prev_labels = _extract_option_labels(prev.get("text") or "")
                # Adjacency fallback only for a genuinely split-off option (the preceding
                # question is missing that option label); never swallow a full next stem.
                if opt_labels and not opt_labels.issubset(prev_labels) and _adjacent_option_below(prev, opt):
                    host_idx = prev_idx
        if host_idx is None:
            continue
        merged_into.setdefault(host_idx, []).append((oi, opt))
        dropped.add(oi)

    merged: list[dict[str, Any]] = []
    for idx, item in enumerate(raw_items):
        if idx in dropped:
            continue
        cur = dict(item)
        cur["fragments"] = [dict(f) for f in item.get("fragments") or []]
        for _, opt in sorted(merged_into.get(idx, []), key=lambda pair: pair[0]):
            _merge_option_into_host(cur, opt)
        merged.append(cur)

    questions: list[dict[str, Any]] = []
    for seq, item in enumerate(merged, 1):
        fragments = item.get("fragments") or []
        q: dict[str, Any] = {
            "order": seq,
            "question_no": str(seq),
            "page": fragments[0]["page"] if fragments else item.get("page"),
            "fragments": fragments,
            "text": item.get("text") or "",
            "question_text": item.get("question_text") or "",
            "option_text": item.get("option_text") or "",
            "figure_text": item.get("figure_text") or "",
            "table_text": item.get("table_text") or "",
            "source": item.get("source") or {},
        }
        if item.get("merged_option_sources"):
            q["merged_option_sources"] = item["merged_option_sources"]
        if item.get("merged_duplicate_sources"):
            q["merged_duplicate_sources"] = item["merged_duplicate_sources"]
        questions.append(q)
    return questions


def normalize_response(resp: dict[str, Any]) -> list[dict[str, Any]]:
    """Turn Tencent Response into sequential questions with nested/option normalization.

    A ResultList item may carry several Coord quads with CoordPageIndex; all of them
    are kept as fragments of that same question (simple cross-column / cross-page rule).
    Nested Question[].ResultList entries are merged into their parent when the parent
    has its own content, but an empty outer wrapper is flattened into its nested
    children so its big bounding box never swallows multiple questions.
    Sequential question_no is assigned after merging so numbering is always 1..N in
    recognition order (not derived from fragile OCR-recognized printed numbers).
    """
    qinfos = resp.get("QuestionInfo") or []
    page_meta: dict[int, dict[str, Any]] = {}
    for pi, qi in enumerate(qinfos, 1):
        page_meta[pi] = {
            "Width": float(qi.get("Width") or 1000),
            "Height": float(qi.get("Height") or 1),
            "PageIndex": qi.get("PageIndex"),
        }

    raw_items: list[dict[str, Any]] = []
    for qi_page, qi in enumerate(qinfos, 1):
        for rl_idx, item in enumerate(qi.get("ResultList") or [], 1):
            if not isinstance(item, dict):
                continue
            source = {"qi_page": qi_page, "result_index": rl_idx}
            raw_items.extend(_parse_result_item(item, qi_page, page_meta, source))
    return normalize_result_items(raw_items)


_TENCENT_RUN_LOCK = threading.Lock()


def run_tencent_async(page_rows: list[dict], run_dir: Path, config: dict[str, Any] | None = None) -> StrategyResult:
    """Run one Tencent async job; process-level calls are strictly serial."""
    with _TENCENT_RUN_LOCK:
        return _run_tencent_async_locked(page_rows, run_dir, config)


def _run_tencent_async_locked(page_rows: list[dict], run_dir: Path, config: dict[str, Any] | None = None) -> StrategyResult:
    ensure_runtime_env()
    config = config or {}
    sid = get_env(*TENCENT_SID_NAMES)
    skey = get_env(*TENCENT_KEY_NAMES)
    if not (sid and skey):
        raise StrategyError("缺少腾讯云凭据：请设置 TENCENTCLOUD_SECRET_ID / TENCENTCLOUD_SECRET_KEY 环境变量")
    region = get_env(*TENCENT_REGION_NAMES) or "ap-guangzhou"
    poll_interval = float(config.get("poll_interval_s", 3.0))
    max_wait = float(config.get("poll_timeout_s", 300.0))

    page_paths = [Path(row.get("local_preview_path") or (DATA_DIR / row["preview_path"])) for row in page_rows]
    b64, page_count, pdf_bytes = _request_pdf_base64(page_paths)
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "tencent_input.pdf").write_bytes(pdf_bytes)

    usage_records: list[dict[str, Any]] = []
    api_calls = 0
    t_start = time.perf_counter()
    submit_elapsed_ms = 0
    job_id = None

    payload = json.dumps({"ImageBase64List": [b64], "ModelType": "youtu_crop"}, ensure_ascii=False)
    headers = sign_tc3(sid, skey, "SubmitQuestionSplitJob", payload, region=region)
    http_status, body, submit_elapsed, exc = _post_json(headers, payload, timeout=180)
    api_calls += 1
    submit_elapsed_ms = round(submit_elapsed * 1000)
    if exc:
        usage_records.append(make_usage(
            "tencent", "SubmitQuestionSplitJob", "async_submit", 1, submit_elapsed_ms,
            cost_cny=page_count * TENCENT_PRICE_PER_PAGE_CNY,
            billable_units={"pages": page_count, "unit_price_cny": TENCENT_PRICE_PER_PAGE_CNY},
            detail={"error": exc, "http_status": http_status, "note": "提交结果不确定，不自动重试以避免重复计费"},
        ))
        raise StrategyError(f"腾讯云提交异常（不自动重试）：{exc}", usage_records)
    try:
        parsed = json.loads(body)
    except Exception:
        parsed = {"raw": body[:2000]}
    resp = parsed.get("Response") or {}
    job_id = resp.get("JobId")
    if resp.get("Error") or not job_id:
        err = resp.get("Error") or {"Message": "no JobId returned"}
        usage_records.append(make_usage(
            "tencent", "SubmitQuestionSplitJob", "async_submit", 1, submit_elapsed_ms,
            cost_cny=page_count * TENCENT_PRICE_PER_PAGE_CNY,
            billable_units={"pages": page_count, "unit_price_cny": TENCENT_PRICE_PER_PAGE_CNY},
            detail={"error": err, "http_status": http_status},
        ))
        raise StrategyError(f"腾讯云提交失败：{err}", usage_records)

    # Poll same JobId (queries are not double billed).
    polls: list[dict[str, Any]] = []
    poll_started = time.perf_counter()
    qresp: dict[str, Any] = {}
    status = None
    while time.perf_counter() - poll_started <= max_wait:
        time.sleep(poll_interval)
        q_payload = json.dumps({"JobId": job_id})
        q_headers = sign_tc3(sid, skey, "DescribeQuestionSplitJob", q_payload, region=region)
        q_http, q_body, q_elapsed, q_exc = _post_json(q_headers, q_payload, timeout=90)
        api_calls += 1
        poll_rec = {"http_status": q_http, "elapsed_ms": round(q_elapsed * 1000), "exception": q_exc}
        if q_exc:
            poll_rec["status"] = "NETWORK_ERROR"
            polls.append(poll_rec)
            continue
        try:
            qparsed = json.loads(q_body)
            qresp = qparsed.get("Response") or {}
        except Exception:
            poll_rec["status"] = "NON_JSON"
            polls.append(poll_rec)
            continue
        status = qresp.get("JobStatus")
        poll_rec["status"] = status
        poll_rec["error"] = qresp.get("Error")
        polls.append(poll_rec)
        if qresp.get("Error"):
            break
        if status in ("DONE", "FAIL"):
            break
    else:
        qresp = {}

    total_duration_ms = round((time.perf_counter() - t_start) * 1000)
    poll_duration_ms = round((time.perf_counter() - poll_started) * 1000)
    usage_record = make_usage(
        "tencent",
        "SubmitQuestionSplitJob/DescribeQuestionSplitJob",
        "async_paper_split",
        calls=api_calls,
        duration_ms=total_duration_ms,
        cost_cny=page_count * TENCENT_PRICE_PER_PAGE_CNY,
        billable_units={"pages": page_count, "unit_price_cny": TENCENT_PRICE_PER_PAGE_CNY},
        detail={
            "job_id": job_id,
            "region": region,
            "submit_elapsed_ms": submit_elapsed_ms,
            "poll_count": len(polls),
            "poll_duration_ms": poll_duration_ms,
            "polls": polls,
            "free_quota_note": "成本按官方后付费刊例价 0.24 元/页统计；若账号有免费资源包抵扣，实际现金可能为 0。",
        },
    )
    usage_records.append(usage_record)

    if not qresp:
        raise StrategyError(f"腾讯云查询超时（>{max_wait:.0f}s）", usage_records)
    if qresp.get("Error"):
        raise StrategyError(f"腾讯云查询失败：{qresp.get('Error')}", usage_records)
    if status == "FAIL":
        raise StrategyError(
            f"腾讯云处理失败：{qresp.get('ErrorCode') or ''} {qresp.get('ErrorMessage') or ''}".strip(), usage_records
        )
    if status != "DONE":
        raise StrategyError(f"腾讯云任务未完成，最后状态：{status}", usage_records)

    (run_dir / "tencent_raw_response.json").write_text(
        json.dumps(qresp, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    questions = normalize_response(qresp)
    if not questions:
        raise StrategyError("腾讯云返回 DONE，但 ResultList 为空", usage_records)

    return StrategyResult(
        questions=questions,
        usage=usage_records,
        total_pages=page_count,
        meta={
            "job_id": job_id,
            "region": region,
            "api_pages": page_count,
            "raw_result_items": len(questions),
            "submit_elapsed_ms": submit_elapsed_ms,
            "poll_count": len(polls),
            "java_api_calls": api_calls,
            "strategy_note": "同一 ResultList 内的多个 Coord 合并为一道题的多个片段；空的嵌套 Question[].ResultList 外层容器自动展开为子题并重新归属图示，非空父题合并子题文本；重叠的重复/仅选项碎片合并到所属题；题号按切题顺序 1..N 编号。",
        },
    )