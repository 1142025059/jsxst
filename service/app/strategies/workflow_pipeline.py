# -*- coding: utf-8 -*-
"""Service-side workflow sync: A1-67 no-column pipeline + A1-68 duplicate-ink cleanup.

This module adapts the research scripts into a single isolated run workspace:
  1. whole-page candidate blocks WITHOUT column splitting (A1-67);
  2. grouping prompt without column numbers (A1-67 direct blocks);
  3. spatial fragment clustering + VLM clean without column keys (A1-67);
  4. conservative global duplicate-ink cleanup (A1-68, no reference labels).

No OCR/VLM/judge evaluation is done here; callers pass credentials and workers.
"""
from __future__ import annotations

import copy
import importlib.util
import json
import os
import re
import math
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from ..config import PROJECT_ROOT

SCRIPTS = PROJECT_ROOT / "scripts"
A64 = SCRIPTS / "A1-64"
PROMPT_DIR = Path(__file__).resolve().parent / "prompts"
CLEAN_PROMPT_FILE = PROMPT_DIR / "clean_v3.txt"
ARBITER_PROMPT_FILE = PROMPT_DIR / "ownership_arbiter.txt"
from . import ownership as ow_mod


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"无法加载模块: {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_IDENTITY_LINES = None


def _identity_lines(boxes):
    boxes = sorted(boxes, key=lambda b: (b["y0"], b["x0"]))
    return [dict(x0=b["x0"], y0=b["y0"], x1=b["x1"], y1=b["y1"], text=b["text"],
                 column=b["column"], page=b["page"], kind="text", score=b["score"])
            for b in boxes]


# ---------------------------------------------------------------------------
# Stage 2: A1-67 candidates without column splitting
# ---------------------------------------------------------------------------

def _median_text_height(blocks: list[dict]) -> float:
    hs = sorted(float(b["y1"]) - float(b["y0"]) for b in blocks
                if b.get("kind") == "text" and (float(b["y1"]) - float(b["y0"])) > 3)
    if not hs:
        return 24.0
    return float(hs[len(hs) // 2])


def _find_ink_bands(gray: np.ndarray, x0: int, x1: int, y0: int, y1: int,
                    min_ink: int = 2, gap_merge: int = 1) -> list[tuple[int, int]]:
    """Return contiguous ink-row bands inside a local vertical window."""
    H, W = gray.shape
    xa, xb = max(0, int(x0)), min(W, int(x1))
    ya, yb = max(0, int(y0)), min(H, int(y1))
    if xb <= xa or yb <= ya:
        return []
    ink = (gray[ya:yb, xa:xb] < 170).sum(axis=1) >= min_ink
    bands: list[tuple[int, int]] = []
    start = None
    last = None
    for i, has in enumerate(ink):
        if has:
            if start is None:
                start = i
            last = i
        elif start is not None and i - last > gap_merge:
            bands.append((ya + start, ya + last + 1))
            start = last = None
    if start is not None and last is not None:
        bands.append((ya + start, ya + last + 1))
    return bands


def _blank_runs(mask) -> list[tuple[int, int]]:
    runs: list[tuple[int, int]] = []
    start = None
    for i, is_blank in enumerate(mask):
        if is_blank and start is None:
            start = i
        elif not is_blank and start is not None:
            runs.append((start, i - 1))
            start = None
    if start is not None:
        runs.append((start, len(mask) - 1))
    return runs


def _find_column_strips(gray: np.ndarray) -> list[tuple[int, int]]:
    """Detect clean full-height column gutters; fall back to one full-width strip."""
    H, W = gray.shape[:2]
    if H < 800 or W < 800:
        return [(0, W)]
    ink = gray < 180
    total_ink = int(ink.sum())
    if total_ink <= 0:
        return [(0, W)]
    col_ink = ink.sum(axis=0)
    tol = max(1, int(round(H * 0.0005)))
    near_blank = col_ink <= tol
    min_gap = max(10, int(round(W * 0.005)))
    lo, hi = int(W * 0.15), int(W * 0.85)
    cuts: list[float] = []
    cand = []
    for s, e in _blank_runs(near_blank):
        cs, ce = max(s, lo), min(e, hi)
        if ce - cs + 1 < min_gap:
            continue
        c = (cs + ce) / 2.0
        left_ink = int(ink[:, :int(c)].sum())
        right_ink = total_ink - left_ink
        if left_ink < max(50, total_ink * 0.02) or right_ink < max(50, total_ink * 0.02):
            continue
        cand.append((ce - cs + 1, c))
    cand.sort(reverse=True)
    for _width, c in cand:
        if any(abs(c - x) < W * 0.18 for x in cuts):
            continue
        cuts.append(c)
        if len(cuts) >= 2:
            break
    if not cuts:
        return [(0, W)]
    cuts.sort()
    bounds = [0] + [int(round(c)) for c in cuts] + [W]
    strips = []
    for xa, xb in zip(bounds, bounds[1:]):
        if xb - xa < W * 0.18:
            return [(0, W)]
        if int(ink[:, xa:xb].sum()) < max(50, total_ink * 0.02):
            return [(0, W)]
        strips.append((xa, xb))
    return strips if len(strips) >= 2 else [(0, W)]


def _realign_ocr_lines_to_ink(im: Image.Image, qlines: list[dict], font: int):
    """Global column-wise monotonic alignment of OCR y-ranges to ink-row bands.

    Per-line nearest-band snapping is unsafe on multi-column exam pages: grid
    OCR chunks can drift by 1-2 line heights, so two adjacent OCR lines in the
    same column may both snap to the same ink band (or swap order).  This pass
    groups side-by-side fragments on one row, detects page column strips, and
    solves an ordered one-to-one (monotonic) assignment between row groups and
    ink bands inside each column.  A tall band is shared only when it contains
    a real low-ink valley separating multiple rows; otherwise it is kept as one
    line (e.g. a single line containing a tall fraction).  Tiny figure labels
    are left untouched.
    """
    gray = np.array(im.convert("L"))
    H, W = gray.shape
    hs = sorted(float(q["y1"]) - float(q["y0"]) for q in qlines
                if len(str(q.get("text", "")).strip()) > 2)
    text_h = hs[len(hs) // 2] if hs else float(font)
    window = max(24, int(round(3.2 * font)), int(round(3.2 * text_h)))
    out = [dict(q) for q in qlines]
    original = [(float(q["y0"]), float(q["y1"])) for q in out]
    strips = _find_column_strips(gray)
    min_band_h = max(3.0, 0.25 * font)
    max_band_h = max(3.5 * font, 60.0)
    max_shift = max(8.0, 2.6 * font, 2.8 * text_h)
    gap_limit = max(10.0, 0.8 * font)
    max_candidate_gap = max(8.0, 1.0 * font)
    tall_tokens = ("\\frac", "\\dfrac", "\\tfrac", "\\sqrt", "\\sum",
                   "\\prod", "\\int", "\\begin", "\\left", "\\right",
                   "\\overline", "\\overrightarrow", "\\underbrace",
                   "\\overbrace", "\\binom", "\\substack")

    def is_tiny_label(q: dict) -> bool:
        txt = str(q.get("text", "")).strip()
        w = float(q["x1"]) - float(q["x0"])
        # Short math labels such as $\alpha$ have a long TeX string but still
        # occupy only a figure-label-sized box; keep them untouched.
        if w < max(0.9 * font, 10.0):
            return True
        if w < max(1.2 * font, 14.0) and len(txt) <= 2:
            return True
        # Small numeric tick labels inside diagrams (e.g. "6.4") are not
        # text rows; aligning them to the gridline's ink band creates
        # duplicate boxes.
        if (w < max(1.6 * font, 20.0) and len(txt) <= 5
                and any(ch.isdigit() for ch in txt)):
            return True
        # Coordinate labels on figures, e.g. B(-1,1), A(1,1), P(x,y), are
        # diagram annotations rather than text rows; aligning them can steal
        # the vertically adjacent option line's ink band.
        if (w < max(3.0 * font, 60.0) and len(txt) <= 12
                and re.fullmatch(r"[A-Z]\s*\([^()]{1,10}\)", txt)):
            return True
        return False

    def strip_for(q: dict) -> int:
        x0, x1 = float(q["x0"]), float(q["x1"])
        best_i, best_ov = 0, -1.0
        for si, (sa, sb) in enumerate(strips):
            ov = min(x1, float(sb)) - max(x0, float(sa))
            if ov > best_ov:
                best_i, best_ov = si, ov
        return best_i

    def same_row(a: dict, b: dict) -> bool:
        ah = max(1.0, float(a["y1"]) - float(a["y0"]))
        bh = max(1.0, float(b["y1"]) - float(b["y0"]))
        yov = min(float(a["y1"]), float(b["y1"])) - max(float(a["y0"]), float(b["y0"]))
        if yov > 0.5 * min(ah, bh):
            return True
        ca = (float(a["y0"]) + float(a["y1"])) / 2.0
        cb = (float(b["y0"]) + float(b["y1"])) / 2.0
        return abs(ca - cb) <= max(4.0, 0.45 * font)

    def median(vals: list[float]) -> float:
        vals = sorted(vals)
        return vals[len(vals) // 2] if vals else 0.0

    def collect_bands(group: dict) -> tuple[list[tuple[int, int, int, int, float]],
                                            dict[int, list[tuple[int, int, int, int, float]]]]:
        bands_out = []
        by_member: dict[int, list[tuple[int, int, int, int, float]]] = {}
        for idx in group["indices"]:
            q = out[idx]
            x0, x1 = int(round(q["x0"])), int(round(q["x1"]))
            oy0, oy1 = float(q["y0"]), float(q["y1"])
            wy0 = max(0, int(round(oy0 - window)))
            wy1 = min(H, int(round(oy1 + window)))
            local = []
            for raw_y0, raw_y1 in _find_ink_bands(gray, x0, x1, wy0, wy1, min_ink=2, gap_merge=1):
                # Adjacent tall math rows can overlap vertically through
                # fractions/radicals, so no completely blank row exists across
                # the whole x-span. Split such taller-than-one-line bands at
                # their low-ink horizontal valleys before discarding edge
                # clipped bands / applying height limits.
                raw_bh = raw_y1 - raw_y0
                pieces: list[tuple[int, int, bool]] = [(raw_y0, raw_y1, False)]
                if raw_bh > 1.8 * font:
                    if (has_tall_delimiter(raw_y0, raw_y1, x0, x1)
                            and not has_multiple_dense_text_rows(raw_y0, raw_y1, x0, x1)):
                        # A single text row containing a multi-line cases brace:
                        # the narrow formula rows inside the brace are not
                        # separate OCR rows.  Splitting them into phantom bands
                        # shifts every following OCR row in the column by one
                        # band.  If the band instead spans two full-width text
                        # rows (both dense), keep normal valley splitting.
                        pieces = [(raw_y0, raw_y1, True)]
                    else:
                        cuts = split_valleys(raw_y0, raw_y1, x0, x1)
                        if cuts:
                            bounds = [raw_y0] + cuts + [raw_y1]
                            pieces = [(bounds[j], bounds[j + 1], False)
                                      for j in range(len(bounds) - 1)]
                # A tall fraction is often returned as numerator band,
                # 1-4px-thick fraction bar band, denominator band. Merge the
                # triple so the formula row is not aligned to only one half.
                merged_pieces: list[tuple[int, int, bool]] = []
                pi = 0
                while pi < len(pieces):
                    if pi + 2 < len(pieces):
                        a0, a1, _ = pieces[pi]
                        m0, m1, _ = pieces[pi + 1]
                        b0, b1, _ = pieces[pi + 2]
                        max_bar_gap = max(8.0, 0.35 * font)
                        thin_bar = m1 - m0 <= max(2.0, 0.25 * font)
                        if thin_bar and m0 - a1 <= max_bar_gap and b0 - m1 <= max_bar_gap:
                            xa, xb = max(0, x0), min(W, x1)
                            if xb > xa:
                                bar_cols = (gray[m0:m1, xa:xb] < 170).any(axis=0)
                                bar_wide = bar_cols.size > 0 and float(bar_cols.mean()) >= 0.25
                            else:
                                bar_wide = False
                            if bar_wide and b1 - a0 <= max(max_band_h, 5.5 * font, 80.0):
                                merged_pieces.append((a0, b1, False))
                                pi += 3
                                continue
                    merged_pieces.append(pieces[pi])
                    pi += 1
                pieces = merged_pieces
                for by0, by1, allow_tall in pieces:
                    # A band touching a non-page-boundary window edge is
                    # clipped by the search window, not a real band boundary;
                    # ignore that piece. Other interior pieces of a split tall
                    # band remain valid.
                    if wy0 > 0 and by0 <= wy0:
                        continue
                    if wy1 < H and by1 >= wy1:
                        continue
                    bh = by1 - by0
                    if bh < min_band_h:
                        continue
                    max_bh = max(max_band_h, 5.5 * font, 80.0) if allow_tall else max_band_h
                    if bh > max_bh:
                        continue
                    cols = (gray[by0:by1, max(0, x0):min(W, x1)] < 170).any(axis=0)
                    if cols.size and int(cols.sum()) < 3:
                        continue
                    item = (by0, by1, x0, x1, float(max(1, x1 - x0)))
                    local.append(item)
                    bands_out.append(item)
            by_member[idx] = local
        return bands_out, by_member

    def split_valleys(by0: int, by1: int, x0: int, x1: int) -> list[int]:
        """Low-ink horizontal valleys splitting a tall band into multiple lines."""
        bh = by1 - by0
        if bh < 1.45 * font:
            return []
        xa, xb = max(0, x0), min(W, x1)
        if xb <= xa:
            return []
        row = (gray[by0:by1, xa:xb] < 170).sum(axis=1)
        peak = float(row.max()) if row.size else 0.0
        if peak <= 0:
            return []
        thresh = max(1.0, 0.04 * peak)
        min_part = max(5.0, 0.75 * font)
        valleys = []
        start = None
        for i, v in enumerate(row):
            is_low = float(v) <= thresh
            if is_low and start is None:
                start = i
            elif not is_low and start is not None:
                c = by0 + int(round((start + i - 1) / 2.0))
                if c - by0 >= min_part and by1 - c >= min_part:
                    valleys.append(c)
                start = None
        if start is not None:
            c = by0 + int(round((start + len(row) - 1) / 2.0))
            if c - by0 >= min_part and by1 - c >= min_part:
                valleys.append(c)
        return sorted(set(valleys))

    def has_tall_delimiter(by0: int, by1: int, x0: int, x1: int) -> bool:
        """Whether a tall ink band contains a narrow vertical math delimiter
        (cases brace, big bracket/absolute bar, radical) spanning the band."""
        bh = by1 - by0
        xa, xb = max(0, x0), min(W, x1)
        if bh < 2.0 * font or xb <= xa:
            return False
        sub = (gray[by0:by1, xa:xb] < 170).astype("uint8")
        if sub.size == 0 or int(sub.sum()) == 0:
            return False
        n, _lab, stats, _ = cv2.connectedComponentsWithStats(sub, connectivity=8)
        min_h = max(1.8 * font, 0.45 * bh)
        max_w = max(1.0 * font, 12.0)
        for k in range(1, n):
            w = int(stats[k, cv2.CC_STAT_WIDTH])
            h = int(stats[k, cv2.CC_STAT_HEIGHT])
            if h >= min_h and w <= max_w and w <= 0.25 * (xb - xa):
                return True
        return False

    def has_multiple_dense_text_rows(by0: int, by1: int, x0: int, x1: int) -> bool:
        """Whether the band contains >=2 separate full-density text rows."""
        xa, xb = max(0, x0), min(W, x1)
        if xb <= xa:
            return False
        row = (gray[by0:by1, xa:xb] < 170).sum(axis=1)
        peak = int(row.max()) if row.size else 0
        if peak < 6:
            return False
        dense = row >= max(3.0, 0.28 * peak)
        runs = 0
        started = False
        gap = 0
        for v in dense:
            if v:
                if not started:
                    if runs == 0 or gap >= 2:
                        runs += 1
                    started = True
                gap = 0
            else:
                if started:
                    started = False
                    gap = 1
                else:
                    gap += 1
        return runs >= 2

    def band_cost(ry0: float, ry1: float, band: dict) -> tuple[float, float]:
        by0, by1 = float(band["y0"]), float(band["y1"])
        bh = max(1.0, by1 - by0)
        rh = max(1.0, ry1 - ry0)
        overlap = max(0.0, min(ry1, by1) - max(ry0, by0))
        gap = max(0.0, max(ry0, by0) - min(ry1, by1))
        center = abs((ry0 + ry1) / 2.0 - (by0 + by1) / 2.0)
        ov_min = overlap / max(1.0, min(rh, bh))
        if ov_min >= 0.35:
            cost = -2.5 * ov_min + 0.12 * center + 0.04 * abs(bh - rh)
        else:
            cost = gap + 0.28 * center
        return cost, gap

    # Group indices by column strip, then by original-y row (side-by-side
    # fragments such as options A/B/C/D or formula pieces stay one row group).
    by_strip: dict[int, list[int]] = {}
    for idx, q in enumerate(out):
        if is_tiny_label(q):
            continue
        x0, x1 = float(q["x0"]), float(q["x1"])
        if x1 - x0 < 2 or float(q["y1"]) - float(q["y0"]) < 2:
            continue
        by_strip.setdefault(strip_for(q), []).append(idx)

    aligned = 0
    groups_total = 0
    shared_bands = 0
    for si in sorted(by_strip):
        idxs = sorted(by_strip[si], key=lambda i: (
            (float(out[i]["y0"]) + float(out[i]["y1"])) / 2.0,
            float(out[i]["x0"]),
        ))
        groups: list[dict] = []
        for idx in idxs:
            q = out[idx]
            placed = False
            for g in groups:
                # Compare against the median member box of the candidate group.
                rep = {"y0": g["rep_y0"], "y1": g["rep_y1"]}
                if same_row(q, rep):
                    g["indices"].append(idx)
                    g["rep_y0"] = median([float(out[j]["y0"]) for j in g["indices"]])
                    g["rep_y1"] = median([float(out[j]["y1"]) for j in g["indices"]])
                    placed = True
                    break
            if not placed:
                groups.append({
                    "indices": [idx],
                    "rep_y0": float(q["y0"]),
                    "rep_y1": float(q["y1"]),
                })
        if not groups:
            continue
        groups_total += len(groups)
        all_entries: list[tuple[int, int, int, int, float, int]] = []
        member_local_entries: dict[int, list[tuple[int, int, int, int, float]]] = {}
        for gi, g in enumerate(groups):
            entries, by_member = collect_bands(g)
            g["local_entries"] = entries
            for idx, items in by_member.items():
                member_local_entries[idx] = items
            if entries:
                all_entries.extend([(*e, gi) for e in entries])
        if not all_entries:
            continue

        # Canonicalize ink bands across all row groups in this column so that
        # same physical band shares one index; use the widest supported box as
        # representative (keeps correct x-span for valley detection).
        clusters: list[dict] = []
        for by0, by1, x0, x1, weight, gi in all_entries:
            best = None
            best_score = -1.0
            for cl in clusters:
                ov = min(by1, cl["y1"]) - max(by0, cl["y0"])
                mh = max(1, min(by1 - by0, cl["y1"] - cl["y0"]))
                near_equal = abs(by0 - cl["y0"]) <= 2 and abs(by1 - cl["y1"]) <= 2
                if ov >= 0.55 * mh or near_equal:
                    sc = max(ov / mh, 0.0)
                    if sc > best_score:
                        best, best_score = cl, sc
            if best is None:
                best = {"y0": by0, "y1": by1, "x0": x0, "x1": x1,
                        "entries": [(by0, by1, x0, x1, weight)]}
                clusters.append(best)
            else:
                best["entries"].append((by0, by1, x0, x1, weight))
        def finalize_cluster(cl: dict) -> None:
            rep = max(cl["entries"], key=lambda e: (e[4], e[1] - e[0]))
            cl["y0"], cl["y1"], cl["x0"], cl["x1"] = rep[:4]
            cl["weight"] = rep[4]
            cl["valleys"] = split_valleys(cl["y0"], cl["y1"], cl["x0"], cl["x1"])
            cl["tall_delim"] = (
                has_tall_delimiter(cl["y0"], cl["y1"], cl["x0"], cl["x1"])
                and not has_multiple_dense_text_rows(cl["y0"], cl["y1"], cl["x0"], cl["x1"]))
            if cl["tall_delim"]:
                # A band containing a multi-line brace/radical is one visual
                # text row; do not let two OCR rows share it (that shifts the
                # second row into the brace's lower half).
                cl["cap"] = 1
            else:
                cap_h = max(1, int((cl["y1"] - cl["y0"]) // max(1.0, 0.65 * font)))
                cl["cap"] = min(cap_h, len(cl["valleys"]) + 1)

        for cl in clusters:
            finalize_cluster(cl)
        # A wide entry processed later can merge into only one of several
        # narrow pre-existing clusters (e.g. options A/B/C/D each saw part of
        # the same fraction row); collapse those duplicate clusters so every
        # member maps to the canonical band chosen for the whole row group.
        merged = True
        while merged:
            merged = False
            clusters.sort(key=lambda c: (c["y0"], c["y1"]))
            for i in range(len(clusters)):
                for j in range(i + 1, len(clusters)):
                    a, b = clusters[i], clusters[j]
                    ov = min(a["y1"], b["y1"]) - max(a["y0"], b["y0"])
                    mh = max(1, min(a["y1"] - a["y0"], b["y1"] - b["y0"]))
                    near_equal = abs(a["y0"] - b["y0"]) <= 2 and abs(a["y1"] - b["y1"]) <= 2
                    if ov >= 0.55 * mh or near_equal:
                        a["entries"].extend(b["entries"])
                        clusters.pop(j)
                        finalize_cluster(a)
                        merged = True
                        break
                if merged:
                    break
        clusters.sort(key=lambda c: (c["y0"], c["y1"]))

        def cluster_id_for(by0: int, by1: int) -> int:
            best_i, best_iou = -1, 0.0
            for ci, cl in enumerate(clusters):
                ov = min(by1, cl["y1"]) - max(by0, cl["y0"])
                near_equal = abs(by0 - cl["y0"]) <= 2 and abs(by1 - cl["y1"]) <= 2
                if ov <= 0 and not near_equal:
                    continue
                mh = max(1, min(by1 - by0, cl["y1"] - cl["y0"]))
                if not near_equal and ov < 0.5 * mh:
                    continue
                union = max(by1, cl["y1"]) - min(by0, cl["y0"])
                iou = max(ov, 0) / max(1, union)
                if iou > best_iou:
                    best_i, best_iou = ci, iou
            return best_i

        group_cids = []
        member_cids: dict[int, set[int]] = {}
        for gi, g in enumerate(groups):
            cids = set()
            for by0, by1, *_ in g["local_entries"]:
                ci = cluster_id_for(by0, by1)
                if ci >= 0:
                    cids.add(ci)
            group_cids.append(sorted(cids))
        for idx, entries in member_local_entries.items():
            mset = member_cids.setdefault(idx, set())
            for by0, by1, *_ in entries:
                ci = cluster_id_for(by0, by1)
                if ci >= 0:
                    mset.add(ci)

        # Ordered DP: each row group picks a band index >= previous band.
        # Reusing the same band is allowed only up to its valley capacity.
        init_state = (-1, 0)
        states: dict[tuple[int, int], float] = {init_state: 0.0}
        backs: list[dict[tuple[int, int], tuple[tuple[int, int], int]]] = []
        for gi, g in enumerate(groups):
            cids = group_cids[gi]
            ry0, ry1 = g["rep_y0"], g["rep_y1"]
            gtxt = " ".join(str(out[idx].get("text", "")) for idx in g["indices"])
            has_tall_content = any(tok in gtxt for tok in tall_tokens)
            candidates = []
            gx0 = min(float(out[idx]["x0"]) for idx in g["indices"])
            gx1 = max(float(out[idx]["x1"]) for idx in g["indices"])
            gxa, gxb = max(0, int(round(gx0))), min(W, int(round(gx1)))
            for ci in cids:
                uc, gap = band_cost(ry0, ry1, clusters[ci])
                if gap > max_shift:
                    continue
                by0_c, by1_c = float(clusters[ci]["y0"]), float(clusters[ci]["y1"])
                if max(abs(by0_c - ry0), abs(by1_c - ry1)) > max_shift:
                    continue
                bh = by1_c - by0_c
                if bh < 3.0:
                    continue
                far_pen = 0.0
                is_near = gap <= max_candidate_gap
                if not is_near:
                    # Far bands are only a fallback for strongly drifted rows
                    # (e.g. a row right after a multi-line cases formula whose
                    # OCR y drifted upward).  Require the band to be below the
                    # OCR row and the row to be real text width; otherwise
                    # diagram labels / option rows get pulled into an upper
                    # band and create overlapping duplicate rows.
                    if (by0_c < ry0 - max(2.0, 0.1 * font)
                            or (gx1 - gx0) < max(2.5 * font, 30.0)):
                        continue
                    far_pen = max(24.0, 2.5 * font)
                # A band whose ink spans only a couple of columns across the
                # text row's width is a figure stroke / stray glyph (e.g. the
                # apex of a geometry diagram), not a text row.
                if gxb > gxa:
                    bby0 = max(0, int(round(float(clusters[ci]["y0"]))))
                    bby1 = min(H, int(round(float(clusters[ci]["y1"]))))
                    if bby1 > bby0:
                        bcols = (gray[bby0:bby1, gxa:gxb] < 170).any(axis=0)
                        if bcols.size and (int(bcols.sum()) < 4 or float(bcols.mean()) < 0.07):
                            continue
                expected_h = max(ry1 - ry0, 1.45 * font) if has_tall_content else (ry1 - ry0)
                uc += far_pen + 0.40 * abs(bh - expected_h)
                if bh > 1.45 * max(ry1 - ry0, 0.75 * font) and not has_tall_content:
                    # A tall band (fraction/radical row) must not attract the
                    # next ordinary text row that merely touches its bottom.
                    uc += max(12.0, 1.2 * font)
                candidates.append((ci, uc, is_near))
            # Lexicographic objective: maximize the number of aligned rows
            # first, then minimize unary alignment cost. A moderate skip cost
            # is unsafe on systematically drifted columns: skipping one row
            # lets every later row map to the previous (overlapping) band and
            # looks locally cheaper, shifting the whole column one band up.
            # Rows with only far fallback bands may still keep their raw OCR y
            # instead of snapping to an unrelated row.
            none_pen = 1e6 if any(near for _, _, near in candidates) else 0.0
            new_states: dict[tuple[int, int], float] = {}
            back: dict[tuple[int, int], tuple[tuple[int, int], int]] = {}
            # Option: keep original OCR y (skip alignment for this group).
            for st, cost in states.items():
                nc = cost + none_pen
                prev = new_states.get(st)
                if prev is None or nc < prev:
                    new_states[st] = nc
                    back[st] = (st, -1)
            # Option: assign a candidate ink band.
            for ci, uc, _near in candidates:
                band = clusters[ci]
                cap = band["cap"]
                for (last_b, used), cost in states.items():
                    if ci < last_b:
                        continue
                    if ci == last_b:
                        if last_b < 0 or used >= cap:
                            continue
                        nused = used + 1
                    else:
                        nused = 1
                    ns = (ci, nused)
                    nc = cost + uc
                    prev = new_states.get(ns)
                    if prev is None or nc < prev:
                        new_states[ns] = nc
                        back[ns] = ((last_b, used), ci)
            states = new_states
            backs.append(back)

        if not states:
            continue
        best_state = min(states, key=lambda st: (states[st], st[0]))
        choices: list[int] = [-1] * len(groups)
        st = best_state
        for gi in range(len(groups) - 1, -1, -1):
            prev_st, choice = backs[gi][st]
            choices[gi] = choice
            st = prev_st

        # Group assignments by chosen band; split shared bands at real valleys.
        band_groups: dict[int, list[int]] = {}
        for gi, ci in enumerate(choices):
            if ci >= 0:
                band_groups.setdefault(ci, []).append(gi)
        group_interval: dict[int, tuple[float, float]] = {}
        for ci, gis in band_groups.items():
            band = clusters[ci]
            by0, by1 = float(band["y0"]), float(band["y1"])
            if len(gis) == 1:
                group_interval[gis[0]] = (by0, by1)
                continue
            shared_bands += 1
            raw_top = groups[gis[0]]["rep_y0"]
            raw_bot = groups[gis[-1]]["rep_y1"]
            raw_span = max(1.0, raw_bot - raw_top)
            valley_positions = band["valleys"]
            used_valleys: set[int] = set()
            bounds = [by0]
            for k in range(1, len(gis)):
                r_prev = groups[gis[k - 1]]["rep_y1"]
                r_cur = groups[gis[k]]["rep_y0"]
                mid = (r_prev + r_cur) / 2.0
                target = by0 + (mid - raw_top) / raw_span * (by1 - by0)
                if valley_positions:
                    avail = [v for v in valley_positions if v not in used_valleys and v > bounds[-1] + 2]
                    if avail:
                        pick = min(avail, key=lambda v: abs(v - target))
                        used_valleys.add(pick)
                        bounds.append(float(pick))
                        continue
                bounds.append(min(by1 - 1.0, max(bounds[-1] + 1.0, round(target))))
            bounds.append(by1)
            for k, gi in enumerate(gis):
                group_interval[gi] = (round(bounds[k]), round(bounds[k + 1]))

        # Members inherit the group's aligned interval when their own local
        # band candidates support that chosen band; formula/other sub-fragments
        # without support keep their original y.
        aligned_members: dict[int, set[int]] = {}
        for gi, ci in enumerate(choices):
            if ci < 0:
                continue
            gy0, gy1 = group_interval[gi]
            for idx in groups[gi]["indices"]:
                if ci in member_cids.get(idx, set()):
                    aligned_members.setdefault(gi, set()).add(idx)

        # Attach adjacent unclaimed small bands (superscripts, wrapped rows).
        assigned_bands = set(choices) - {-1}
        proposals = []
        for gi, ci in enumerate(choices):
            if ci < 0 or gi not in aligned_members:
                continue
            gy0, gy1 = group_interval[gi]
            for lci in group_cids[gi]:
                if lci in assigned_bands:
                    continue
                band = clusters[lci]
                bh_lci = float(band["y1"]) - float(band["y0"])
                gap = max(0.0, max(gy0, float(band["y0"])) - min(gy1, float(band["y1"])))
                # Only fold in a genuinely tiny tail (superscript/fraction
                # tip), never a diagram protrusion or a neighbouring text row.
                if bh_lci <= max(4.0, 0.40 * font) and 0.0 <= gap <= min(gap_limit, max(3.0, 0.35 * font)):
                    proposals.append((gap, gi, lci))
        proposals.sort(key=lambda z: (z[0], z[1]))
        for gap, gi, ci in proposals:
            if ci in assigned_bands:
                continue
            gy0, gy1 = group_interval[gi]
            band = clusters[ci]
            ny0 = min(gy0, float(band["y0"]))
            ny1 = max(gy1, float(band["y1"]))
            g = groups[gi]
            if abs(ny0 - g["rep_y0"]) > max_shift or abs(ny1 - g["rep_y1"]) > max_shift:
                continue
            group_interval[gi] = (ny0, ny1)
            assigned_bands.add(ci)

        for gi, idxs2 in aligned_members.items():
            gy0, gy1 = group_interval[gi]
            for idx in idxs2:
                q = out[idx]
                oy0, oy1 = original[idx]
                my0, my1 = float(gy0), float(gy1)
                # The cluster representative may come from a wider OCR line
                # whose glyph tops/bottoms differ slightly from this side-by-side
                # fragment (e.g. option C containing a tall fraction). Fold in
                # this member's own contiguous ink bands so its fraction tail is
                # not clipped while keeping tall figure/brace bands excluded.
                for ly0, ly1, *_ in member_local_entries.get(idx, []):
                    # Only fold in a tiny detached ink tail (fraction bar / glyph
                    # tip); never absorb an adjacent text row that happens to
                    # overlap this member's x-range (e.g. the section heading).
                    if float(ly1) - float(ly0) > max(3.0, 0.35 * font):
                        continue
                    gap = max(0.0, max(my0, float(ly0)) - min(my1, float(ly1)))
                    if gap <= max(2.0, 0.25 * font):
                        my0 = min(my0, float(ly0))
                        my1 = max(my1, float(ly1))
                if abs(my0 - oy0) > max_shift or abs(my1 - oy1) > max_shift:
                    continue
                if abs(my0 - oy0) <= 0.05 * font and abs(my1 - oy1) <= 0.05 * font:
                    continue
                q["y0"], q["y1"] = my0, my1
                aligned += 1

    return out, {"lines": len(qlines), "aligned": aligned,
                 "font": font, "window_px": window,
                 "columns": len(strips), "row_groups": groups_total,
                 "shared_bands": shared_bands}


_HANGING_QSTART_RE = re.compile(r"^\s*\d{1,3}\s*[\.．、]\s*(?:\D|$)")


def _refine_hanging_indent_lines(im: Image.Image, raw_qlines: list[dict],
                                 base_qlines: list[dict], font: int):
    """Repair column row assignments under hanging-indent layout with OCR line dropouts.

    OCR location models on split chunks can omit wrapped continuation lines and
    emit evenly spaced hallucinated y boxes.  Plain nearest-band alignment then
    pulls question N+1 onto question N's continuation line, cascading through the
    rest of the column and leaving true stem lines as unowned figure ink.

    In hanging-indent exam typography, question-start rows begin near the column
    left margin while continuation rows are indented by ~1-1.5 glyphs relative to
    the immediately preceding ink band.  When a column shows this structure and
    contains >=2 numbered OCR line groups, align wide text groups monotonically
    with the hard rule that question-number groups bind only to non-continuation
    (margin-start) bands and distinct groups never share a band.  Unclaimed
    continuation bands immediately below a matched question start are folded into
    that text block so their real ink is cleared as owned text instead of being
    left behind as deletable figure fragments.
    """
    gray = np.array(im.convert("L"))
    H, W = gray.shape
    out = [dict(q) for q in base_qlines]
    changed = 0
    for si, (sa, sb) in enumerate(_find_column_strips(gray)):
        sa_i, sb_i = max(0, int(sa)), min(W, int(sb))
        if sb_i - sa_i < 100:
            continue
        bands = []
        for y0, y1 in _find_ink_bands(gray, sa_i + 4, sb_i - 4, 0, H, min_ink=2, gap_merge=1):
            bh = y1 - y0
            if bh < max(5.0, 0.45 * font) or bh > 2.5 * font:
                continue
            sub = (gray[y0:y1, sa_i + 4:sb_i - 4] < 170)
            cols = np.where(sub.any(axis=0))[0]
            if not cols.size:
                continue
            ix0 = int(sa_i + 4 + cols.min())
            ix1 = int(sa_i + 4 + cols.max())
            if ix1 - ix0 < max(50.0, 3.2 * font):
                continue
            bands.append(dict(y0=float(y0), y1=float(y1), ix0=ix0, ix1=ix1, cont=False))
        if len(bands) < 5:
            continue
        for i in range(1, len(bands)):
            p, c = bands[i - 1], bands[i]
            if (c["ix0"] - p["ix0"] >= max(10.0, 0.7 * font)
                    and 0 <= c["y0"] - p["y1"] <= max(10.0, 0.6 * font)):
                c["cont"] = True
        cont_n = sum(1 for b in bands if b["cont"])
        if cont_n < 2 or (len(bands) - cont_n) < 3:
            continue

        idxs = []
        for i, q in enumerate(raw_qlines):
            x0, x1 = float(q["x0"]), float(q["x1"])
            y0, y1 = float(q["y0"]), float(q["y1"])
            if x1 - x0 < max(50.0, 3.2 * font) or y1 - y0 < 2:
                continue
            xc = (x0 + x1) / 2.0
            if sa_i <= xc < sb_i:
                idxs.append(i)
        idxs.sort(key=lambda i: ((raw_qlines[i]["y0"] + raw_qlines[i]["y1"]) / 2.0,
                                 raw_qlines[i]["x0"]))
        groups: list[dict] = []
        for i in idxs:
            y0, y1 = float(raw_qlines[i]["y0"]), float(raw_qlines[i]["y1"])
            placed = False
            for g in groups:
                yov = min(y1, g["y1"]) - max(y0, g["y0"])
                ca, cb = (y0 + y1) / 2.0, (g["y0"] + g["y1"]) / 2.0
                if yov > 0.5 * min(y1 - y0, g["y1"] - g["y0"]) or abs(ca - cb) <= max(4.0, 0.4 * font):
                    g["idxs"].append(i)
                    g["y0"] = float(np.median([raw_qlines[j]["y0"] for j in g["idxs"]]))
                    g["y1"] = float(np.median([raw_qlines[j]["y1"] for j in g["idxs"]]))
                    placed = True
                    break
            if not placed:
                groups.append(dict(idxs=[i], y0=y0, y1=y1))
        for g in groups:
            left_i = min(g["idxs"], key=lambda j: float(raw_qlines[j]["x0"]))
            g["qstart"] = bool(_HANGING_QSTART_RE.match(str(raw_qlines[left_i].get("text", ""))))
        if sum(1 for g in groups if g["qstart"]) < 2:
            continue
        # Only intervene in this strip when the existing alignment actually
        # mis-snapped a question-number row onto a continuation band; otherwise
        # leave the strip completely untouched (zero-regression guard).
        mis_snapped = False
        for gi_m, gm in enumerate(groups):
            if not gm["qstart"]:
                continue
            by0_b = min(float(base_qlines[idx]["y0"]) for idx in gm["idxs"])
            by1_b = max(float(base_qlines[idx]["y1"]) for idx in gm["idxs"])
            bc_b = (by0_b + by1_b) / 2.0
            for b in bands:
                if b["cont"] and (b["y0"] - 2 <= bc_b <= b["y1"] + 2):
                    mis_snapped = True
                    break
            if mis_snapped:
                break
        if not mis_snapped:
            continue
        # Monotonic group-to-band DP.  Question-number groups must bind to
        # margin-start (non-cont) bands; never skip a question-number group if
        # non-cont bands exist.  Unary cost combines position distance with
        # text-length vs physical ink-width compatibility (content length is
        # far more reliable than hallucinated y coordinates under line dropout).
        nG, nB = len(groups), len(bands)
        INF = 1e12

        def est_text_w(txt: str) -> float:
            clean = re.sub(r"\\[a-zA-Z]+", "X", txt)
            clean = re.sub(r"[{}$\s\\]", "", clean)
            han = sum(1 for ch in clean if "\u4e00" <= ch <= "\u9fff")
            other = max(0, len(clean) - han)
            return (han + 0.55 * other) * font

        for g in groups:
            gtxt = " ".join(str(raw_qlines[j].get("text", "")) for j in g["idxs"])
            g["est_w"] = est_text_w(gtxt)

        dp: list[dict[int, float]] = [dict() for _ in range(nG + 1)]
        back: list[dict[int, tuple[int, int]]] = [{} for _ in range(nG + 1)]
        dp[0][0] = 0.0
        for g in range(1, nG + 1):
            gr = groups[g - 1]
            for state, cost0 in dp[g - 1].items():
                prev_l = state - 1
                skip_cost = 110.0 if gr["qstart"] else 45.0
                if cost0 + skip_cost < dp[g].get(state, INF):
                    dp[g][state] = cost0 + skip_cost
                    back[g][state] = (prev_l, -1)
                for bi in range(prev_l + 1, nB):
                    b = bands[bi]
                    if gr["qstart"] and b["cont"]:
                        continue
                    bc, rc = (b["y0"] + b["y1"]) / 2.0, (gr["y0"] + gr["y1"]) / 2.0
                    gap = max(0.0, max(gr["y0"], b["y0"]) - min(gr["y1"], b["y1"]))
                    bw = max(20.0, float(b["ix1"] - b["ix0"]))
                    wr = abs(math.log(max(10.0, gr["est_w"]) / bw))
                    c = 0.25 * abs(bc - rc) + 0.35 * gap + 28.0 * wr
                    if c >= 85.0:
                        continue
                    ns = bi + 1
                    if cost0 + c < dp[g].get(ns, INF):
                        dp[g][ns] = cost0 + c
                        back[g][ns] = (prev_l, bi)
        if not dp[nG]:
            continue
        last_state = min(dp[nG], key=lambda s: dp[nG][s])
        choices = [-1] * nG
        st = last_state
        for g in range(nG, 0, -1):
            prev_st, bi = back[g][st]
            choices[g - 1] = bi
            st = prev_st + 1

        assigned = {ci for ci in choices if ci >= 0}
        intervals: dict[int, list[float]] = {}
        for gi, ci in enumerate(choices):
            if ci < 0:
                continue
            b = bands[ci]
            ny0, ny1 = float(b["y0"]), float(b["y1"])
            gx0 = min(float(raw_qlines[j]["x0"]) for j in groups[gi]["idxs"])
            gx1 = max(float(raw_qlines[j]["x1"]) for j in groups[gi]["idxs"])
            nx0 = max(float(sa_i), min(gx0, float(b["ix0"])))
            nx1 = min(float(sb_i), max(gx1, float(b["ix1"])))
            nx1 = min(nx1, gx1 + 3.0 * font)
            if groups[gi]["qstart"] and not b["cont"]:
                # absorb unassigned continuation bands that follow this band
                # before the next assigned band (missing continuation OCR rows)
                later = [c for c in assigned if c > ci]
                bound = min(later) if later else nB
                cur_y1 = ny1
                for lci in range(ci + 1, bound):
                    lb = bands[lci]
                    if not lb["cont"] or lci in assigned:
                        break
                    if not (0.0 <= lb["y0"] - cur_y1 <= max(10.0, 0.6 * font)):
                        break
                    ny1 = max(ny1, float(lb["y1"]))
                    cur_y1 = lb["y1"]
                    nx0 = min(nx0, max(float(sa_i), float(lb["ix0"])))
                    nx1 = min(float(sb_i), max(nx1, float(lb["ix1"])))
                    assigned.add(lci)
            intervals[gi] = [nx0, ny0, nx1, ny1]
        # Reject any proposed box that collides vertically/horizontally with a
        # neighbouring line that keeps its base position (e.g. narrow option
        # rows not in groups, or another group's box).  Conflicting entries
        # revert to base_qlines instead of creating overlapping blocks.
        member_to_gi = {idx: gi for gi, gr in enumerate(groups) for idx in gr["idxs"]}

        def boxes_collide(bx, ox0, oy0, ox1, oy1):
            if ox1 - ox0 < 3 or oy1 - oy0 < 2:
                return False
            xov = min(bx[2], ox1) - max(bx[0], ox0)
            yov = min(bx[3], oy1) - max(bx[1], oy0)
            bh_self = max(1.0, bx[3] - bx[1])
            bh_o = max(1.0, oy1 - oy0)
            return xov > 0.4 * min(bx[2] - bx[0], ox1 - ox0) and yov > 0.35 * min(bh_self, bh_o)

        active = set(intervals.keys())
        while active:
            drop = set()
            sorted_act = sorted(active, key=lambda g: intervals[g][1])
            for gi in sorted_act:
                if gi in drop:
                    continue
                bx = intervals[gi]
                bad = False
                for idx2, qb in enumerate(base_qlines):
                    og = member_to_gi.get(idx2)
                    if og == gi or (og is not None and og in active and og not in drop):
                        continue
                    ox0, oy0, ox1, oy1 = (float(qb[k]) for k in ("x0", "y0", "x1", "y1"))
                    if boxes_collide(bx, ox0, oy0, ox1, oy1):
                        bad = True
                        break
                if not bad:
                    for gj in sorted_act:
                        if gj <= gi or gj in drop:
                            continue
                        if boxes_collide(bx, intervals[gj][0], intervals[gj][1], intervals[gj][2], intervals[gj][3]):
                            # keep earlier-in-reading-order entry, drop later conflicting one
                            drop.add(gj)
                if bad:
                    drop.add(gi)
            if not drop:
                break
            active -= drop

        final_boxes = {gi: intervals[gi] for gi in active}

        for gi, box in final_boxes.items():
            nx0, ny0, nx1, ny1 = box
            multi = len(groups[gi]["idxs"]) > 1
            for idx in groups[gi]["idxs"]:
                q = out[idx]
                oy0, oy1 = float(q["y0"]), float(q["y1"])
                if abs(oy0 - ny0) <= 1 and abs(oy1 - ny1) <= 1 and not (
                        not multi and (abs(q["x0"] - nx0) > 1 or abs(q["x1"] - nx1) > 1)):
                    continue
                q["y0"], q["y1"] = float(round(ny0)), float(round(ny1))
                if not multi:
                    q["x0"], q["x1"] = float(round(nx0)), float(round(nx1))
                changed += 1
    return out, changed


def _snap_blocks_to_ink_safe(im: Image.Image, page_blocks: list[dict]) -> dict:
    """Ink-aware snap with dense-line guards.

    Compared with the legacy A1-23 snap:
      * a component must either be mostly inside the text box, or be a small
        sub-line piece whose vertical center is inside the block's actual ink band;
      * per-edge expansion is capped by half the gap to the nearest vertically
        adjacent text block, so a text line never swallows the next line.
    """
    gray = np.array(im.convert("L"))
    ink = (gray < 170).astype("uint8")
    H, W = ink.shape
    n, lab, st, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    texts = [b for b in page_blocks if b.get("kind") == "text"]
    if not texts or n <= 1:
        return {}
    font = _median_text_height(page_blocks)
    for b in texts:
        x0, y0, x1, y1 = [int(v) for v in (b["x0"], b["y0"], b["x1"], b["y1"])]
        sub = ink[max(0, y0):min(H, y1), max(0, x0):min(W, x1)]
        rows = np.where(sub.any(axis=1))[0] if sub.size else np.array([], dtype=int)
        if rows.size:
            b["_core_y0"] = max(0, y0) + int(rows.min())
            b["_core_y1"] = max(0, y0) + int(rows.max()) + 1
        else:
            b["_core_y0"], b["_core_y1"] = y0, y1

    cap = max(6, int(round(0.6 * font)))
    for b in texts:
        gap_up = gap_down = None
        for t in texts:
            if t is b:
                continue
            if min(b["x1"], t["x1"]) - max(b["x0"], t["x0"]) <= 0:
                continue
            if t["y1"] <= b["y0"]:
                gap = b["y0"] - t["y1"]
                gap_up = gap if gap_up is None else min(gap_up, gap)
            elif t["y0"] >= b["y1"]:
                gap = t["y0"] - b["y1"]
                gap_down = gap if gap_down is None else min(gap_down, gap)
        b["_allow_up"] = min(cap, max(0, gap_up // 2 - 1)) if gap_up is not None else cap
        b["_allow_down"] = min(cap, max(0, gap_down // 2 - 1)) if gap_down is not None else cap

    owners_pool = page_blocks
    areas = {id(b): max(1, (b["x1"] - b["x0"]) * (b["y1"] - b["y0"])) for b in owners_pool}
    old = {}
    for cid in range(1, n):
        cx, cy, cw, ch, ca = [int(v) for v in st[cid]]
        if ca < 3:
            continue
        best_cnt, best_b = 0, None
        for b in owners_pool:
            xa, ya, xb, yb = max(cx, b["x0"]), max(cy, b["y0"]), min(cx + cw, b["x1"]), min(cy + ch, b["y1"])
            if xb <= xa or yb <= ya:
                continue
            cnt = int((lab[ya:yb, xa:xb] == cid).sum())
            if cnt <= 0:
                continue
            if cnt > best_cnt or (cnt == best_cnt and best_b is not None and areas[id(b)] < areas[id(best_b)]):
                best_cnt, best_b = cnt, b
        if best_b is None or best_b.get("kind") != "text":
            continue
        ratio = best_cnt / ca
        xov = max(0, min(cx + cw, best_b["x1"]) - max(cx, best_b["x0"])) / max(1, cw)
        comp_cy = cy + ch / 2.0
        inside_core = (best_b["_core_y0"] - 1 <= comp_cy <= best_b["_core_y1"] + 1)
        if ratio < 0.55 and not (ratio >= 0.25 and xov >= 0.65 and inside_core):
            continue
        ys, xs = np.where(lab[cy:cy + ch, cx:cx + cw] == cid)
        if len(xs) == 0:
            continue
        bx0, by0 = cx + int(xs.min()), cy + int(ys.min())
        bx1, by1 = cx + int(xs.max()) + 1, cy + int(ys.max()) + 1
        b = best_b
        nx0 = max(b["x0"] - cap, min(b["x0"], bx0))
        ny0 = max(b["y0"] - b["_allow_up"], min(b["y0"], by0))
        nx1 = min(b["x1"] + cap, max(b["x1"], bx1))
        ny1 = min(b["y1"] + b["_allow_down"], max(b["y1"], by1))
        if (nx0, ny0, nx1, ny1) != (b["x0"], b["y0"], b["x1"], b["y1"]):
            if id(b) not in old:
                old[id(b)] = [b["x0"], b["y0"], b["x1"], b["y1"]]
            b["x0"], b["y0"], b["x1"], b["y1"] = int(nx0), int(ny0), int(nx1), int(ny1)
    for b in texts:
        for k in ("_core_y0", "_core_y1", "_allow_up", "_allow_down"):
            b.pop(k, None)
    return old


def _build_page_blocks_no_columns(bc, bcs, v6, im, qlines, font, page, colno=1):
    """Adapted from scripts/A1-67/build_candidates_no_columns.py::build_page_blocks."""
    rows = []
    for q in qlines:
        x0, y0, x1, y1 = q["x0"], q["y0"], q["x1"], q["y1"]
        box = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
        rows.append((box, q["text"], 1.0))
    boxes = bc.to_page_boxes(rows, 0, colno, page)
    lines = bc.line_merge(boxes)
    mask0 = np.array(im.convert("L")) < 170
    mask, _cleared = v6.clean_margin(mask0)
    Hc, Wc = mask.shape
    cm = mask.copy()
    for q in qlines:
        x0 = max(0, int(q["x0"]) - 2)
        y0 = max(0, int(q["y0"]) - 2)
        x1 = min(Wc, int(q["x1"]) + 3)
        y1 = min(Hc, int(q["y1"]) + 3)
        cm[y0:y1, x0:x1] = False
    k = max(5, int(round(font * 0.32)) * 2 + 1)
    dil = cv2.dilate(cm.astype("uint8"), cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
    n, lab, st, _ = cv2.connectedComponentsWithStats(dil)
    figs = []
    for i in range(1, n):
        xx, yy, ww, hh, _area = [int(v) for v in st[i]]
        sub = cm[yy:yy + hh, xx:xx + ww]
        ys, xs = np.nonzero(sub)
        if len(xs) < 12:
            continue
        figs.append(dict(
            x0=int(xx + xs.min()), y0=int(yy + ys.min()),
            x1=int(xx + xs.max()) + 1, y1=int(yy + ys.max()) + 1,
            ink=int(len(xs)), column=colno, page=page,
            kind="figure", text="[图示/非文字区域]", score=0.0,
        ))
    # merge nearby figure regions on the full page (no column boundary)
    gap = int(font * 0.8)
    merged = True
    while merged:
        merged = False
        for i in range(len(figs)):
            for j in range(i + 1, len(figs)):
                a, b = figs[i], figs[j]
                if (a["x0"] - gap <= b["x1"] and b["x0"] - gap <= a["x1"] and
                        a["y0"] - gap <= b["y1"] and b["y0"] - gap <= a["y1"]):
                    a["x0"] = min(a["x0"], b["x0"])
                    a["y0"] = min(a["y0"], b["y0"])
                    a["x1"] = max(a["x1"], b["x1"])
                    a["y1"] = max(a["y1"], b["y1"])
                    a["ink"] += b["ink"]
                    figs.pop(j)
                    merged = True
                    break
            if merged:
                break
    blocks = lines + figs
    for b in blocks:
        b["_font"] = font
    return blocks


def _assess_ocr_anchor_drift(im: Image.Image, qlines: list[dict], font: int) -> dict:
    """Decide whether OCR line y-anchors are already trustworthy on this page.

    Vertical full-column OCR normally returns accurate row boxes. Legacy global
    monotonic realignment was built for narrow grid-split OCR chunks whose boxes
    drifted by 1-2 line heights; running it on trustworthy anchors forces correct
    boxes onto neighbouring ink bands (e.g. pulling option (C) 35px down into the
    next question's formula). We only allow global realignment when the page shows
    systematic, large-magnitude vertical drift across many rows.
    """
    gray = np.array(im.convert("L"))
    H, _W = gray.shape
    fnt = float(font or 16.0)
    dys = []
    search_half = max(20, int(round(2.0 * fnt)))
    for q in qlines:
        if len(str(q.get("text") or "").strip()) <= 2:
            continue
        x0 = max(0, int(round(q["x0"])))
        x1 = min(int(im.width), int(round(q["x1"])))
        y0, y1 = float(q["y0"]), float(q["y1"])
        if x1 <= x0 + 4:
            continue
        wy0 = max(0, int(round(y0)) - search_half)
        wy1 = min(H, int(round(y1)) + search_half)
        bands = _find_ink_bands(gray, x0, x1, wy0, wy1, min_ink=2, gap_merge=1)
        if not bands:
            continue
        cy = 0.5 * (y0 + y1)
        # Distance from OCR box center to nearest ink band (0 if inside a band).
        best_d = None
        for by0, by1 in bands:
            if by0 <= cy <= by1:
                d = 0.0
            else:
                d = min(abs(cy - by0), abs(cy - by1))
            best_d = d if best_d is None else min(best_d, d)
        if best_d is not None:
            dys.append(float(best_d))
    if not dys:
        return {"skip_realign": True, "reason": "no_bands_keep_ocr_anchor"}
    dys_s = sorted(dys)
    med_d = dys_s[len(dys_s) // 2]
    big_thresh = max(10.0, 0.85 * fnt)
    big_ratio = sum(1 for d in dys if d > big_thresh) / len(dys)
    skip = (med_d <= max(6.0, 0.45 * fnt)) or (big_ratio < 0.30)
    return dict(skip_realign=skip, median_center_to_ink_dist=round(med_d, 2),
                large_offset_ratio=round(big_ratio, 3),
                reason="ocr_anchor_trustworthy" if skip else "systematic_ocr_drift_suspected")


def _clamp_realign_displacement(orig: list[dict], realigned: list[dict], font: int) -> list[dict]:
    """Hard safety bound on legacy realign: pure bounded translation, never squash lines."""
    out = []
    fnt = float(font or 16.0)
    max_shift = max(20.0, 1.6 * fnt)
    for o, r in zip(orig, realigned):
        ny0, ny1 = float(r["y0"]), float(r["y1"])
        dy = 0.5 * (ny0 + ny1) - 0.5 * (float(o["y0"]) + float(o["y1"]))
        dy = max(-max_shift, min(max_shift, dy))
        h = float(o["y1"]) - float(o["y0"])
        ny0_c = float(o["y0"]) + dy
        out.append(dict(r, y0=ny0_c, y1=ny0_c + h))
    return out


def _bridge_extend_text_blocks(im: Image.Image, page_blocks: list[dict], font: int) -> dict:
    """Recall-first inline ink envelope extension for text blocks.

    OCR sometimes recognises the trailing characters of a formula (e.g. "0,") in
    `text` while its returned bbox stops 10-20px short. Once outside the box, the
    glyph can be swallowed by a neighbouring block or turned into an orphan figure
    fragment that clean later erases. This pass extends each text box ONLY
    horizontally (y-range untouched) along its own line band by bridging small
    character gaps (<= 0.6*font) up to a hard cap (~1.0*font) and never entering
    another same-line text block's box. Tiny figure fragments fully covered by an
    extended text box are absorbed to avoid duplicate overlapping blocks fighting
    over the same stroke during clean erasure.
    """
    gray = np.array(im.convert("L"))
    H, W = gray.shape
    fnt = float(font or 16.0)
    ink = (gray < 170).astype("uint8")
    n, lab, st, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    texts = [b for b in page_blocks if b.get("kind") == "text"]
    if not texts:
        return dict(bridge_extended_text=0, absorbed_tiny_figures=0)

    max_ext = max(14.0, 1.0 * fnt)
    bridge_gap = max(8.0, 0.6 * fnt)
    max_cc_w = max(3.5 * fnt, 56.0)
    max_cc_h_ratio = 1.6

    orig_boxes = {id(b): [float(b["x0"]), float(b["y0"]), float(b["x1"]), float(b["y1"])] for b in texts}
    n_extended = 0

    for b in texts:
        ox0, oy0, ox1, oy1 = orig_boxes[id(b)]
        bh = max(6.0, oy1 - oy0)
        # Other same-line text blocks (vertical overlap >= 30% of smaller height).
        same_line_others = []
        for t in texts:
            if t is b:
                continue
            ty0, ty1 = float(t["y0"]), float(t["y1"])
            th = max(1.0, ty1 - ty0)
            yov = min(oy1, ty1) - max(oy0, ty0)
            if yov >= 0.30 * min(bh, th):
                same_line_others.append((float(t["x0"]), float(t["x1"])))
        right_caps = [tx0 for (tx0, _tx1) in same_line_others if tx0 >= ox1 - 0.2 * bh]
        left_caps = [tx1 for (_tx0, tx1) in same_line_others if tx1 <= ox0 + 0.2 * bh]
        x_cap_right = min([ox1 + max_ext] + [c - 3.0 for c in right_caps])
        x_cap_left = max([ox0 - max_ext] + [c + 3.0 for c in left_caps])

        # Precompute core ink y-band of b inside its original box
        bx0i, bx1i = max(0, int(ox0)), min(W, int(ox1))
        by0i, by1i = max(0, int(oy0)), min(H, int(oy1))
        core_rows = np.where(ink[by0i:by1i, bx0i:bx1i].any(axis=1))[0] if bx1i > bx0i and by1i > by0i else np.array([], dtype=int)
        if core_rows.size:
            kcy0, kcy1 = by0i + float(core_rows.min()), by0i + float(core_rows.max()) + 1.0
        else:
            kcy0, kcy1 = oy0, oy1
        band_cy = 0.5 * (kcy0 + kcy1)

        # Collect candidate CCs in the horizontal reach of this line.
        wx0 = max(0, int(x_cap_left) - 2)
        wx1 = min(W, int(x_cap_right) + 3)
        wy0 = max(0, int(min(oy0, kcy0)) - 3)
        wy1 = min(H, int(max(oy1, kcy1)) + 4)
        if wx1 <= wx0 or wy1 <= wy0:
            continue
        cids = [int(v) for v in np.unique(lab[wy0:wy1, wx0:wx1]) if int(v) > 0]
        cand = []
        for cid in cids:
            cx, cy, cw, ch, ca = [float(v) for v in st[cid]]
            cx1, cy1 = cx + cw, cy + ch
            if ca < 2:
                continue
            if cw > max_cc_w or ch > max(max_cc_h_ratio * bh, 2.2 * fnt):
                continue
            yov = min(oy1, cy1) - max(oy0, cy)
            ccy = 0.5 * (cy + cy1)
            if yov < 0.2 * ch and abs(ccy - band_cy) > 0.5 * max(bh, ch):
                continue
            # Exclude CCs whose main ink already lies inside another text block box.
            cmask = (lab[int(cy):int(cy1), int(cx):int(cx1)] == cid)
            inside_other_max = 0
            for t in texts:
                if t is b:
                    continue
                tbx0, tby0, tbx1, tby1 = [int(t[k]) for k in ("x0", "y0", "x1", "y1")]
                ax0, ay0 = max(int(cx), tbx0), max(int(cy), tby0)
                ax1, ay1 = min(int(cx1), tbx1), min(int(cy1), tby1)
                if ax1 > ax0 and ay1 > ay0:
                    sub_c = (lab[ay0:ay1, ax0:ax1] == cid)
                    inside_other_max = max(inside_other_max, int(sub_c.sum()))
            if inside_other_max >= 0.5 * max(1.0, ca):
                continue
            cand.append((cx, cx1, cy, cy1, ca, cmask))

        # Right bridge
        cur_x1 = ox1
        right_cands = sorted([c for c in cand if c[1] > ox1], key=lambda c: c[0])
        for (cx, cx1, _cy, _cy1, _ca, _cm) in right_cands:
            if cx > x_cap_right:
                break
            if cx - cur_x1 <= bridge_gap:
                cur_x1 = max(cur_x1, min(cx1, x_cap_right))
            else:
                break
        # Left bridge
        cur_x0 = ox0
        left_cands = sorted([c for c in cand if c[0] < ox0], key=lambda c: -c[1])
        for (cx, cx1, _cy, _cy1, _ca, _cm) in left_cands:
            if cx1 < x_cap_left:
                break
            if cur_x0 - cx1 <= bridge_gap:
                cur_x0 = min(cur_x0, max(cx, x_cap_left))
            else:
                break
        nx0, nx1 = int(round(cur_x0)), int(round(cur_x1))
        if (nx0, nx1) != (int(ox0), int(ox1)):
            b["x0"], b["x1"] = nx0, nx1
            n_extended += 1

    # Absorb tiny figure fragments whose ink is now enclosed by extended text boxes.
    ext_text_boxes = [(float(b["x0"]), float(b["y0"]), float(b["x1"]), float(b["y1"])) for b in texts]
    max_fw = max(36.0, 2.5 * fnt)
    max_fh = max(28.0, 1.8 * fnt)
    keep_blocks = []
    n_absorbed = 0
    for b in page_blocks:
        if b.get("kind") != "figure":
            keep_blocks.append(b)
            continue
        fw = float(b["x1"] - b["x0"])
        fh = float(b["y1"] - b["y0"])
        if fw > max_fw or fh > max_fh:
            keep_blocks.append(b)
            continue
        fx0, fy0, fx1, fy1 = int(b["x0"]), int(b["y0"]), int(b["x1"]), int(b["y1"])
        fx0, fy0 = max(0, fx0), max(0, fy0)
        fx1, fy1 = min(W, fx1), min(H, fy1)
        if fx1 <= fx0 or fy1 <= fy0:
            keep_blocks.append(b)
            continue
        sub_ink = ink[fy0:fy1, fx0:fx1]
        tot = int(sub_ink.sum())
        if tot <= 0:
            keep_blocks.append(b)
            continue
        cover = np.zeros_like(sub_ink, dtype=bool)
        for (tx0, ty0, tx1, ty1) in ext_text_boxes:
            ax0, ay0 = max(fx0, int(tx0)), max(fy0, int(ty0))
            ax1, ay1 = min(fx1, int(tx1)), min(fy1, int(ty1))
            if ax1 > ax0 and ay1 > ay0:
                cover[ay0 - fy0:ay1 - fy0, ax0 - fx0:ax1 - fx0] = True
        cov_ratio = float((cover & (sub_ink > 0)).sum()) / float(tot)
        if cov_ratio >= 0.65:
            n_absorbed += 1
            continue
        keep_blocks.append(b)

    page_blocks[:] = keep_blocks
    return dict(bridge_extended_text=n_extended, absorbed_tiny_figures=n_absorbed)


def build_candidates_no_columns(work: Path, input_dir: Path, images: list[str], task_id: int = 1):
    """Build whole-page candidates (no column split), then apply pseudo-figure filter."""
    bc = _load(SCRIPTS / "A1-11/build_candidates.py", f"wf_bc_{work.name}")
    bc.line_merge = _identity_lines
    bcs = _load(SCRIPTS / "A1-23/build_candidates_snap.py", f"wf_bcs_{work.name}")
    v6 = _load(SCRIPTS / "A1-06/split_images_v6.py", f"wf_v6_{work.name}")
    cf = _load(A64 / "candidate_filter.py", f"wf_cf_{work.name}")

    tdir = work / "candidates" / f"t{task_id}"
    tdir.mkdir(parents=True, exist_ok=True)
    ocr_dir = work / "ocr_qwen35"

    blocks = []
    furniture = []
    alignment_stats = []
    for pi, name in enumerate(images, 1):
        im = Image.open(input_dir / name).convert("RGB")
        ocr_doc = json.loads((ocr_dir / f"t{task_id}_p{pi}_loc.json").read_text(encoding="utf8"))
        qlines = []
        for ln in ocr_doc.get("lines", []):
            x0, y0, x1, y1 = ln["bbox_px"]
            if x1 - x0 < 2 or y1 - y0 < 2:
                continue
            qlines.append(dict(x0=x0, y0=y0, x1=x1, y1=y1, text=ln["text"]))
        hs = sorted(y1 - y0 for q in qlines if len(q.get("text", "").strip()) > 2)
        font = int(np.median(hs)) if hs else 28
        raw_ref = [dict(q) for q in qlines]
        drift_info = _assess_ocr_anchor_drift(im, qlines, font)
        if drift_info.get("skip_realign"):
            qlines = [dict(q) for q in raw_ref]
            align_stat = dict(drift_info, aligned=0, hanging_indent_fixed=0)
        else:
            qlines, align_stat = _realign_ocr_lines_to_ink(im, qlines, font)
            qlines = _clamp_realign_displacement(raw_ref, qlines, font)
            qlines, hi_changed = _refine_hanging_indent_lines(im, raw_ref, qlines, font)
            align_stat.update(drift_info)
            align_stat["hanging_indent_fixed"] = hi_changed
        alignment_stats.append({"page": pi, **align_stat})
        page_blocks = _build_page_blocks_no_columns(bc, bcs, v6, im, qlines, font, pi)
        bridge_stats = _bridge_extend_text_blocks(im, page_blocks, font)
        alignment_stats[-1].update(bridge_stats)
        page_blocks, _sf_stats, dropped = bcs.split_absorb_furniture(im, page_blocks)
        for r in dropped:
            furniture.append(dict(page=pi, bbox=[int(r[0]), int(r[1]), int(r[2]), int(r[3])]))
        page_blocks.sort(key=lambda b: (b["y0"], b["x0"]))
        for b in page_blocks:
            b["id"] = f"B{len(blocks) + 1}"
            blocks.append(b)
        _snap_blocks_to_ink_safe(im, page_blocks)
        for b in page_blocks:
            b.pop("_font", None)

    for pi, name in enumerate(images, 1):
        im = Image.open(input_dir / name).convert("RGB")
        bc.annotate(im, [b for b in blocks if b["page"] == pi], tdir / f"page{pi}_annot.jpg")

    raw_doc = dict(task=task_id, images=list(images), blocks=blocks, furniture=furniture,
                   source_engine="qwen3.5-ocr", mode="direct_blocks_no_columns",
                   line_merge=False, residual_attach=False, column_split=False,
                   ocr_alignment=alignment_stats)
    (tdir / "blocks_raw.json").write_text(json.dumps(raw_doc, ensure_ascii=False, indent=2), encoding="utf8")
    raw_count = len(blocks)

    filtered_doc, dropped_pseudo = cf.filter_blocks_doc(raw_doc, input_dir, images)
    (tdir / "blocks.json").write_text(json.dumps(filtered_doc, ensure_ascii=False, indent=2), encoding="utf8")
    return filtered_doc, dropped_pseudo, raw_count


def build_prompt_no_columns(prompt_file: Path, schema_file: Path, blocks: list[dict], images: list[str]) -> str:
    """A1-67 whole-page grouping prompt: no column number in the candidate table."""
    schema_text = json.dumps(json.loads(Path(schema_file).read_text(encoding="utf8")),
                             ensure_ascii=False, separators=(",", ":"))
    text = Path(prompt_file).read_text(encoding="utf8")
    text = text.replace("ID、页码与栏序号、像素坐标、类型、OCR 文本",
                        "ID、页码、像素坐标、类型、OCR 文本")
    lines = []
    for b in blocks:
        txt = re.sub(r"\s+", " ", b.get("text", "")).strip()
        if len(txt) > 90:
            txt = txt[:88] + "…"
        kind = "图(请查看图中内容)" if b["kind"] == "figure" else "文"
        lines.append(f"{b['id']} | p{b['page']} | {kind} | [{b['x0']},{b['y0']},{b['x1']},{b['y1']}] | {txt}")
    return (text.replace("{{N}}", str(len(images)))
                .replace("{{SCHEMA}}", schema_text)
                .replace("{{TABLE}}", "\n".join(lines)))


# ---------------------------------------------------------------------------
# Stage 4: A1-67 spatial fragments + VLM clean (no column key)
# ---------------------------------------------------------------------------

def _cluster_blocks(bs, font, W):
    n = len(bs)
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for i in range(n):
        a = bs[i]
        for j in range(i + 1, n):
            b = bs[j]
            xgap = max(0, max(a["x0"] - b["x1"], b["x0"] - a["x1"]))
            ygap = max(0, max(a["y0"] - b["y1"], b["y0"] - a["y1"]))
            xov = min(a["x1"], b["x1"]) - max(a["x0"], b["x0"])
            yov = min(a["y1"], b["y1"]) - max(a["y0"], b["y0"])
            ha, hb = a["y1"] - a["y0"], b["y1"] - b["y0"]
            same_row = yov >= 0.35 * min(ha, hb) and xgap <= 0.45 * W
            near_lines = xov > 0 and ygap <= max(60, 2.2 * font)
            near_vert = ygap <= max(60, 2.2 * font) and xgap <= 0.25 * W
            near_side = ygap <= max(40, 1.5 * font) and xgap <= max(120, 4.0 * font)
            if same_row or near_lines or near_vert or near_side:
                union(i, j)
    groups = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(bs[i])
    return list(groups.values())


def _page_ink_bounds(ctx):
    """Cached block id -> tight ink bbox inside each block on one page.

    Neighbor-aware expansion must stop at the neighbor's *ink*, not at its loose
    OCR box.  We only need a tight bound inside the neighbor's own box, which
    can be computed with cheap per-block mask slicing (no connected-components
    ownership) and cached once per page.  Full CC ownership stays in clean stage
    only where it is actually needed for erasing removed blocks.
    """
    cached = getattr(ctx, "_wf_ink_bounds", None)
    if cached is not None:
        return cached
    out: dict[str, list[int]] = {}
    ink = ctx.ink
    H, W = ctx.H, ctx.W
    # OCR text boxes can miss a glyph's protruding top/bottom by a few pixels
    # (superscripts, accents, bracket tips).  Pad the search window slightly so
    # the neighbor's real ink edge is respected instead of leaking into the gap.
    pad = max(2, int(round(0.25 * ctx.font)))
    for b in ctx.blocks:
        x0 = max(0, int(b["x0"]) - pad)
        y0 = max(0, int(b["y0"]) - pad)
        x1 = min(W, int(b["x1"]) + pad)
        y1 = min(H, int(b["y1"]) + pad)
        if x1 <= x0 or y1 <= y0:
            continue
        crop = ink[y0:y1, x0:x1]
        ys, xs = np.nonzero(crop)
        if xs.size == 0:
            continue
        out[b["id"]] = [x0 + int(xs.min()), y0 + int(ys.min()),
                        x0 + int(xs.max()) + 1, y0 + int(ys.max()) + 1]
    ctx._wf_ink_bounds = out
    return out


def _plan_missing_rescue(grouping_qs, missing_ids, by_id, pages, pe, page_number_ids):
    """Assign VLM-missing blocks to the question whose expansion envelope owns them.

    Grouping occasionally leaves candidate blocks out of every question
    (``missing_blocks``).  Such ink cannot be recovered by clean/blanking, so we
    deterministically look for a question whose normal PAD + EX/EY envelope
    contains the block and whose own union does not overlap it.

    - small figure fragments (brace tops, superscript pieces, etc.) may be
      assigned to the geometrically nearest matching question, as before;
    - whole text lines or large figures are only rescued when exactly one
      question envelope matches (ambiguous blocks are left to grouping retry /
      VLM clean instead of guessing a wrong owner).

    This does not alter grouping membership; it only picks which fragment may
    expand over an otherwise unowned block.  Returns
    ``({qi: set(bid)}, {bid: qi})`` with qi keeping the 1-based grouping order.
    """
    events = []
    for qi, g in enumerate(grouping_qs, 1):
        by_page: dict[int, list[dict]] = {}
        for bid in g.get("block_ids") or []:
            if bid in page_number_ids:
                continue
            b = by_id.get(bid)
            if b:
                by_page.setdefault(b["page"], []).append(b)
        for pi, bs in by_page.items():
            ctx = pages[pi]
            u = [min(b["x0"] for b in bs), min(b["y0"] for b in bs),
                 max(b["x1"] for b in bs), max(b["y1"] for b in bs)]
            ex = max(pe.EXP_X_MIN, int(round(pe.EXP_X_RATIO * ctx.font)))
            ey = max(pe.EXP_Y_MIN, int(round(pe.EXP_Y_RATIO * ctx.font)))
            env = [max(0, u[0] - pe.PAD[0] - ex), max(0, u[1] - pe.PAD[1] - ey),
                   min(ctx.W, u[2] + pe.PAD[2] + ex), min(ctx.H, u[3] + pe.PAD[3] + ey)]
            events.append((qi, pi, u, env))
    rescue_by_q: dict[int, set[str]] = {}
    owner: dict[str, int] = {}
    for mid in sorted(missing_ids):
        b = by_id.get(mid)
        if not b or mid in page_number_ids:
            continue
        ctx = pages.get(b["page"])
        if ctx is None:
            continue
        w = b["x1"] - b["x0"]
        h = b["y1"] - b["y0"]
        small_fig = (b.get("kind") == "figure" and
                     w <= 10.0 * ctx.font and h <= 3.0 * ctx.font)
        candidates = []
        for qi, pi, u, env in events:
            if pi != b["page"]:
                continue
            # Must lie outside this question's own block union; a block already
            # overlapping its core text box is handled by normal expansion/clean.
            if not (b["x1"] <= u[0] or b["x0"] >= u[2] or b["y1"] <= u[1] or b["y0"] >= u[3]):
                continue
            if not (b["x0"] >= env[0] - 2 and b["x1"] <= env[2] + 2 and
                    b["y0"] >= env[1] - 2 and b["y1"] <= env[3] + 2):
                continue
            dist = max(u[0] - b["x1"], b["x0"] - u[2], u[1] - b["y1"], b["y0"] - u[3], 0)
            cdiff = abs((b["x0"] + b["x1"]) - (u[0] + u[2]))
            candidates.append(((dist, cdiff), qi))
        if not candidates:
            continue
        if not small_fig and len(candidates) != 1:
            # A missing text line / large figure inside two overlapping envelopes
            # is ambiguous; do not guess an owner (a wrong owner is worse than
            # leaving it clean-able).  Grouping retry handles significant misses.
            continue
        candidates.sort(key=lambda item: item[0])
        qi = candidates[0][1]
        rescue_by_q.setdefault(qi, set()).add(mid)
        owner[mid] = qi
    return rescue_by_q, owner


def _make_fragments(selected_blocks, pages, pe, page_number_ids, all_blocks=None,
                    rescue_ids=None, foreign_ids=None):
    """Build spatial fragments with recall-first, neighbor-ink-aware expansion.

    Base expansion is the full EX/EY envelope.  It is capped only by the actual
    ink bounds of neighboring *text* lines (plus missing blocks rescued for
    another question), minus a small safety margin.  Earlier ``gap//2 - 1``
    midpoint truncation protected against extras but repeatedly clipped
    superscripts / brace tops; since the later VLM clean stage can erase
    block-covered extras, recall wins: text-line ink still prevents swallowing
    a whole neighboring question, while figure fragments never block expansion.
    """
    all_blocks = all_blocks or []
    all_by_id = {b["id"]: b for b in all_blocks}
    rescue_ids = set(rescue_ids or ())
    blocker_ids = set(foreign_ids or ()) - rescue_ids
    frags = []
    for pi in sorted({b["page"] for b in selected_blocks}):
        bs = [b for b in selected_blocks if b["page"] == pi]
        ctx = pages[pi]
        comps = _cluster_blocks(bs, ctx.font, ctx.W)
        comps.sort(key=lambda c: (min(b["x0"] for b in c), min(b["y0"] for b in c)))
        neighbors = [b for b in all_blocks
                     if b.get("page") == pi and b.get("id") not in page_number_ids
                     and (b.get("kind") == "text" or b.get("id") in blocker_ids)]
        ink_by_block = _page_ink_bounds(ctx) if neighbors else {}
        neighbor_boxes = []
        for t in neighbors:
            ib = ink_by_block.get(t["id"])
            if ib:
                neighbor_boxes.append(dict(t, x0=ib[0], y0=ib[1], x1=ib[2], y1=ib[3]))
            else:
                neighbor_boxes.append(t)
        used_rescues: set[str] = set()
        for comp in comps:
            comp_ids = {b["id"] for b in comp}
            U = [min(b["x0"] for b in comp), min(b["y0"] for b in comp),
                 max(b["x1"] for b in comp), max(b["y1"] for b in comp)]
            orig = [max(0, U[0] - pe.PAD[0]), max(0, U[1] - pe.PAD[1]),
                    min(ctx.W, U[2] + pe.PAD[2]), min(ctx.H, U[3] + pe.PAD[3])]
            ex = max(pe.EXP_X_MIN, int(round(pe.EXP_X_RATIO * ctx.font)))
            ey = max(pe.EXP_Y_MIN, int(round(pe.EXP_Y_RATIO * ctx.font)))
            gap_above = gap_below = gap_left = gap_right = None
            for t in neighbor_boxes:
                if t["id"] in comp_ids:
                    continue
                xov = min(orig[2], t["x1"]) - max(orig[0], t["x0"])
                yov = min(orig[3], t["y1"]) - max(orig[1], t["y0"])
                if xov > 0:
                    if t["y1"] <= orig[1]:
                        gap = orig[1] - t["y1"]
                        gap_above = gap if gap_above is None else min(gap_above, gap)
                    elif t["y0"] >= orig[3]:
                        gap = t["y0"] - orig[3]
                        gap_below = gap if gap_below is None else min(gap_below, gap)
                    else:
                        # An unselected text line already overlaps this box (usually a
                        # drifted/attached neighbor). Do not expand toward it at all.
                        if (t["y0"] + t["y1"]) / 2.0 <= (orig[1] + orig[3]) / 2.0:
                            gap_above = 0
                        else:
                            gap_below = 0
                if yov > 0:
                    if t["x1"] <= orig[0]:
                        gap = orig[0] - t["x1"]
                        gap_left = gap if gap_left is None else min(gap_left, gap)
                    elif t["x0"] >= orig[2]:
                        gap = t["x0"] - orig[2]
                        gap_right = gap if gap_right is None else min(gap_right, gap)
                    else:
                        if (t["x0"] + t["x1"]) / 2.0 <= (orig[0] + orig[2]) / 2.0:
                            gap_left = 0
                        else:
                            gap_right = 0
            safe = max(2, int(round(0.15 * ctx.font)))
            ey_top = min(ey, max(0, gap_above - safe)) if gap_above is not None else ey
            ey_bot = min(ey, max(0, gap_below - safe)) if gap_below is not None else ey
            ex_left = min(ex, max(0, gap_left - safe)) if gap_left is not None else ex
            ex_right = min(ex, max(0, gap_right - safe)) if gap_right is not None else ex
            frag = [max(0, orig[0] - ex_left), max(0, orig[1] - ey_top),
                    min(ctx.W, orig[2] + ex_right), min(ctx.H, orig[3] + ey_bot)]
            # Rescue a VLM-missing block inside this component's normal EX/EY
            # envelope, unless doing so would touch any neighbor text block.
            env = [max(0, U[0] - pe.PAD[0] - ex), max(0, U[1] - pe.PAD[1] - ey),
                   min(ctx.W, U[2] + pe.PAD[2] + ex), min(ctx.H, U[3] + pe.PAD[3] + ey)]
            for rid in rescue_ids - used_rescues:
                rb = all_by_id.get(rid)
                if not rb or rb.get("page") != pi:
                    continue
                if not (rb["x0"] >= env[0] - 2 and rb["x1"] <= env[2] + 2 and
                        rb["y0"] >= env[1] - 2 and rb["y1"] <= env[3] + 2):
                    continue
                prop = [min(frag[0], rb["x0"]), min(frag[1], rb["y0"]),
                        max(frag[2], rb["x1"]), max(frag[3], rb["y1"])]
                blocked = False
                for t in neighbor_boxes:
                    if t["id"] in comp_ids or t["id"] in rescue_ids:
                        continue
                    if not (t["x1"] <= frag[0] or t["x0"] >= frag[2] or
                            t["y1"] <= frag[1] or t["y0"] >= frag[3]):
                        continue
                    if not (t["x1"] <= prop[0] or t["x0"] >= prop[2] or
                            t["y1"] <= prop[1] or t["y0"] >= prop[3]):
                        blocked = True
                        break
                if blocked:
                    continue
                frag = prop
                used_rescues.add(rid)
            frag = [int(v) for v in frag]
            # Never expand into a page-number / footer block's ink: page numbers belong to no
            # question, and a tight bottom/top margin would otherwise let EY swallow their glyphs.
            pn_blocks = [b for b in all_blocks
                         if b.get("page") == pi and b.get("id") in page_number_ids]
            for pnb in pn_blocks:
                if pnb["x1"] <= frag[0] or pnb["x0"] >= frag[2]:
                    continue
                ib_pn = ink_by_block.get(pnb["id"]) or [pnb["x0"], pnb["y0"], pnb["x1"], pnb["y1"]]
                if frag[1] <= ib_pn[1] < frag[3]:
                    frag[3] = min(frag[3], float(ib_pn[1]))
                elif frag[1] < ib_pn[3] <= frag[3]:
                    frag[1] = max(frag[1], float(ib_pn[3]))
                else:
                    continue
                frag = [int(round(v)) for v in frag]
            frags.append(dict(page=pi, column=1, bbox=frag,
                              members=[b["id"] for b in comp]))
    return frags


def _is_foreign_stem_start(b: dict, own_num) -> bool:
    """True if text block starts with a question-number marker of a DIFFERENT question.

    General rule: matches leading Arabic digits followed by '.' or '、' (not a decimal
    like '3.5' thanks to the negative lookahead on digits). Used to prevent adopting
    a neighboring question's stem line into the current question.
    """
    if b.get("kind") != "text":
        return False
    txt = str(b.get("text") or "").strip()
    m = re.match(r"^\s*(\d{1,3})\s*[\.、．](?!\d)", txt)
    if not m:
        return False
    dnum = int(m.group(1))
    onum_digits = re.sub(r"\D", "", str(own_num or ""))
    if onum_digits and int(onum_digits) == dnum:
        return False
    return True


def _clean_result_suspicious(number, removed, owned_visible, by_id, obj, err) -> str | None:
    """Deterministic gate for an optional single-question thinking retry.

    Only clearly broken results are retried (parse failure, current stem removed,
    or all owned visible text removed).  Normal foreign-block cleanup is never
    retried; the whole task stays on the default non-thinking path.
    """
    if obj is None or err:
        return "parse_failed"
    removed = set(removed or [])
    owned_visible = [bid for bid in (owned_visible or []) if bid in by_id]
    num = str(number)
    for bid in removed:
        if bid not in owned_visible:
            continue
        b = by_id[bid]
        if b.get("kind") != "text":
            continue
        txt = str(b.get("text") or "").strip()
        if re.match(rf"^\s*{re.escape(num)}\s*[\.、．)）]", txt):
            return "self_stem_removed"
    visible_text = [bid for bid in owned_visible if by_id[bid].get("kind") == "text"]
    if visible_text and all(bid in removed for bid in visible_text):
        return "all_visible_text_removed"
    return None


def _text_height_by_page(blocks) -> tuple[dict[int, float], float]:
    """Median text-line height per page plus global fallback."""
    vals: dict[int, list[float]] = {}
    all_vals: list[float] = []
    for b in blocks:
        if b.get("kind") != "text":
            continue
        h = float(b["y1"]) - float(b["y0"])
        if h <= 3:
            continue
        page = int(b.get("page") or 0)
        vals.setdefault(page, []).append(h)
        all_vals.append(h)
    out = {p: float(np.median(v)) for p, v in vals.items()}
    fallback = float(np.median(all_vals)) if all_vals else 18.0
    return out, fallback


def _is_thin_formula_fragment(b: dict, text_h: float) -> bool:
    """Whether a figure block is formula-typography-sized, not a real diagram.

    Matches both narrow vertical marks (braces, brackets, radicals, bars) and
    thin horizontal marks (fraction bars, fraction lines, short rules).
    """
    w = max(0.0, float(b["x1"]) - float(b["x0"]))
    h = max(0.0, float(b["y1"]) - float(b["y0"]))
    if w <= 0 or h <= 0:
        return False
    th = max(8.0, float(text_h))
    vertical_mark = (w <= max(8.0, 0.85 * h)
                     and h <= max(2.2 * th, 20.0)
                     and w <= max(1.2 * th, 10.0))
    horizontal_mark = (h <= max(6.0, 0.35 * th)
                       and w <= max(3.5 * th, 40.0))
    return vertical_mark or horizontal_mark


def _formula_fragment_text_hits(b: dict, text_blocks: list[dict], text_h: float) -> list[tuple[float, dict]]:
    """Kept text blocks on the same visual row, horizontally adjacent to b."""
    if b.get("kind") != "figure" or not _is_thin_formula_fragment(b, text_h):
        return []
    th = max(8.0, float(text_h))
    bh = max(1.0, float(b["y1"]) - float(b["y0"]))
    bc = (float(b["y0"]) + float(b["y1"])) / 2.0
    hits = []
    for t in text_blocks:
        if t.get("kind") != "text" or t.get("page") != b.get("page"):
            continue
        tth = max(1.0, float(t["y1"]) - float(t["y0"]))
        yov = min(float(b["y1"]), float(t["y1"])) - max(float(b["y0"]), float(t["y0"]))
        tc = (float(t["y0"]) + float(t["y1"])) / 2.0
        if not (yov >= 0.25 * min(bh, tth) or abs(bc - tc) <= max(5.0, 0.6 * th)):
            continue
        gap = max(0.0, max(float(b["x0"]), float(t["x0"])) -
                  min(float(b["x1"]), float(t["x1"])))
        if gap <= max(6.0, 0.85 * th):
            hits.append((gap + 0.1 * abs(bc - tc), t))
    hits.sort(key=lambda x: x[0])
    return hits


def _repair_ignored_formula_fragments(grouping: dict, blocks: list[dict],
                                      page_number_ids: set[str]):
    """Rescue ignored tiny formula fragments adjacent to exactly one question row.

    Grouping VLM occasionally puts a narrow brace/bracket/fraction bar into
    ``ignored_blocks`` even though it touches a question's text line.  This
    deterministic post-rule reattaches such a fragment only when the same-row
    hit is unambiguous (exactly one question), leaving all other ignored blocks
    untouched.  Returns (repaired_grouping, repair_records).
    """
    fixed = copy.deepcopy(grouping)
    by_id = {b["id"]: b for b in blocks}
    heights, fallback = _text_height_by_page(blocks)
    questions = fixed.get("questions") or []
    ignored = list(fixed.get("ignored_blocks") or [])
    q_texts: list[tuple[int, dict]] = []
    for qi, q in enumerate(questions):
        for bid in q.get("block_ids") or []:
            b = by_id.get(bid)
            if b and b.get("kind") == "text" and bid not in page_number_ids:
                q_texts.append((qi, b))
    repairs = []
    kept_ignored = []
    for bid in ignored:
        b = by_id.get(bid)
        if not b or b.get("kind") != "figure" or bid in page_number_ids:
            kept_ignored.append(bid)
            continue
        th = heights.get(b.get("page"), fallback)
        if not _is_thin_formula_fragment(b, th):
            kept_ignored.append(bid)
            continue
        hits: dict[int, float] = {}
        for qi, t in q_texts:
            if t.get("page") != b.get("page"):
                continue
            same = _formula_fragment_text_hits(b, [t], th)
            if same:
                hits[qi] = min(hits.get(qi, 1e9), same[0][0])
        if len(hits) != 1:
            kept_ignored.append(bid)
            continue
        qi = next(iter(hits))
        q = questions[qi]
        if bid not in q.setdefault("block_ids", []):
            q["block_ids"].append(bid)
        repairs.append(dict(block_id=bid, page=b.get("page"),
                            to_question_no=q.get("number"),
                            reason="thin_formula_fragment_adjacent_text",
                            score=round(hits[qi], 2)))
    fixed["ignored_blocks"] = kept_ignored
    return fixed, repairs


def _protect_adjacent_formula_fragments(removed, rec, by_id):
    """Keep thin residual-ink figure blocks that are part of a kept text row.

    OCR frequently splits a right/left brace, bracket, fraction bar or radical
    into a separate tiny figure block next to the text line.  The cleanup VLM
    may wrongly propose deleting that block; protecting same-row adjacent thin
    marks prevents silent truncation without protecting real diagrams.
    """
    removed = set(removed or [])
    protected = []
    heights, fallback = _text_height_by_page(by_id.values())
    keep_ids = set(rec.get("owned") or []) | set(rec.get("owned_visible") or [])
    keep_ids |= set(rec.get("extras_surviving") or [])
    keep_ids -= removed
    kept_text = [by_id[tid] for tid in keep_ids
                 if tid in by_id and by_id[tid].get("kind") == "text"]
    for bid in list(removed):
        b = by_id.get(bid)
        if not b or b.get("kind") != "figure":
            continue
        th = heights.get(b.get("page"), fallback)
        same_row_inline = False
        if b.get("kind") == "figure":
            bw = max(0.0, float(b["x1"]) - float(b["x0"]))
            bh = max(1.0, float(b["y1"]) - float(b["y0"]))
            bc = (float(b["y0"]) + float(b["y1"])) / 2.0
            if bh <= 1.5 * th and bw <= 8.0 * th:
                # Short glyph/option-sized figure block sitting on the exact
                # same visual line as >=2 kept text blocks (e.g. an option word
                # missed by OCR between (A).. and (C)..).  Deleting it erases a
                # character/option stroke that cannot be recovered later.
                same_row_hits = 0
                for t in kept_text:
                    tth = max(1.0, float(t["y1"]) - float(t["y0"]))
                    yov = min(float(b["y1"]), float(t["y1"])) - max(float(b["y0"]), float(t["y0"]))
                    tc = (float(t["y0"]) + float(t["y1"])) / 2.0
                    if not (yov >= 0.5 * min(bh, tth) or abs(bc - tc) <= 0.35 * th):
                        continue
                    gx = max(0.0, max(float(b["x0"]), float(t["x0"])) -
                             min(float(b["x1"]), float(t["x1"])))
                    if gx <= max(6.0 * th, 90.0):
                        same_row_hits += 1
                same_row_inline = same_row_hits >= 2
        if _formula_fragment_text_hits(b, kept_text, th) or same_row_inline:
            removed.discard(bid)
            protected.append(bid)
    return removed, sorted(protected)


def _protect_core_question_blocks(removed, rec, by_id):
    """Never let clean delete the question's anchor stem or all visible text.

    - Protect the earliest visible text block whose OCR starts with the current
      question number (fallback: earliest visible text block).
    - If the VLM removal would delete every visible text block of the question,
      restore all visible text blocks (recall-first: an extra line is recoverable
      noise, a missing stem/body is a truncation/missing-element failure).
    """
    removed = set(removed or [])
    protected = []
    num = str(rec.get("number") or "").strip()
    visible_text = [by_id[bid] for bid in (rec.get("owned_visible") or [])
                    if bid in by_id and by_id[bid].get("kind") == "text"]
    visible_text.sort(key=lambda b: (int(b.get("page") or 0),
                                     float(b["y0"]), float(b["x0"])))
    if not visible_text:
        return removed, protected
    if all(b["id"] in removed for b in visible_text):
        for b in visible_text:
            if b["id"] in removed:
                removed.discard(b["id"])
                protected.append(b["id"])
        return removed, sorted(protected)
    numbered = [b for b in visible_text
                if num and re.match(rf"^\s*{re.escape(num)}\s*[\.、．)）]", str(b.get("text") or ""))]
    anchor = numbered[0] if numbered else visible_text[0]
    if anchor["id"] in removed:
        removed.discard(anchor["id"])
        protected.append(anchor["id"])
    return removed, sorted(protected)


def run_clean_no_columns(work: Path, input_dir: Path, images: list[str], task_id: int = 1,
                         workers: int = 4, key: str | None = None, group_mod=None,
                         thinking: bool = True):
    """A1-67 stage_clean, writing work/clean/predictions.json and work/clean/vlm/*.json."""
    pe = _load(A64 / "postprocess_expand.py", f"wf_pe_{work.name}")
    cc = _load(A64 / "crop_compose.py", f"wf_cc_{work.name}")
    rc = _load(A64 / "run_clean.py", f"wf_rc_{work.name}")
    clean_prompt = CLEAN_PROMPT_FILE.read_text(encoding="utf8")

    group_dir = work / "group_think"
    clean_dir = work / "clean"
    rule_dir = work / "rule_post"
    pred_doc = json.loads((group_dir / "predictions.json").read_text(encoding="utf8"))
    task = next((t for t in pred_doc.get("tasks", []) if t.get("task") == task_id), None)
    if task is None:
        raise RuntimeError("分组结果中未找到任务")
    grouping = task["grouping"]

    blocks_doc = json.loads((work / "candidates" / f"t{task_id}" / "blocks.json").read_text(encoding="utf8"))
    blocks = blocks_doc.get("blocks") or []
    by_id = {b["id"]: b for b in blocks}
    furniture = blocks_doc.get("furniture", [])
    pages, page_number_ids, base_imgs = pe.prepare_task_pages(images, blocks, furniture, input_dir)
    grouping, formula_fragment_repairs = _repair_ignored_formula_fragments(
        grouping, blocks, page_number_ids)

    clean_dir.mkdir(parents=True, exist_ok=True)
    (clean_dir / "crops/predicted").mkdir(parents=True, exist_ok=True)
    (clean_dir / "vlm").mkdir(parents=True, exist_ok=True)
    rule_dir.mkdir(parents=True, exist_ok=True)
    (rule_dir / "crops/predicted").mkdir(parents=True, exist_ok=True)

    if group_mod is None:
        group_mod = _load(A64 / "run_grouping_v32.py", f"wf_rg_{work.name}")
    if key is None:
        key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    page_text_h, fallback_text_h = _text_height_by_page(blocks)

    jobs = []
    states = []
    qs_out = []
    group_owner_num = {}
    for _gq in grouping.get("questions") or []:
        _gnum = str(_gq.get("number") or "")
        for _gb in _gq.get("block_ids") or []:
            group_owner_num.setdefault(_gb, _gnum)
    grouping_qs = grouping.get("questions", [])
    raw_missing_ids = set(grouping.get("missing_blocks") or [])
    missing_ids = raw_missing_ids - set(page_number_ids)
    rescue_by_q, rescue_owner = _plan_missing_rescue(
        grouping_qs, missing_ids, by_id, pages, pe, page_number_ids)
    reliability = {
        "grouping_missing_blocks": len(raw_missing_ids),
        "grouping_missing_ids": sorted(raw_missing_ids),
        "rescued_missing_blocks": len(rescue_owner),
        "rescued_missing_ids": sorted(rescue_owner),
        "unrescued_missing_ids": sorted(missing_ids - set(rescue_owner)),
        "formula_fragment_repairs": formula_fragment_repairs,
        "formula_fragment_repaired": len(formula_fragment_repairs),
        "recall_first_expansion": True,
    }
    for qi, g in enumerate(grouping_qs, 1):
        num = g["number"]
        ids = [bid for bid in g.get("block_ids", []) if bid in by_id and bid not in page_number_ids]
        kept = set(ids)
        selected = [by_id[bid] for bid in ids if bid in by_id]
        rescue_ids = rescue_by_q.get(qi, set())
        foreign_ids = {mid for mid, oqi in rescue_owner.items() if oqi != qi}
        frags_meta = _make_fragments(selected, pages, pe, page_number_ids,
                                     all_blocks=blocks, rescue_ids=rescue_ids,
                                     foreign_ids=foreign_ids)
        frags = [dict(page=f["page"], column=f["column"], bbox=f["bbox"]) for f in frags_meta]
        used_pages = sorted({f["page"] for f in frags})
        q_pages = {pi: pages[pi].img.copy() for pi in used_pages}
        pages_im = [Image.fromarray(q_pages.get(pi, base_imgs[pi])).convert("RGB")
                    for pi in range(1, len(images) + 1)]
        rule_canvas = cc.compose_fragments(pages_im, frags)
        rule_rel = f"crops/predicted/t{task_id}-multi-{qi:02d}.png"
        rule_canvas.save(rule_dir / rule_rel)

        # Context-expanded clean view: pad each initial fragment vertically by ~2.6*font so the
        # model can actually SEE adjacent out-of-frame blocks listed as 邻接扩展候选. Original
        # `frags` (delivery geometry / initial candidates) are NOT modified.
        view_frags = []
        for f in frags:
            pi_f = f["page"]
            fnt_f = float(getattr(pages.get(pi_f), "font", None) or page_text_h.get(pi_f, fallback_text_h) or 18.0)
            pad_y = max(24.0, 2.6 * fnt_f)
            H_pi = base_imgs[pi_f].shape[0]
            fb = f["bbox"]
            vy0 = max(0, int(round(fb[1] - pad_y)))
            vy1 = min(H_pi, int(round(fb[3] + pad_y)))
            view_frags.append(dict(page=pi_f, bbox=[fb[0], vy0, fb[2], vy1]))
        clean_view_rel = f"crops/predicted/t{task_id}-multi-{qi:02d}-cleanview.png"
        if view_frags:
            cc.compose_fragments(pages_im, view_frags).save(rule_dir / clean_view_rel)
        else:
            rule_canvas.save(rule_dir / clean_view_rel)

        cands = []
        for b in blocks:
            if b["id"] in page_number_ids:
                continue
            for f in frags:
                fb = f["bbox"]
                if b["page"] == f["page"] and not (b["x1"] <= fb[0] or b["x0"] >= fb[2] or
                                                    b["y1"] <= fb[1] or b["y0"] >= fb[3]):
                    cands.append(b)
                    break
        cands.sort(key=lambda z: (z["page"], z["y0"], z["x0"]))
        cand_id_set = {b["id"] for b in cands}
        # Adjacent out-of-frame candidates: same page, horizontal overlap with a fragment,
        # vertical gap to fragment <= max(24, 2.6*font), never crossing into adjacent column.
        adj_ids = []
        for b in blocks:
            if b["id"] in page_number_ids or b["id"] in cand_id_set:
                continue
            hit = False
            for f in frags:
                if b["page"] != f["page"]:
                    continue
                fb = f["bbox"]
                fnt_p = float(getattr(pages.get(b["page"]), "font", None) or page_text_h.get(b["page"], fallback_text_h) or 18.0)
                vgap_max = max(24.0, 2.6 * fnt_p)
                if b["y0"] >= fb[3]:
                    vg = b["y0"] - fb[3]
                elif b["y1"] <= fb[1]:
                    vg = fb[1] - b["y1"]
                else:
                    continue  # overlaps vertically; if outside cands it is horizontally disjoint (other column)
                h_ov = min(b["x1"], fb[2]) - max(b["x0"], fb[0])
                bw = max(1.0, b["x1"] - b["x0"])
                if 0 <= vg <= vgap_max and h_ov >= max(8.0, 0.25 * bw):
                    hit = True
                    break
            if hit:
                adj_ids.append(b["id"])
        adj_ids.sort(key=lambda bid: (by_id[bid]["page"], by_id[bid]["y0"], by_id[bid]["x0"]))
        adj_set = set(adj_ids)
        extras = [b for b in cands if b["id"] not in kept]
        survivors = [b["id"] for b in extras if rc.has_ink_in_block(q_pages[b["page"]], b, frags, b["page"])]
        owned_visible = [b["id"] for b in cands if b["id"] in kept and
                         rc.has_ink_in_block(q_pages[b["page"]], b, frags, b["page"])]
        vis_ids = list(dict.fromkeys(owned_visible + survivors + adj_ids))
        oi = 0
        for prev in grouping.get("questions", [])[:qi - 1]:
            if prev.get("number") == num:
                oi += 1
        cid = f"T{task_id}-Q{num}-{oi}"
        rec = dict(case_id=cid, task=task_id, number=num, occurrence=oi, id=qi,
                   fragments=frags, frag_members=[f["members"] for f in frags_meta],
                   owned=sorted(kept), owned_visible=owned_visible, vis_ids=vis_ids,
                   adopt_vis_set=vis_ids, adjacent_ext_ids=adj_ids,
                   extras=[b["id"] for b in extras], extras_surviving=survivors,
                   called=False, removed=[], checks=None, rule_image=rule_rel,
                   clean_view_image=clean_view_rel)
        lines = []
        vis_text_blocks = [by_id[bid] for bid in vis_ids if by_id[bid].get("kind") == "text"]
        for bid in vis_ids:
            b = by_id[bid]
            txt = re.sub(r"\s+", " ", b.get("text", "")).strip()
            kind = "图/公式残片(figure)" if b["kind"] == "figure" else "文字"
            hint = ""
            if b["kind"] == "figure":
                fb = [t for t in vis_text_blocks if t.get("page") == b.get("page")]
                hits = _formula_fragment_text_hits(
                    b, fb, page_text_h.get(b.get("page"), fallback_text_h))
                if hits:
                    nb = hits[0][1]
                    hint = (f" | 几何提示: 细小公式残片，与文字块 {nb['id']} "
                            f"同一行紧邻（见像素）")
            if b["id"] in kept:
                own_lbl = "当前分组归属: 本题"
            elif b["id"] in group_owner_num:
                own_lbl = f"当前分组归属: 第{group_owner_num[b['id']]}题"
            else:
                own_lbl = "当前分组归属: 未分配/忽略"
            if bid in adj_set:
                own_lbl += " | 邻接扩展候选(位于初始分组框外紧邻区域)"
            lines.append(
                f"- {b['id']} | p{b['page']} | {kind} | bbox(原页)=[{b['x0']},{b['y0']},{b['x1']},{b['y1']}]"
                f"{hint} | 内容: {txt or '（无OCR文字，需从图中读取实际像素内容）'} | {own_lbl}")
        prompt = clean_prompt.format(num=num, lines="\n".join(lines)) if lines else ""
        if vis_ids:
            rec["called"] = True
            jobs.append(dict(rec=rec, prompt=prompt, image=rule_dir / clean_view_rel))
        states.append(dict(q=dict(id=qi, number=num, fragments=frags), rec=rec,
                           frags=frags, kept=kept, used_pages=used_pages,
                           rule_pages={pi: q_pages[pi] for pi in used_pages},
                           frag_members=[f["members"] for f in frags_meta]))

    def run_job(job):
        rec = job["rec"]
        obj, cont, res, err, attempts = rc.clean_call_with_retries(
            group_mod, job["prompt"], job["image"], key, thinking=thinking)
        all_attempts = list(attempts)
        if obj is None:
            removed = set()
            protected = []
        else:
            removed_raw = {x for x in obj.get("remove_block_ids", [])
                           if isinstance(x, str) and x in by_id}
            removed, protected = _protect_adjacent_formula_fragments(
                removed_raw, rec, by_id)
        # Optional per-question thinking retry: only for clearly broken results,
        # never for the whole task (keeps default non-thinking latency).
        if not thinking:
            reason = _clean_result_suspicious(rec["number"], removed, rec.get("owned_visible"),
                                              by_id, obj, err)
            if reason:
                obj2, cont2, res2, err2, attempts2 = rc.clean_call_with_retries(
                    group_mod, job["prompt"], job["image"], key, thinking=True)
                all_attempts.extend(attempts2)
                rec["thinking_retry"] = {"reason": reason, "accepted": False,
                                         "attempts": len(attempts2), "error": err2}
                if obj2 is not None:
                    removed2_raw = {x for x in obj2.get("remove_block_ids", [])
                                    if isinstance(x, str) and x in by_id}
                    removed2, protected2 = _protect_adjacent_formula_fragments(
                        removed2_raw, rec, by_id)
                    reason2 = _clean_result_suspicious(rec["number"], removed2,
                                                       rec.get("owned_visible"), by_id, obj2, err2)
                    if reason2 is None:
                        obj, cont, res, err, removed = obj2, cont2, res2, err2, removed2
                        protected = protected2
                        rec["thinking_retry"]["accepted"] = True
        removed, protected_core = _protect_core_question_blocks(removed, rec, by_id)
        protected = sorted(set(protected) | set(protected_core))
        raw_adopt = (obj or {}).get("adopt_block_ids") if isinstance(obj, dict) else None
        adopted_final = []
        adopt_ignored = []
        if isinstance(raw_adopt, list):
            owned_set = set(rec.get("owned") or [])
            vis_set = set(rec.get("adopt_vis_set") or rec.get("vis_ids") or [])
            seen_ad = set()
            rem_final_set = set(removed)
            for x in raw_adopt:
                if not (isinstance(x, str) and x in by_id):
                    if isinstance(x, str):
                        adopt_ignored.append({"block_id": x, "why": "unknown_or_invalid_id"})
                    continue
                if x in owned_set:
                    continue  # already owned by this question under grouping (no need to adopt)
                if x in page_number_ids or x not in vis_set:
                    adopt_ignored.append({"block_id": x, "why": "page_number_or_outside_shown_candidates"})
                    continue
                if x in rem_final_set:
                    adopt_ignored.append({"block_id": x, "why": "also_in_remove_block_ids"})
                    continue
                if _is_foreign_stem_start(by_id[x], rec.get("number")):
                    adopt_ignored.append({"block_id": x, "why": "foreign_question_stem_start"})
                    continue
                if x not in seen_ad:
                    seen_ad.add(x)
                    adopted_final.append(x)
            adopted_final.sort(key=lambda s: int(s[1:]) if s[1:].isdigit() else 0)
        rec.update(removed=sorted(removed), protected_removed=protected,
                   adopted=adopted_final, adopt_raw=(raw_adopt if isinstance(raw_adopt, list) else []),
                   adopt_ignored=adopt_ignored,
                   checks=(obj or {}).get("checks"),
                   summary=(obj or {}).get("summary"), prompt=job["prompt"],
                   response=res, content=cont, error=err, retry_log=all_attempts)
        (clean_dir / "vlm" / f"{rec['case_id']}.json").write_text(
            json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf8")
        return rec

    if jobs:
        with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
            futs = [ex.submit(run_job, j) for j in jobs]
            for f in as_completed(futs):
                f.result()

    # ---- Unified ownership resolution + single-source-of-truth delivery builder ----
    final_owner, final_blocks, arb_info = ow_mod.resolve_ownership(
        grouping=grouping, states=states, by_id=by_id, page_number_ids=page_number_ids,
        pages=pages, base_imgs=base_imgs,
        font_by_page={pi: pages[pi].font for pi in pages}, fallback_font=pe.median_font(blocks),
        group_mod=group_mod, key=key, thinking=thinking, workers=workers,
        prompt_file=ARBITER_PROMPT_FILE, out_dir=clean_dir, allow_api=True,
    )
    for _qi_r, _res in rescue_by_q.items():
        if 1 <= _qi_r <= len(states):
            states[_qi_r - 1]["rescue_ids"] = set(_res)

    qs_out, states_out, delivery_trace = ow_mod.build_final_delivery(
        states=states, blocks=blocks, by_id=by_id, page_number_ids=page_number_ids,
        pages=pages, base_imgs=base_imgs, final_owner=final_owner, final_blocks=final_blocks,
        pe=pe, cc=cc, make_fragments=_make_fragments,
        block_trace=arb_info["blocks"], rescue_owner=rescue_owner,
    )

    for st_out, q2 in zip(states_out, qs_out):
        st_out["final_img"].save(clean_dir / st_out["full_image"])

    for qi, st in enumerate(states, 1):
        rec = st["rec"]
        rec["final_block_ids"] = final_blocks.get(qi, [])
        rec["final_erased_blocks"] = qs_out[qi - 1]["removed"]
        vpath = clean_dir / "vlm" / f"{rec['case_id']}.json"
        vpath.write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf8")

    grouping_final = json.loads(json.dumps(grouping, ensure_ascii=False))
    for qi, gq in enumerate(grouping_final.get("questions") or [], 1):
        gq["block_ids"] = list(final_blocks.get(qi, []))

    trace_doc = {
        "schema_version": 1,
        "method": "unique_ownership_ledger_v1",
        "summary": {**arb_info["summary"], **arb_info["arbiter_stats"]},
        "option_row_rule_stats": arb_info.get("option_row_rule_stats"),
        "blocks": arb_info["blocks"],
        "questions_delivery": delivery_trace,
    }
    (clean_dir / "ownership_trace.json").write_text(
        json.dumps(trace_doc, ensure_ascii=False, indent=2), encoding="utf8")

    reliability["conflict_blocks"] = arb_info["arbiter_stats"]["conflict_blocks"]
    reliability["ownership_transfers"] = arb_info["summary"]["ownership_changed_blocks"]
    reliability["ownership_changed_blocks"] = arb_info["summary"]["ownership_changed_blocks"]
    reliability["ownership_unassigned_blocks"] = arb_info["summary"]["final_unassigned_blocks"]
    reliability["adopted_blocks_total"] = sum(len(st["rec"].get("adopted") or []) for st in states)

    out = dict(experiment="service_sync",
               variant="ownership_resolved_delivery_v3",
               source_group=str(group_dir / "predictions.json"),
               reliability=reliability,
               tasks=[dict(task=task_id, images=list(images), questions=qs_out, grouping=grouping_final)])
    (clean_dir / "predictions.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf8")
    return out


# ---------------------------------------------------------------------------
# Stage 5: A1-68 conservative global duplicate-ink cleanup (no reference labels)
# ---------------------------------------------------------------------------

def _placements_for_frags(frags, pad=12, gap=12):
    frags = [dict(page=int(f["page"]), bbox=[int(round(v)) for v in f["bbox"]]) for f in frags]
    by = {}
    for f in frags:
        by.setdefault(f["page"], []).append(f)

    def ov(a0, a1, b0, b1):
        return min(a1, b1) - max(a0, b0) > 0

    panels = []
    for page in sorted(by):
        fs = by[page]
        n = len(fs)
        par = list(range(n))

        def find(i):
            while par[i] != i:
                par[i] = par[par[i]]
                i = par[i]
            return i

        for i in range(n):
            for j in range(i + 1, n):
                a = fs[i]["bbox"]
                b = fs[j]["bbox"]
                if ov(a[0], a[2], b[0], b[2]) or ov(a[1], a[3], b[1], b[3]):
                    ri, rj = find(i), find(j)
                    if ri != rj:
                        par[rj] = ri
        gs = {}
        for i in range(n):
            gs.setdefault(find(i), []).append(fs[i])
        for g in gs.values():
            panels.append(dict(page=page, frags=g, x0=min(f["bbox"][0] for f in g),
                               y0=min(f["bbox"][1] for f in g), x1=max(f["bbox"][2] for f in g),
                               y1=max(f["bbox"][3] for f in g)))
    panels.sort(key=lambda p: (p["page"], p["x0"], p["y0"]))
    pls = []
    cy = 0
    mx = 0
    for i, p in enumerate(panels):
        if i > 0:
            cy += gap
        mx = max(mx, p["x1"] - p["x0"])
        for f in p["frags"]:
            x0, y0, x1, y1 = f["bbox"]
            pls.append((p["page"], x0, y0, x1, y1, pad + x0 - p["x0"], pad + cy + y0 - p["y0"]))
        cy += p["y1"] - p["y0"]
    return pls, (mx + 2 * pad, cy + 2 * pad)


def _bbox_mask(blocks, shape, page):
    H, W = shape
    m = np.zeros((H, W), bool)
    for b in blocks:
        if b["page"] != page:
            continue
        x0, y0, x1, y1 = int(b["x0"]), int(b["y0"]), int(b["x1"]), int(b["y1"])
        m[max(0, y0):min(H, y1), max(0, x0):min(W, x1)] = True
    return m


def _local_block_mask(blocks, page, bx0, by0, bx1, by1):
    """Union of block rectangles clipped to a local component bbox."""
    m = np.zeros((max(0, by1 - by0), max(0, bx1 - bx0)), bool)
    if m.size == 0:
        return m
    for b in blocks:
        if b["page"] != page:
            continue
        x0 = max(bx0, int(b["x0"]))
        y0 = max(by0, int(b["y0"]))
        x1 = min(bx1, int(b["x1"]))
        y1 = min(by1, int(b["y1"]))
        if x1 > x0 and y1 > y0:
            m[y0 - by0:y1 - by0, x0 - bx0:x1 - bx0] = True
    return m


def _local_hit(C_local, blocks, page, bx0, by0, bx1, by1):
    if not blocks:
        return 0
    m = _local_block_mask(blocks, page, bx0, by0, bx1, by1)
    return int((C_local & m).sum()) if m.size else 0


def apply_global_duplicate_cleanup(work: Path, input_dir: Path, images: list[str], task_id: int = 1):
    """Read-only cross-question overlap audit (Stage 5, non-destructive).

    Ownership conflicts and cross-question bleed are resolved upstream by the
    unique ownership ledger (final_owner) and build_final_delivery. Letting a
    rule-based eraser override clean/VLM decisions previously destroyed valid ink.
    """
    clean_dir = work / "clean"
    pred_path = clean_dir / "predictions.json"
    pred = json.loads(pred_path.read_text(encoding="utf8"))
    t = next((x for x in pred.get("tasks", []) if x.get("task") == task_id), None)
    if t is None:
        raise RuntimeError("clean 结果中未找到任务")
    qs = t.get("questions") or []

    overlap_pairs = []
    for i in range(len(qs)):
        qi_num = str(qs[i].get("number") or "")
        fi = qs[i].get("fragments") or []
        for j in range(i + 1, len(qs)):
            qj_num = str(qs[j].get("number") or "")
            fj = qs[j].get("fragments") or []
            for a in fi:
                for b in fj:
                    if a.get("page") != b.get("page"):
                        continue
                    ax0, ay0, ax1, ay1 = a["bbox"]
                    bx0, by0, bx1, by1 = b["bbox"]
                    iw = max(0, min(ax1, bx1) - max(ax0, bx0))
                    ih = max(0, min(ay1, by1) - max(ay0, by0))
                    if iw > 0 and ih > 0:
                        overlap_pairs.append({
                            "q_a": qi_num, "q_b": qj_num, "page": a["page"],
                            "overlap_w": round(iw, 1), "overlap_h": round(ih, 1),
                            "overlap_area": round(iw * ih, 1),
                        })

    audit_dir = clean_dir / "dup_check"
    audit_dir.mkdir(parents=True, exist_ok=True)
    (audit_dir / "audit_only.json").write_text(json.dumps({
        "mode": "audit_only",
        "overlap_pairs_count": len(overlap_pairs),
        "overlapping_fragment_pairs": overlap_pairs[:200],
        "note": "归属冲突已在统一归属账本与交付构建阶段收敛；全局去重不再执行像素擦除。",
    }, ensure_ascii=False, indent=2), encoding="utf8")

    return dict(decisions=0, erase=0, review=0, changed_questions=[], changed_pixels=0,
                mode="audit_only", overlapping_fragment_pairs=len(overlap_pairs))
