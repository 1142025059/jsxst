"""Agent-style vision extraction strategy.

This mirrors the pure-agent experiment: no OCR, no reference annotations, only the
original page images plus a local Python "tool" that computes ink projection bands
and draws band indices on a copy of each page. A deepseek-flash vision agent then
classifies each page's content blocks (questions / section headers / continuation /
other) and selects ink-band ranges. The local side only converts the agent's chosen
bands into pixel bboxes and crops the pages; it never deletes or paints content.
"""
from __future__ import annotations

import base64
import http.client
import json
import os
import re
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ..config import DATA_DIR, ensure_runtime_env, get_env
from .common import (
    StrategyError,
    StrategyResult,
    deepseek_cost_cny,
    make_usage,
    token_counts,
)

DEEPSEEK_HOST = "api.deepseek.com"
DEEPSEEK_MODEL = "deepseek-flash"
MARGIN_PX = 72


def _font(size: int = 18):
    for path in (r"C:\Windows\Fonts\arial.ttf", r"C:\Windows\Fonts\msyh.ttc", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(path, size)
        except Exception:
            continue
    return ImageFont.load_default()


CN_NUM_MAP = {
    "一": "加试1", "二": "加试2", "三": "加试3", "四": "加试4", "五": "加试5",
    "六": "加试6", "七": "加试7", "八": "加试8", "九": "加试9", "十": "加试10",
}


def _clean_edge_artifacts(ink: np.ndarray, W: int, H: int) -> tuple[np.ndarray, list[list[int]]]:
    """Remove thin scan-border lines near page edges from the layout-detection mask.

    A 1-3px vertical scanner border spanning most of the page turns every row into
    "ink" and collapses all text bands into one page-high band. Only very thin,
    tall components hugging the left/right page edge are removed; body diagrams
    and table lines are untouched.
    """
    try:
        import cv2
    except Exception:
        return ink, []
    clean = ink.copy()
    artifacts: list[list[int]] = []
    n, labels, stats, _cent = cv2.connectedComponentsWithStats(ink.astype(np.uint8), 8)
    max_w = max(6, int(round(W * 0.012)))
    min_h = H * 0.25
    edge_pad = W * 0.03
    for i in range(1, n):
        x, y, w, h, _area = stats[i]
        near_edge = (x <= edge_pad) or (x + w >= W - edge_pad)
        if not near_edge or w > max_w or h < min_h:
            continue
        reg = clean[y:y + h, x:x + w]
        reg[labels[y:y + h, x:x + w] == i] = False
        artifacts.append([int(x), int(y), int(x + w), int(y + h)])
    return clean, artifacts


def _detect_columns(ink: np.ndarray, W: int) -> list[tuple[int, int]]:
    """Detect vertical-text columns separated by a full-height blank gutter."""
    col_has = ink.any(axis=0)
    runs: list[list[int]] = []
    st = None
    for x, v in enumerate(col_has):
        if v and st is None:
            st = x
        elif not v and st is not None:
            runs.append([st, x - 1])
            st = None
    if st is not None:
        runs.append([st, W - 1])
    if not runs:
        return [(0, W)]
    merged: list[list[int]] = [runs[0][:]]
    # Narrow newspaper gutters can be 12-25 px on 1600px-wide landscape pages.
    min_gap = max(10, int(W * 0.006))
    for r in runs[1:]:
        if r[0] - merged[-1][1] - 1 < min_gap:
            merged[-1][1] = r[1]
        else:
            merged.append(r[:])
    if len(merged) < 2:
        return [(0, W)]
    if any((r[1] - r[0] + 1) < W * 0.16 for r in merged):
        return [(0, W)]
    cuts = [0]
    for a, b in zip(merged, merged[1:]):
        cuts.append((a[1] + b[0]) // 2)
    cuts.append(W)
    return [(cuts[i], cuts[i + 1]) for i in range(len(cuts) - 1)]


def _column_bands(ink: np.ndarray, cx0: int, cx1: int, H: int) -> list[list[int]]:
    sub = ink[:, cx0:cx1]
    row = sub.sum(axis=1)
    ys = np.where(row > 0)[0]
    out: list[list[int]] = []
    if not len(ys):
        return out
    # Dense landscape layouts (small fonts / tight leading) need a smaller gap threshold.
    gap_thresh = max(3, int(round(H * 0.0045)))
    st = int(ys[0])
    prev = int(ys[0])
    for y in list(ys[1:]) + [None]:
        if y is not None and int(y) - prev < gap_thresh:
            prev = int(y)
            continue
        if prev - st + 1 >= 4:
            band_ink = sub[st:prev + 1]
            xs = np.where(band_ink.any(axis=0))[0]
            if len(xs):
                out.append([st, prev + 1, int(xs.min()) + cx0, int(xs.max()) + 1 + cx0])
        if y is not None:
            st = int(y)
            prev = int(y)
    return out


def _detect_figure_boxes(ink: np.ndarray, W: int, H: int) -> list[list[int]]:
    """Find tall, wide ink components (floating geometry figures) that can bridge text rows."""
    try:
        import cv2
    except Exception:
        return []
    n, _labels, stats, _cent = cv2.connectedComponentsWithStats(ink.astype(np.uint8), 8)
    min_h = max(60, int(H * 0.03))
    boxes: list[list[int]] = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        # Only right-margin floating figures (e.g. geometry sketches beside text rows);
        # large formulas in the body are not figures and must not be split out.
        if h < min_h or w < 45 or w > W * 0.35 or x < W * 0.70 or area < 250:
            continue
        # include nearby axis labels / small detached parts of the same figure
        ex0, ey0 = max(0, int(x) - 55), max(0, int(y) - 25)
        ex1, ey1 = min(W, int(x + w) + 65), min(H, int(y + h) + 30)
        reg = ink[ey0:ey1, ex0:ex1]
        ys, xs = np.where(reg)
        if len(xs):
            boxes.append([ex0 + int(xs.min()), ey0 + int(ys.min()),
                          ex0 + int(xs.max()) + 1, ey0 + int(ys.max()) + 1])
    # merge overlapping figure boxes
    merged: list[list[int]] = []
    for b in sorted(boxes, key=lambda t: (t[1], t[0])):
        placed = False
        for m in merged:
            if not (b[2] < m[0] - 8 or b[0] > m[2] + 8 or b[3] < m[1] - 8 or b[1] > m[3] + 8):
                m[0], m[1] = min(m[0], b[0]), min(m[1], b[1])
                m[2], m[3] = max(m[2], b[2]), max(m[3], b[3])
                placed = True
                break
        if not placed:
            merged.append(b[:])
    return merged


def _split_figure_bridged_bands(ink: np.ndarray, bands: list[list[int]], w: int,
                                 figures: list[list[int]], H: int) -> list[list[int]]:
    """Split a merged band (e.g. option line + next question bridged by a right-side figure)
    into text-row bands using only text ink; figure pixels are handled separately."""
    if not figures or not bands:
        return bands
    heights = sorted(b[1] - b[0] for b in bands)
    med = heights[len(heights) // 2] if heights else 30
    out: list[list[int]] = []
    gap = max(4, int(round(H * 0.002)))
    for b in bands:
        y0, y1 = b[0], b[1]
        ov = False
        for fx0, fy0, fx1, fy1 in figures:
            oy = min(y1, fy1) - max(y0, fy0)
            if oy > 0 and (y1 - y0) > max(70, med * 2.2) and oy >= 0.5 * min(y1 - y0, fy1 - fy0):
                ov = True
                break
        if not ov:
            out.append(b)
            continue
        mask = ink.copy()
        for fx0, fy0, fx1, fy1 in figures:
            mask[max(0, fy0):min(H, fy1), max(0, fx0):min(w, fx1)] = False
        sub = mask[y0:y1, :]
        ys = np.where(sub.any(axis=1))[0]
        if not len(ys):
            out.append(b)
            continue
        st = prev = int(ys[0])
        runs: list[tuple[int, int]] = []
        for y in list(ys[1:]) + [None]:
            if y is not None and int(y) - prev < gap:
                prev = int(y)
                continue
            if prev - st + 1 >= 4:
                runs.append((y0 + st, y0 + prev + 1))
            if y is not None:
                st = prev = int(y)
        if len(runs) <= 1:
            # no textual rows separated inside this band; keep original
            if not runs:
                out.append(b)
            else:
                t0, t1 = runs[0]
                reg = sub[t0 - y0:t1 - y0]
                xs = np.where(reg.any(axis=0))[0]
                if len(xs):
                    out.append([t0, t1, int(xs.min()), int(xs.max()) + 1])
                else:
                    out.append(b)
            continue
        for t0, t1 in runs:
            reg = sub[t0 - y0:t1 - y0]
            xs = np.where(reg.any(axis=0))[0]
            if len(xs):
                out.append([t0, t1, int(xs.min()), int(xs.max()) + 1])
    return out


def _build_band_guides(im: Image.Image, page_no: int, col_data: list[dict[str, Any]],
                       out_dir: Path) -> list[Path]:
    """For dense/multi-column pages: one readable strip per ink band with a big label."""
    paths: list[Path] = []
    font = _font(22)
    left = 98
    pad = 6
    for cd in col_data:
        bands = cd["bands"]
        if not bands:
            continue
        cx0, cx1 = cd["x"]
        col_w = cx1 - cx0
        rows: list[tuple[str, Image.Image]] = []
        for bi, b in enumerate(bands):
            label = f"c{cd['col']}b{bi}"
            strip = im.crop((cx0, b[0], cx1, b[1]))
            rows.append((label, strip))
        total_h = sum(max(28, strip.height) + pad for _, strip in rows) + pad
        sheet = Image.new("RGB", (left + col_w + pad, total_h), "white")
        dr = ImageDraw.Draw(sheet)
        y = pad
        for label, strip in rows:
            rh = max(28, strip.height)
            dr.text((5, y + max(0, (rh - 22) // 2)), label, fill=(205, 0, 0), font=font)
            dr.line([(left - 8, y + rh // 2), (left - 2, y + rh // 2)], fill=(230, 30, 30), width=2)
            sheet.paste(strip, (left, y + (rh - strip.height) // 2))
            dr.line([(0, y + rh + pad // 2), (sheet.width - 1, y + rh + pad // 2)], fill=(225, 225, 225), width=1)
            y += rh + pad
        out = out_dir / f"page{page_no:04d}_col{cd['col']}_bands.jpg"
        sheet.save(out, "JPEG", quality=92)
        paths.append(out)
    return paths


def _prepare_page(page_path: Path, page_no: int, out_path: Path) -> dict[str, Any]:
    im = Image.open(page_path).convert("RGB")
    W, H = im.size
    raw_ink = np.array(im.convert("L")) < 200
    ink, artifacts = _clean_edge_artifacts(raw_ink, W, H)
    cols = _detect_columns(ink, W)
    multi = len(cols) > 1
    col_data: list[dict[str, Any]] = []
    min_center_gap = 999.0
    figures: list[list[int]] = []
    if not multi:
        figures = _detect_figure_boxes(ink, W, H)
    for ci, (cx0, cx1) in enumerate(cols):
        bands = _column_bands(ink, cx0, cx1, H)
        if not multi and figures:
            bands = _split_figure_bridged_bands(ink, bands, W, figures, H)
        col_data.append({"col": ci, "x": [cx0, cx1], "bands": bands})
        centers = [(b[0] + b[1]) / 2 for b in bands]
        for a, b in zip(centers, centers[1:]):
            min_center_gap = min(min_center_gap, b - a)

    # Annotate a copy with a left margin so band labels never cover page content.
    canvas = Image.new("RGB", (W + MARGIN_PX, H), "white")
    canvas.paste(im, (MARGIN_PX, 0))
    dr = ImageDraw.Draw(canvas)
    font = _font(18)
    for cd in col_data:
        ci = cd["col"]
        for bi, b in enumerate(cd["bands"]):
            cy = (b[0] + b[1]) // 2
            label = f"c{ci}b{bi}" if multi else f"b{bi}"
            dr.line([(MARGIN_PX - 18, cy), (MARGIN_PX, cy)], fill=(230, 30, 30), width=3)
            dr.text((3, cy - 10), label, fill=(210, 0, 0), font=font)
            dr.line([(MARGIN_PX + cd["x"][0], b[0]), (MARGIN_PX + cd["x"][1] - 1, b[0])],
                    fill=(120, 190, 255), width=1)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, "JPEG", quality=90)

    # Dense landscape / multi-column pages: labels on the full page overlap, so use
    # per-column band strip sheets (one readable row per band) as an extra tool view.
    guides: list[Path] = []
    use_guides = multi or min_center_gap < 18
    if use_guides:
        guides = _build_band_guides(im, page_no, col_data, out_path.parent)
    prep = {"page": page_no, "width": W, "height": H, "multi": multi,
            "columns": col_data, "annotated": out_path, "original": page_path,
            "guides": guides, "use_guides": use_guides, "figures": figures,
            "artifacts": artifacts, "ink": raw_ink, "clean_ink": ink,
            "rgb": im}
    prep["call_images"] = ([page_path] + guides) if use_guides else [out_path]
    return prep


def _bands_text(prep: dict[str, Any]) -> str:
    multi = prep["multi"]
    parts: list[str] = []
    for cd in prep["columns"]:
        lines = []
        for bi, b in enumerate(cd["bands"]):
            label = f"c{cd['col']}b{bi}" if multi else f"b{bi}"
            lines.append(f"  {label}: y[{b[0]},{b[1]}] x[{b[2]},{b[3]}]")
        if not lines:
            continue
        header = f"Column {cd['col']} (x {cd['x'][0]}..{cd['x'][1]}):" if multi else "墨迹带 [y0,y1,x0,x1]:"
        parts.append(header + "\n" + "\n".join(lines))
    return "\n".join(parts)


def _page_prompt(prep: dict[str, Any]) -> str:
    pi = prep["page"]
    multi = prep["multi"]
    if prep.get("use_guides"):
        intro = (
            f"附件共 {len(prep.get('call_images') or [])} 张图：第 1 张是第 {pi} 页原始页面图"
            f"（页面尺寸 {prep['width']}x{prep['height']}）；随后依次是各栏的墨迹带清单图，"
            "清单图每一行左侧红字是墨迹带编号（如 c0b3），右侧是该带在原页上的实际像素内容条。"
            "请结合原图和清单图逐行判断每个墨迹带属于哪道题/标题/续片，再用 col + band_start/band_end 引用。"
        )
    else:
        intro = (
            f"附件是第 {pi} 页原图（页面尺寸 {prep['width']}x{prep['height']}）。"
            f"图片左侧 {MARGIN_PX}px 是白色标注边距，上面用红色刻度标出了墨迹带编号；原图内容未被遮挡。"
        )
    if multi:
        layout_hint = (
            "本页检测到多栏：墨迹带按列编号为 c{列号}b{带号}（例如 c0b0、c1b2）。"
            "请按真实阅读顺序输出内容块：先 Column 0 从上到下，再 Column 1 从上到下，再后续列；"
            "每个 fragment 必须填写 col（列号，从 0 开始）以及该列内的 band_start/band_end。"
        )
        frag_example = f'{{"page":{pi},"col":0,"band_start":0,"band_end":0}}'
    else:
        layout_hint = "本页为单栏：墨迹带编号 b0,b1,...；fragment 的 col 固定为 0。"
        frag_example = f'{{"page":{pi},"col":0,"band_start":0,"band_end":0,"x0":0,"x1":0}}'
    return f"""你是试卷题目切分 Agent。{intro}{layout_hint}
请按阅读顺序把本页划分为若干连续内容块并分类：
- kind="question"：一道以印刷题号开头的题目（包含它的题干/选项/小问/配图，直到下一题或下一个大题标题前）；printed_number 填图上印刷的题号（如 "1"）；summary 用一句中文简述该题。
  特别注意：如果整页/整道大题使用中文序号作为题目编号，例如“一、（本题满分40分）…”“二、（本题满分40分）…”，请视为 question 并规范题号为“加试1”“加试2”…，不要当作 section_header，也不要以“没有阿拉伯数字”为由跳过。
- kind="continuation"：承接上一页或上一栏未结束题目的续片（没有印刷题号，例如剩余选项/配图/小问）；没有则不要输出。跨栏排版中，如果某栏顶部没有题号而是上一栏题目的继续，请用 continuation 并填当前栏的 col/band。
- kind="section_header"：大题标题及其说明（例如“一、单选题…”“二、多选题…”“三、填空题…”“四、解答题…”；这类标题只有“一、选择题”等题型说明，后面不是“(本题满分…)”的独立题目）。
- kind="other"：页眉、页脚、页码、考生须知、空白等。
用墨迹带编号表示 y 范围：band_start 到 band_end（含端点）。要求：
1. 大题标题不是题目，不能归入任何 question；每道题必须包含它第一行到最后一行所在的全部墨迹带，不能漏带或错带；
2. 题号按图上实际印刷数字填写，不要自行重编号；
3. 跨栏题目在同一题的 fragments 里放多个片段（各自填对应 col/band）；顶部承接上一栏/上一页的续片用 kind="continuation"；
4. 多栏片段由本地按墨迹带表取该栏实际 x 范围；单栏片段请填 x0/x1（原图像素坐标），不确定时可省略。
{_bands_text(prep)}

只输出严格 JSON：{{"blocks":[{{"kind":"question|section_header|continuation|other","printed_number":"","fragments":[{frag_example}],"summary":""}}]}}，不要 Markdown。"""


def _repair_prompt(preps: list[dict[str, Any]], current: list[dict[str, Any]], issue: str) -> str:
    tables = []
    for prep in preps:
        tables.append(f"=== Page {prep['page']} (size {prep['width']}x{prep['height']}) ===\n{_bands_text(prep)}")
    return f"""你是试卷切分 Agent，进入自检修正轮。下面附上每页原图/墨迹带清单图、每页墨迹带表，以及一轮提取结果。
一轮结果存在问题：{issue}
请检查并修正：大题标题是否被误当成题目、是否漏题/重复题号/跳号、跨页续片是否归入上一题、每道题的 band_start/band_end 是否覆盖该题全部墨迹带。
只输出严格 JSON：{{"pages":[{{"page":1,"blocks":[{{"kind":"question|section_header|continuation|other","printed_number":"","fragments":[{{"page":1,"col":0,"band_start":0,"band_end":0,"x0":0,"x1":0}}],"summary":""}}]}}]}}，不要 Markdown。
--- 墨迹带表 ---
{chr(10).join(tables)}
--- 一轮结果 ---
{json.dumps({"questions": current}, ensure_ascii=False)}"""


def _call_chat(messages: list[dict[str, Any]], max_tokens: int = 4096) -> dict[str, Any]:
    """Call deepseek-flash chat completion with up to 2 attempts; return parsed JSON + usage."""
    key = get_env("DEEPSEEK_API_KEY")
    if not key:
        raise StrategyError("缺少 DEEPSEEK_API_KEY，无法运行 Agent 策略")
    body = {
        "model": DEEPSEEK_MODEL,
        "messages": messages,
        "temperature": 0,
        "max_tokens": max_tokens,
        "stream": False,
        "thinking": {"type": "disabled"},
        "response_format": {"type": "json_object"},
    }
    payload = json.dumps(body, ensure_ascii=False).encode("utf-8")
    usage_all: dict[str, Any] = {}
    errors: list[str] = []
    calls = 0
    seconds = 0.0
    reported_models: set[str] = set()
    last_exc: Exception | None = None
    for attempt in range(2):
        t0 = time.perf_counter()
        calls += 1
        conn = None
        try:
            conn = http.client.HTTPSConnection(DEEPSEEK_HOST, timeout=240)
            conn.request("POST", "/chat/completions", payload, {
                "Content-Type": "application/json",
                "Authorization": "Bearer " + key,
            })
            resp = conn.getresponse()
            raw = resp.read().decode("utf-8", "replace")
            elapsed = time.perf_counter() - t0
            seconds += elapsed
            try:
                data = json.loads(raw)
            except Exception:
                data = {}
            if resp.status != 200:
                err = (data.get("error") or {}).get("message") if isinstance(data, dict) else ""
                raise RuntimeError(f"HTTP {resp.status}: {err or raw[:200]}")
            usage = data.get("usage") or {}
            for k, v in usage.items():
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    usage_all[k] = int(usage_all.get(k, 0)) + int(v)
            if data.get("model"):
                reported_models.add(str(data.get("model")))
            choice = (data.get("choices") or [{}])[0]
            msg = choice.get("message") or {}
            txt = (msg.get("content") or "").strip()
            if not txt:
                raise RuntimeError(f"empty content (finish={choice.get('finish_reason')})")
            txt_clean = re.sub(r"^```(?:json)?\s*", "", txt)
            txt_clean = re.sub(r"\s*```$", "", txt_clean)
            parsed = json.loads(txt_clean)
            return {
                "json": parsed, "raw": txt, "usage": usage_all, "calls": calls,
                "seconds": seconds, "errors": errors,
                "reported_models": sorted(reported_models),
            }
        except Exception as exc:
            last_exc = exc
            errors.append(f"{type(exc).__name__}: {exc}")
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass
            if attempt == 0:
                time.sleep(1.0)
    raise StrategyError(f"Agent LLM 调用失败: {last_exc}", []) from last_exc


def _call_agent(content_blocks: list[dict[str, Any]], max_tokens: int = 4096) -> dict[str, Any]:
    return _call_chat([{"role": "user", "content": content_blocks}], max_tokens=max_tokens)


def _fragment_bbox(frag: dict[str, Any], prep: dict[str, Any]) -> dict[str, Any] | None:
    pi = prep["page"]
    W, H = prep["width"], prep["height"]
    try:
        col = int(frag.get("col", 0) or 0)
    except Exception:
        col = 0
    if col < 0 or col >= len(prep["columns"]):
        col = 0
    cd = prep["columns"][col]
    bands = cd["bands"]
    if not bands:
        return None
    try:
        s = int(frag.get("band_start"))
        e = int(frag.get("band_end"))
    except Exception:
        return None
    s = max(0, min(len(bands) - 1, s))
    e = max(s, min(len(bands) - 1, e))
    y0 = bands[s][0]
    y1 = bands[e][1]
    # x range: deterministic union of the selected bands' ink extents (bands already
    # live inside one detected column). The model only decides y/band membership.
    x0 = min(bands[j][2] for j in range(s, e + 1))
    x1 = max(bands[j][3] for j in range(s, e + 1))
    x0 = max(0, min(W - 1, x0))
    x1 = max(x0 + 1, min(W, x1))
    return {"page": pi, "col": col, "bbox_px": [int(x0), int(y0), int(x1), int(y1)], "bbox": [int(x0), int(y0), int(x1), int(y1)]}


def _attach_figures(fb: dict[str, Any], prep: dict[str, Any]) -> list[dict[str, Any]]:
    """Attach a floating figure to the question whose text bands it overlaps; keep it as
    its own rectangle so neighbouring option lines are never pulled into the crop."""
    if prep.get("multi") or not prep.get("figures"):
        return []
    pi = prep["page"]
    qy0, qy1 = fb["bbox_px"][1], fb["bbox_px"][3]
    qh = max(1, qy1 - qy0)
    out: list[dict[str, Any]] = []
    for fx0, fy0, fx1, fy1 in prep["figures"]:
        oy = min(qy1, fy1) - max(qy0, fy0)
        if oy <= 0:
            continue
        fh = max(1, fy1 - fy0)
        if oy / max(1, min(qh, fh)) >= 0.30:
            box = [int(fx0), int(fy0), int(fx1), int(fy1)]
            out.append({"page": pi, "col": fb.get("col"), "bbox_px": box[:], "bbox": box[:],
                        "source": "figure"})
    return out


def _merge_same_page_overlapping(frags: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Merge same-page fragments whose vertical ranges overlap (e.g. text + beside-figure)."""
    by_page: dict[int, list[dict[str, Any]]] = {}
    for f in frags:
        by_page.setdefault(int(f["page"]), []).append(dict(f))
    out: list[dict[str, Any]] = []
    for pg in sorted(by_page):
        arr = by_page[pg]
        changed = True
        while changed:
            changed = False
            for i in range(len(arr)):
                for j in range(i + 1, len(arr)):
                    a, b = arr[i], arr[j]
                    ax0, ay0, ax1, ay1 = a["bbox_px"]
                    bx0, by0, bx1, by1 = b["bbox_px"]
                    oy = max(0, min(ay1, by1) - max(ay0, by0))
                    ox = max(0, min(ax1, bx1) - max(ax0, bx0))
                    mh = min(max(1, ay1 - ay0), max(1, by1 - by0))
                    mw = min(max(1, ax1 - ax0), max(1, bx1 - bx0))
                    if oy / mh >= 0.30 and ox / mw >= 0.30:
                        box = [int(min(ax0, bx0)), int(min(ay0, by0)),
                               int(max(ax1, bx1)), int(max(ay1, by1))]
                        arr[i] = {"page": pg, "col": a.get("col") or b.get("col"),
                                  "bbox_px": box, "bbox": box[:], "source": "merged"}
                        arr.pop(j)
                        changed = True
                        break
                if changed:
                    break
        out.extend(arr)
    out.sort(key=lambda f: (int(f["page"]), f["bbox_px"][1], f["bbox_px"][0]))
    return out


def _dedupe_frags(frags: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen = set()
    out = []
    for f in frags:
        key = (f.get("page"), tuple(f.get("bbox_px") or []))
        if key in seen:
            continue
        seen.add(key)
        out.append(f)
    return out


def _apply_blocks(all_blocks: list[dict[str, Any]], preps_by_page: dict[int, dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Convert agent blocks to questions. Returns (questions, rejected_notes)."""
    questions: list[dict[str, Any]] = []
    last: dict[str, Any] | None = None
    rejected: list[str] = []
    for pb in all_blocks:
        pi = int(pb.get("page") or 0)
        prep = preps_by_page.get(pi)
        if prep is None:
            continue
        for b in pb.get("blocks") or []:
            kind = str(b.get("kind") or "").strip().lower()
            raw_num = str(b.get("printed_number") or "").strip()
            num = re.sub(r"[^0-9A-Za-z\u4e00-\u9fff]", "", raw_num)
            if num in CN_NUM_MAP:
                num = CN_NUM_MAP[num]
            frags = []
            for f in b.get("fragments") or []:
                fb = _fragment_bbox(f, prep)
                if fb:
                    frags.append(fb)
                    frags.extend(_attach_figures(fb, prep))
            frags = _merge_same_page_overlapping(_dedupe_frags(frags))
            if not frags:
                continue
            if kind == "continuation":
                if last is not None:
                    last["fragments"] = _merge_same_page_overlapping(
                        _dedupe_frags(last["fragments"] + frags)
                    )
                else:
                    rejected.append(f"p{pi}: continuation without previous question")
            elif kind == "question":
                if not num:
                    rejected.append(f"p{pi}: question without printed_number")
                    continue
                q = {
                    "number": num,
                    "fragments": frags,
                    "summary": str(b.get("summary") or "").strip(),
                }
                questions.append(q)
                last = q
    return questions, rejected


def _numbers_ok(questions: list[dict[str, Any]]) -> tuple[bool, str]:
    nums = [str(q["number"]) for q in questions]
    if not nums:
        return False, "未识别到任何题目"
    if len(set(nums)) != len(nums):
        return False, f"题号重复: {nums}"
    ints = sorted(int(n) for n in nums if re.fullmatch(r"\d+", n))
    extras = [n for n in nums if not re.fullmatch(r"\d+", n)]
    if ints and ints != list(range(1, len(ints) + 1)):
        return False, f"数字题号不连续: {ints}"
    if not ints and not extras:
        return False, "未识别到有效题号"
    # Mixed labels (e.g. 1..11 + 加试1..4) are valid as long as every label is unique.
    return True, ""


def _render_review_overlay(prep: dict[str, Any], questions: list[dict[str, Any]], out_path: Path) -> Path:
    im = prep["rgb"].copy()
    dr = ImageDraw.Draw(im)
    colors = [(220, 35, 35), (25, 110, 220), (20, 155, 70), (180, 60, 190), (220, 130, 20), (0, 155, 160)]
    fnt = _font(18)
    seen_boxes: dict[tuple[int, ...], int] = {}
    for qi, q in enumerate(questions):
        for fi, frag in enumerate(q.get("fragments") or []):
            if int(frag.get("page") or 0) != int(prep["page"]):
                continue
            b = [int(round(v)) for v in frag["bbox_px"]]
            color = colors[qi % len(colors)]
            dr.rectangle(b, outline=color, width=4)
            label = f"qid={qi} f{fi} no={q.get('number','')}"
            key = tuple(b)
            off = seen_boxes.get(key, 0)
            seen_boxes[key] = off + 1
            tx, ty = b[0] + 3, min(max(3, b[1] + 3 + off * 26), im.height - 28)
            tw = int(dr.textlength(label, font=fnt))
            dr.rectangle([tx, ty, tx + tw + 8, ty + 24], fill=(255, 255, 255), outline=color, width=2)
            dr.text((tx + 4, ty + 1), label, fill=color, font=fnt)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    im.save(out_path, "JPEG", quality=88)
    return out_path


def _render_zoom_with_ruler(prep: dict[str, Any], bbox: list[int], out_path: Path) -> Path:
    im = prep["rgb"]
    W, H = im.size
    x0, y0, x1, y1 = [int(round(v)) for v in bbox]
    x0, x1 = max(0, min(W - 1, x0)), max(x0 + 1, min(W, x1))
    y0, y1 = max(0, min(H - 1, y0)), max(y0 + 1, min(H, y1))
    crop = im.crop((x0, y0, x1, y1))
    cw, ch = crop.size
    scale = 1.0
    if cw < 650:
        scale = min(2.0, 900.0 / max(1, cw))
    if cw * scale > 1300:
        scale = 1300.0 / cw
    rw, rh = max(1, int(round(cw * scale))), max(1, int(round(ch * scale)))
    crop = crop.resize((rw, rh), Image.LANCZOS)
    left, top = 82, 44
    canvas = Image.new("RGB", (rw + left + 8, rh + top + 8), "white")
    canvas.paste(crop, (left, top))
    dr = ImageDraw.Draw(canvas)
    fnt = _font(16)
    step_y = 20 if rh <= 900 else 40
    first = ((y0 + step_y - 1) // step_y) * step_y
    for oy in range(first, y1, step_y):
        py = top + int(round((oy - y0) * scale))
        dr.line([(left - 4, py), (left + rw, py)], fill=(240, 170, 170), width=1)
        dr.text((4, py - 9), f"y{oy}", fill=(180, 20, 20), font=fnt)
    step_x = 100
    firstx = ((x0 + step_x - 1) // step_x) * step_x
    for ox in range(firstx, x1, step_x):
        px = left + int(round((ox - x0) * scale))
        dr.line([(px, top - 4), (px, top + rh)], fill=(180, 200, 245), width=1)
        dr.text((px - 16, 8), f"x{ox}", fill=(25, 70, 170), font=fnt)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, "JPEG", quality=90)
    return out_path


def _split_lines_in_bbox(prep: dict[str, Any], bbox: list[int]) -> list[dict[str, int]]:
    ink = prep.get("clean_ink")
    if ink is None:
        return []
    H, W = ink.shape
    x0, y0, x1, y1 = [int(round(v)) for v in bbox]
    x0, x1 = max(0, min(W, x0)), max(x0 + 1, min(W, x1))
    y0, y1 = max(0, min(H, y0)), max(y0 + 1, min(H, y1))
    sub = ink[y0:y1, x0:x1]
    rows = sub.any(axis=1)
    ys = np.where(rows)[0]
    if not len(ys):
        return []
    runs: list[dict[str, int]] = []
    st = prev = int(ys[0])
    for y in list(ys[1:]) + [None]:
        if y is not None and int(y) - prev < 3:
            prev = int(y)
            continue
        if prev - st + 1 >= 3:
            reg = sub[st:prev + 1]
            xs = np.where(reg.any(axis=0))[0]
            if len(xs):
                runs.append({"y0": y0 + st, "y1": y0 + prev + 1,
                             "x0": x0 + int(xs.min()), "x1": x0 + int(xs.max()) + 1})
        if y is not None:
            st = prev = int(y)
        if len(runs) > 80:
            break
    return runs


def _questions_on_page_text(questions: list[dict[str, Any]], page_no: int) -> str:
    lines = []
    for qi, q in enumerate(questions):
        for fi, frag in enumerate(q.get("fragments") or []):
            if int(frag.get("page") or 0) == page_no:
                lines.append(
                    f"  qid={qi} frag={fi} number={q.get('number','')} "
                    f"bbox={[int(round(v)) for v in frag['bbox_px']]} summary={q.get('summary','')[:60]}"
                )
    return "\n".join(lines) if lines else "  （当前没有框，需检查本页是否漏题）"


def _review_prompt(preps: list[dict[str, Any]], questions: list[dict[str, Any]],
                   rejected: list[str]) -> str:
    page_rows = []
    for prep in preps:
        page_rows.append(
            f"Page {prep['page']} ({prep['width']}x{prep['height']}), "
            f"artifacts={prep.get('artifacts') or []}:\n{_questions_on_page_text(questions, prep['page'])}"
        )
    dup_notes = []
    for qi, qa in enumerate(questions):
        fa = (qa.get("fragments") or [{}])[0]
        if not fa:
            continue
        ba = [int(round(v)) for v in fa.get("bbox_px", [0, 0, 0, 0])]
        for qj in range(qi + 1, len(questions)):
            fb0 = (questions[qj].get("fragments") or [{}])[0]
            if not fb0 or int(fb0.get("page") or 0) != int(fa.get("page") or 0):
                continue
            bb = [int(round(v)) for v in fb0.get("bbox_px", [0, 0, 0, 0])]
            ix = max(0, min(ba[2], bb[2]) - max(ba[0], bb[0]))
            iy = max(0, min(ba[3], bb[3]) - max(ba[1], bb[1]))
            inter = ix * iy
            amin = max(1, min((ba[2] - ba[0]) * (ba[3] - ba[1]), (bb[2] - bb[0]) * (bb[3] - bb[1])))
            if inter / amin >= 0.85:
                dup_notes.append(
                    f"  qid={qi} no={qa.get('number')} 与 qid={qj} no={questions[qj].get('number')} "
                    f"框几乎完全重叠（page {fa.get('page')} bbox={ba}）"
                )
    dup_text = ""
    if dup_notes:
        dup_text = (
            "\n【重点警告：检测到重复框】以下不同 qid 共享几乎相同 bbox，通常是合并 band 被重复分给两题。"
            "请用 set_bbox 分别把各 qid 修正到各自题目的真实范围（必要时改 number），不要再用 add_question 追加重复题：\n"
            + "\n".join(dup_notes[:12]) + "\n"
        )
    return f"""你是试卷切题布局审查 Agent。附件依次是每页原图上叠加的当前切题框：
彩色矩形标签为 "qid=状态索引 f片段号 no=印刷题号"。
注意：qid 是 0 起始的状态索引，不一定等于印刷题号，调用工具必须使用标签/下表里的 qid，不要凭印刷题号猜 qid。

当前提取状态：
{chr(10).join(page_rows)}
rejected={rejected[:12]}
{dup_text}
请逐页检查是否存在以下明确问题：
1. 某题框包含了相邻题目的第一行/题干/选项（例如印刷第13题框底部包含下一题 "14." 的首行）；
2. 某题框顶部包含大题标题（如“一、选择题”），或 Q1 框混入 section header；
3. 某题框覆盖整页/大段空白/重复配图；
4. 某页有题目未被任何框覆盖（漏题，尤其是使用“一、（本题满分40分）…”这种中文序号题目）；
5. 某题号标错（例如把第13题标成14，同时第14题被合并进同一框）。

可用工具（每次只输出一个工具调用 JSON，不要一次多个）：
- 放大查看：{{"tool":"zoom","args":{{"page":3,"bbox":[x0,y0,x1,y1]}}}} → 返回带 x/y 坐标刻度的放大图
- 查看框内行切分：{{"tool":"split_lines","args":{{"page":3,"bbox":[x0,y0,x1,y1]}}}} → 返回墨迹行区间列表
- 修改某个片段 bbox（可选同时纠正题号）：{{"tool":"set_bbox","args":{{"qid":12,"frag_idx":0,"bbox":[x0,y0,x1,y1],"number":"13"}}}}
- 替换一道题的全部片段：{{"tool":"set_fragments","args":{{"qid":12,"fragments":[{{"page":3,"bbox":[x0,y0,x1,y1]}}]}}}}
- 新增漏掉的题：{{"tool":"add_question","args":{{"number":"14","page":2,"bbox":[x0,y0,x1,y1],"summary":""}}}}
- 删除重复的题（确认另一个 qid 保留后才用）：{{"tool":"delete_question","args":{{"qid":12}}}}
- 完成审查：{{"tool":"finish","args":{{"notes":"..."}}}}

修正要求：
- 只在有明确视觉问题时调用修改工具；确认主要问题修完就尽快 finish，不要无意义反复 zoom。
- 坐标必须是原图像素坐标；修改前建议先 zoom 或 split_lines 确认边界。
- 同题多片段若 y 重叠，用 set_fragments 合并成 union bbox；跨页片段保留多片段。
- 中文序号题（如“一、（本题满分40分）…”）可标记为 number="加试1" 等；section header（如“一、选择题”）不要当题目。
- 新增题目前先检查该题号是否已存在；若框覆盖两题，应把一个框改为前一题号并缩到上半，再新增后一题，严禁新增重复题号。

输出严格 JSON：{{"thought":"一句判断","tool":"zoom|split_lines|set_bbox|set_fragments|add_question|finish","args":{{...}}}}。"""


def _agent_review(preps: list[dict[str, Any]], questions: list[dict[str, Any]],
                  rejected: list[str], work: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """True multi-turn tool loop: inspect overlay pages, call tools, correct bboxes."""
    review_dir = work / "review"
    review_dir.mkdir(parents=True, exist_ok=True)
    overlay_paths = []
    for prep in preps:
        overlay_paths.append(_render_review_overlay(
            prep, questions, review_dir / f"page{prep['page']:04d}_overlay.jpg"
        ))
    content: list[dict[str, Any]] = [{"type": "text", "text": _review_prompt(preps, questions, rejected)}]
    for p in overlay_paths:
        b64 = base64.b64encode(Path(p).read_bytes()).decode("ascii")
        content.append({"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + b64}})
    messages: list[dict[str, Any]] = [{"role": "user", "content": content}]

    usage_all: dict[str, Any] = {}
    calls = 0
    seconds = 0.0
    models: set[str] = set()
    errors: list[str] = []
    actions: list[dict[str, Any]] = []
    max_steps = 6
    state = questions
    for step in range(max_steps):
        try:
            res = _call_chat(messages, max_tokens=2048)
        except Exception as exc:
            errors.append(f"{type(exc).__name__}: {exc}")
            break
        calls += int(res.get("calls") or 0)
        seconds += float(res.get("seconds") or 0.0)
        models.update(res.get("reported_models") or [])
        for k, v in (res.get("usage") or {}).items():
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                usage_all[k] = int(usage_all.get(k, 0)) + int(v)
        messages.append({"role": "assistant", "content": res.get("raw") or json.dumps(res["json"], ensure_ascii=False)})
        obj = res["json"] if isinstance(res["json"], dict) else {}
        tool = str(obj.get("tool") or "").strip().lower()
        args = obj.get("args") if isinstance(obj.get("args"), dict) else {}
        actions.append({"step": step, "tool": tool, "args": args, "thought": str(obj.get("thought") or "")[:200]})
        reply_text = ""
        reply_img: Path | None = None
        try:
            if tool == "finish":
                break
            elif tool == "zoom":
                pi = int(args.get("page") or 0)
                prep = next((p for p in preps if int(p["page"]) == pi), None)
                bbox = args.get("bbox")
                if prep is None or not isinstance(bbox, list) or len(bbox) != 4:
                    reply_text = "zoom 参数错误：需要有效 page 和 bbox=[x0,y0,x1,y1]"
                else:
                    reply_img = _render_zoom_with_ruler(prep, bbox, review_dir / f"zoom_p{pi}_{step}.jpg")
                    reply_text = f"zoom 返回：page={pi} bbox={[int(round(v)) for v in bbox]}，图中左侧/顶部红蓝刻度为原图像素坐标。"
            elif tool == "split_lines":
                pi = int(args.get("page") or 0)
                prep = next((p for p in preps if int(p["page"]) == pi), None)
                bbox = args.get("bbox")
                if prep is None or not isinstance(bbox, list) or len(bbox) != 4:
                    reply_text = "split_lines 参数错误：需要有效 page 和 bbox"
                else:
                    runs = _split_lines_in_bbox(prep, bbox)
                    reply_text = "split_lines 返回框内墨迹行：\n" + json.dumps(runs, ensure_ascii=False)
            elif tool == "set_bbox":
                qi = int(args.get("qid"))
                fi = int(args.get("frag_idx", 0) or 0)
                bbox = args.get("bbox")
                if qi < 0 or qi >= len(state) or not isinstance(bbox, list) or len(bbox) != 4:
                    reply_text = "set_bbox 参数错误：qid 无效或 bbox 不是4个数"
                else:
                    frags = state[qi].setdefault("fragments", [])
                    if 0 <= fi < len(frags):
                        page_no = int(frags[fi].get("page") or 1)
                        box = [int(round(float(v))) for v in bbox]
                        frags[fi]["bbox_px"] = box
                        frags[fi]["bbox"] = box[:]
                        frags[fi]["source"] = "agent_review"
                    else:
                        reply_text = f"set_bbox 失败：qid={qi} 没有 frag_idx={fi}"
                        messages.append({"role": "user", "content": [{"type": "text", "text": reply_text}]})
                        continue
                    if args.get("number"):
                        new_num = re.sub(r"[^0-9A-Za-z\u4e00-\u9fff]", "", str(args.get("number")))
                        if new_num in CN_NUM_MAP:
                            new_num = CN_NUM_MAP[new_num]
                        if new_num:
                            state[qi]["number"] = new_num
                    state[qi]["fragments"] = _merge_same_page_overlapping(_dedupe_frags(frags))
                    reply_text = f"已更新 qid={qi} number={state[qi].get('number')} 片段为 {json.dumps([{k: f.get(k) for k in ('page','bbox_px')} for f in state[qi]['fragments']], ensure_ascii=False)}"
            elif tool == "set_fragments":
                qi = int(args.get("qid"))
                raw_frags = args.get("fragments")
                if qi < 0 or qi >= len(state) or not isinstance(raw_frags, list) or not raw_frags:
                    reply_text = "set_fragments 参数错误：qid 无效或 fragments 为空"
                else:
                    frags = []
                    for rf in raw_frags:
                        if not isinstance(rf, dict):
                            continue
                        bbox = rf.get("bbox") or rf.get("bbox_px")
                        if not isinstance(bbox, list) or len(bbox) != 4:
                            continue
                        pg = int(rf.get("page") or state[qi]["fragments"][0].get("page") or 1)
                        box = [int(round(float(v))) for v in bbox]
                        frags.append({"page": pg, "col": 0, "bbox_px": box, "bbox": box[:], "source": "agent_review"})
                    if not frags:
                        reply_text = "set_fragments 失败：没有合法片段"
                    else:
                        state[qi]["fragments"] = _merge_same_page_overlapping(_dedupe_frags(frags))
                        reply_text = f"已替换 qid={qi} number={state[qi].get('number')} 片段为 {json.dumps([{k: f.get(k) for k in ('page','bbox_px')} for f in state[qi]['fragments']], ensure_ascii=False)}"
            elif tool == "add_question":
                num = str(args.get("number") or "").strip()
                num = re.sub(r"[^0-9A-Za-z\u4e00-\u9fff]", "", num)
                if num in CN_NUM_MAP:
                    num = CN_NUM_MAP[num]
                bbox = args.get("bbox")
                if not num or not isinstance(bbox, list) or len(bbox) != 4:
                    reply_text = "add_question 参数错误：需要 number 和 bbox"
                elif any(str(q.get("number")) == num for q in state):
                    reply_text = f"add_question 失败：题号 {num} 已存在，不能重复新增；若要拆分请先 set_bbox 把原题改成前一题号并缩到上半，再新增后一题。"
                else:
                    pg = int(args.get("page") or 1)
                    box = [int(round(float(v))) for v in bbox]
                    state.append({"number": num, "fragments": [{"page": pg, "col": 0, "bbox_px": box, "bbox": box[:], "source": "agent_review"}], "summary": str(args.get("summary") or "")})
                    reply_text = f"已新增 qid={len(state)-1} number={num} page={pg} bbox={box}"
            elif tool == "delete_question":
                qi = int(args.get("qid"))
                if qi < 0 or qi >= len(state):
                    reply_text = f"delete_question 失败：qid={qi} 不存在"
                else:
                    removed = state.pop(qi)
                    reply_text = (f"已删除原 qid={qi} number={removed.get('number')}；"
                                  f"后续 qid 已前移 1 位，当前共 {len(state)} 题。")
            else:
                reply_text = f"未知工具 {tool}，请改用 zoom/split_lines/set_bbox/set_fragments/add_question/finish"
        except Exception as exc:
            reply_text = f"工具执行异常: {type(exc).__name__}: {exc}"
        if not reply_img:
            messages.append({"role": "user", "content": [{"type": "text", "text": reply_text}]})
        else:
            b64 = base64.b64encode(Path(reply_img).read_bytes()).decode("ascii")
            messages.append({"role": "user", "content": [
                {"type": "text", "text": reply_text},
                {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + b64}},
            ]})

    for q in state:
        q["fragments"] = _merge_same_page_overlapping(_dedupe_frags(q.get("fragments") or []))
    return state, {"calls": calls, "seconds": seconds, "usage": usage_all,
                   "models": sorted(models), "errors": errors, "actions": actions}


def _normalize_questions(questions: list[dict[str, Any]], preps_by_page: dict[int, dict[str, Any]]) -> list[dict[str, Any]]:
    # keep model reading order if numbers are numeric; sort by numeric number for stable output
    def key(q):
        n = q.get("number", "")
        return (0, int(n)) if str(n).isdigit() else (1, 0)
    out = []
    for i, q in enumerate(sorted(questions, key=key), 1):
        frags_out = []
        for f in q["fragments"]:
            pi = f["page"]
            W, H = preps_by_page[pi]["width"], preps_by_page[pi]["height"]
            x0, y0, x1, y1 = f["bbox_px"]
            frags_out.append({
                "page": pi,
                "col": f.get("col"),
                "bbox_px": [float(x0), float(y0), float(x1), float(y1)],
                "bbox_norm": [round(x0 / W, 6), round(y0 / H, 6), round(x1 / W, 6), round(y1 / H, 6)],
            })
        out.append({
            "order": i,
            "question_no": str(q["number"]),
            "page": frags_out[0]["page"] if frags_out else 1,
            "fragments": frags_out,
            "text": q.get("summary") or "",
            "crop_path": None,
            "source": {"kind": "agent_band_layout", "summary": q.get("summary") or ""},
        })
    return out


def run_agent(page_rows: list[dict], run_dir: Path, config: dict[str, Any] | None = None) -> StrategyResult:
    ensure_runtime_env()
    if not get_env("DEEPSEEK_API_KEY"):
        raise StrategyError("缺少 DEEPSEEK_API_KEY，无法运行 Agent 策略")

    work = run_dir / "agent"
    pages_dir = work / "pages"
    annotated_dir = work / "annotated"
    pages_dir.mkdir(parents=True, exist_ok=True)
    annotated_dir.mkdir(parents=True, exist_ok=True)
    page_paths: list[Path] = []
    for idx, row in enumerate(page_rows, 1):
        src = DATA_DIR / row["preview_path"]
        dst = pages_dir / f"page{idx:04d}.jpg"
        shutil.copyfile(src, dst)
        page_paths.append(dst)

    t_all = time.perf_counter()
    preps: list[dict[str, Any]] = []
    for i, p in enumerate(page_paths, 1):
        preps.append(_prepare_page(p, i, annotated_dir / f"page{i:04d}_bands.jpg"))
    preps_by_page = {p["page"]: p for p in preps}
    t_prepare_end = time.perf_counter()

    workers = max(1, min(4, int(os.environ.get("JSXST_AGENT_WORKERS", "4") or 4), len(preps)))
    t_calls = time.perf_counter()
    results: dict[int, dict[str, Any]] = {}

    def run_page(prep: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        content: list[dict[str, Any]] = [{"type": "text", "text": _page_prompt(prep)}]
        for img in prep.get("call_images") or [prep["annotated"]]:
            image_b64 = base64.b64encode(Path(img).read_bytes()).decode("ascii")
            content.append({"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + image_b64}})
        return prep["page"], _call_agent(content, max_tokens=4096)

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(run_page, p) for p in preps]
        for fut in as_completed(futs):
            pi, res = fut.result()
            results[pi] = res

    usage_all: dict[str, Any] = {}
    total_calls = 0
    total_seconds = 0.0
    page_errors: list[str] = []
    page_models: set[str] = set()
    for pi in sorted(results):
        res = results[pi]
        _merge = lambda dst, src: [dst.__setitem__(k, int(dst.get(k, 0)) + int(v))
                                   for k, v in (src or {}).items()
                                   if isinstance(v, (int, float)) and not isinstance(v, bool)]
        _merge(usage_all, res.get("usage"))
        total_calls += int(res.get("calls") or 0)
        total_seconds += float(res.get("seconds") or 0.0)
        page_models.update(res.get("reported_models") or [])
        page_errors.extend(res.get("errors") or [])

    all_blocks: list[dict[str, Any]] = []
    for pi in sorted(results):
        for b in (results[pi]["json"].get("blocks") or []):
            if isinstance(b, dict):
                all_blocks.append({"page": pi, "blocks": [b]})

    questions_raw, rejected = _apply_blocks(all_blocks, preps_by_page)
    review_calls = 0
    review_seconds = 0.0
    review_errors: list[str] = []
    review_actions: list[dict[str, Any]] = []
    t_review = time.perf_counter()
    if not (config or {}).get("skip_review"):
        try:
            questions_raw, rev = _agent_review(preps, questions_raw, rejected, work)
            review_calls = int(rev.get("calls") or 0)
            review_seconds = float(rev.get("seconds") or 0.0)
            review_errors.extend(rev.get("errors") or [])
            review_actions = rev.get("actions") or []
            total_calls += review_calls
            total_seconds += review_seconds
            for k, v in (rev.get("usage") or {}).items():
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    usage_all[k] = int(usage_all.get(k, 0)) + int(v)
            page_models.update(rev.get("models") or [])
        except Exception as exc:
            review_errors.append(f"{type(exc).__name__}: {exc}")
    review_ms = round((time.perf_counter() - t_review) * 1000)
    review_changed = any(
        str(a.get("tool") or "") in ("set_bbox", "set_fragments", "add_question", "delete_question")
        for a in review_actions
    )
    ok, issue = _numbers_ok(questions_raw)
    repair_calls = 0
    repair_errors: list[str] = []

    if not ok and not review_changed:
        # One self-check/repair agent call with all annotated pages + band tables.
        content: list[dict[str, Any]] = [{"type": "text", "text": _repair_prompt(preps, questions_raw, issue)}]
        for prep in preps:
            for img in prep.get("call_images") or [prep["annotated"]]:
                content.append({
                    "type": "image_url",
                    "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(Path(img).read_bytes()).decode("ascii")},
                })
        try:
            rr = _call_agent(content, max_tokens=4096)
            repair_calls = int(rr.get("calls") or 0)
            total_calls += repair_calls
            total_seconds += float(rr.get("seconds") or 0.0)
            for k, v in (rr.get("usage") or {}).items():
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    usage_all[k] = int(usage_all.get(k, 0)) + int(v)
            page_models.update(rr.get("reported_models") or [])
            repair_errors.extend(rr.get("errors") or [])
            rep = rr["json"]
            all_blocks2: list[dict[str, Any]] = []
            for pg in rep.get("pages") or []:
                try:
                    pi2 = int(pg.get("page"))
                except Exception:
                    continue
                all_blocks2.append({"page": pi2, "blocks": pg.get("blocks") or []})
            if all_blocks2:
                q2, rejected2 = _apply_blocks(all_blocks2, preps_by_page)
                if q2:
                    questions_raw = q2
                    rejected.extend(rejected2)
                    ok, issue = _numbers_ok(questions_raw)
        except Exception as exc:
            repair_errors.append(f"{type(exc).__name__}: {exc}")

    questions = _normalize_questions(questions_raw, preps_by_page)
    if not questions:
        prompt_tokens, completion_tokens, total_tokens = token_counts(usage_all)
        err_usage = make_usage(
            "deepseek", DEEPSEEK_MODEL, "agent_extract", calls=total_calls,
            duration_ms=round(total_seconds * 1000), prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens, total_tokens=total_tokens,
            cost_cny=deepseek_cost_cny(usage_all), cost_usd=0.0,
            detail={"errors": page_errors[-4:] + repair_errors[-2:], "rejected": rejected[:8]},
        )
        raise StrategyError("Agent 策略未提取到任何有效题目", [err_usage])

    prompt_tokens, completion_tokens, total_tokens = token_counts(usage_all)
    cache_hit = int(usage_all.get("prompt_cache_hit_tokens") or 0)
    cache_miss = int(usage_all.get("prompt_cache_miss_tokens") or max(0, prompt_tokens - cache_hit))
    cost_cny = deepseek_cost_cny(usage_all)
    n_pages = len(preps)
    usage = make_usage(
        "deepseek",
        DEEPSEEK_MODEL,
        "agent_extract",
        calls=total_calls,
        duration_ms=round(total_seconds * 1000),
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=total_tokens,
        cost_cny=cost_cny,
        cost_usd=0.0,
        detail={
            "page_calls": total_calls - review_calls - repair_calls,
            "review_calls": review_calls,
            "repair_calls": repair_calls,
            "review_actions": review_actions[:12],
            "pages": n_pages,
            "workers": workers,
            "reported_models": sorted(page_models),
            "review_errors": review_errors[-4:],
            "repair_errors": repair_errors,
            "numbering_ok": ok,
            "numbering_issue": issue,
            "rejected": rejected[:8],
            "retry_errors": page_errors[:8],
            "thinking": False,
            "pricing_note": "按 deepseek-flash 人民币高峰价估算：缓存命中 ¥0.04/M、未命中 ¥2/M、输出 ¥8/M；空闲时段 5 折。",
        },
    )

    total_ms = round((time.perf_counter() - t_all) * 1000)
    stage_prepare = round((t_prepare_end - t_all) * 1000)
    stage_agent = round((t_calls - t_prepare_end) * 1000)
    return StrategyResult(
        questions=questions,
        usage=[usage],
        total_pages=n_pages,
        meta={
            "stages_ms": {"prepare_bands": stage_prepare, "agent_calls": stage_agent,
                          "agent_review": review_ms, "total": total_ms},
            "strategy_note": "Agent 视觉提取：墨迹投影带辅助 + deepseek-flash 视觉初切 + 多轮工具审查（zoom/split_lines/set_bbox 等）；不调用 OCR，不做规则涂白或删减。",
            "pages": n_pages,
            "page_calls": total_calls - review_calls - repair_calls,
            "review_calls": review_calls,
            "repair_calls": repair_calls,
            "review_actions": review_actions[:12],
            "numbering_ok": ok,
            "numbering_issue": issue,
            "workers": workers,
            "rejected": rejected[:8],
            "columns": {str(p["page"]): len(p["columns"]) for p in preps},
            "artifacts": {str(p["page"]): p.get("artifacts") or [] for p in preps},
        },
    )