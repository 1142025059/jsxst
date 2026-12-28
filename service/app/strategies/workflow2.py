"""切题工作流2：qwen3.5-ocr 直接题框识别 + 行定位 + 规则后处理。

Pipeline per task (all pages):
  1. qwen3.5-ocr 直接回答“识别所有独立题目区域”，返回每页原始题目边界框（允许同题多框 /
     多题被合并到一个框），不做任何模型侧分组或清洗。
  2. qwen3.5-ocr 行定位，返回每页文字行（bbox + text），仅用于定位非题目的大题标题行与
     题号锚点。
  3. 纯规则后处理（A1-75 验证逻辑，按页面宽度做相对量缩放）：
       - 把“一、选择题 / 二、填空题 / 三、解答题”等大题标题从框顶裁掉；
       - 一个框内出现多个题号锚点时，在相邻题号之间按视觉行间隙拆开；
       - 无锚点片段按分栏阅读顺序归给前一个题号锚点（支持同题多框、跨页延续）；
       - 按题号汇总片段，保留同一道题的多个矩形片段。
  4. 交付由 runner 统一按 fragments 生成题目裁图。
"""
from __future__ import annotations

import importlib.util
import json
import os
import re
import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from PIL import Image
import numpy as np

from ..config import DATA_DIR, PROJECT_ROOT, ensure_runtime_env, get_env
from .common import (
    StrategyError,
    StrategyResult,
    make_usage,
    qwen_cost_cny,
    token_counts,
)

PROMPT_DIR = Path(__file__).resolve().parent / "prompts"
QUESTION_PROMPT_FILE = PROMPT_DIR / "workflow2_question_regions.txt"
LINE_PROMPT_FILE = PROMPT_DIR / "workflow2_line_localization.txt"

MODEL = "qwen3.5-ocr"
MAX_TOKENS_QUESTION = 15000
MAX_TOKENS_LINES = 12000

HEADER_RE = re.compile(r"^\s*[一二三四五六七八九十]+\s*[、.．]")
HEADER_KEYWORDS = ("选择题", "填空题", "解答题", "判断题", "计算题", "证明题", "应用题", "综合题", "多选题", "单选题", "选做题")
ANCHOR_RE = re.compile(r"^\s*(\d{1,3})\s*[.．、](?!\d)\s*")
FOOTER_RE = re.compile(r"第\s*\d+\s*页|共\s*\d+\s*页|^\s*(?:第\s*)?\d{1,4}\s*(?:页)?\s*$")
VOLUME_RE = re.compile(
    r"^\s*第\s*(?:[ⅠⅡⅢⅣⅤⅥ]|[IVX]+|[一二三四五六七八九十]+|\d+)\s*卷"
    r"(?:\s*[（(][^）)]*[)）])?\s*$",
    re.I,
)
CN_ANCHOR_RE = re.compile(r"^\s*([一二三四五六七八九十]+)\s*[、.．]\s*")
CN_DIGITS = {"一": 1, "二": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}
TITLE_KEYWORDS = ("试卷", "试题", "考试", "竞赛", "联考", "加试", "附加题")
INSTRUCTION_KEYWORDS = ("注意事项", "考生须知", "考试说明", "答题须知")
OPTION_RE = re.compile(r"^\s*[A-D]\s*[.．、]")
SUBPART_RE = re.compile(r"^\s*[（(]\s*\d+\s*[)）]")
INK_THRESHOLD = 170

QWEN_OPERATION_REGIONS = "question_region_detection"
QWEN_OPERATION_LINES = "line_localization"


# ---------------------------------------------------------------------------
# Qwen client loading (lazy, isolated module instance)
# ---------------------------------------------------------------------------

_QWEN_LOCK = threading.Lock()
_QWEN_MODULE = None


def _qwen_module():
    global _QWEN_MODULE
    if _QWEN_MODULE is None:
        with _QWEN_LOCK:
            if _QWEN_MODULE is None:
                path = PROJECT_ROOT / "scripts" / "A1-13" / "qwen_client.py"
                spec = importlib.util.spec_from_file_location("jsxst_workflow2_qwen_client", path)
                if spec is None or spec.loader is None:
                    raise RuntimeError(f"无法加载 qwen_client: {path}")
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)
                _QWEN_MODULE = module
    return _QWEN_MODULE


def _load_prompt(path: Path) -> str:
    return path.read_text(encoding="utf-8").strip()


# ---------------------------------------------------------------------------
# Parsing helpers
# ---------------------------------------------------------------------------

def _fix_json_escapes(s: str) -> str:
    return re.sub(r'(?<!\\)\\(?!["\\/bfnrtu])', r"\\\\", s)


def parse_question_boxes(raw_text: str, width: int, height: int) -> list[list[int]]:
    """Tolerant parse of qwen3.5-ocr question boxes (supports duplicate bbox_2d keys)."""
    s = (raw_text or "").strip().replace("```json", "").replace("```", "")
    matches = re.findall(r'"bbox_2d"\s*:\s*\[([^\]]+)\]', s)
    if not matches:
        matches = re.findall(r'"bbox"\s*:\s*\[([^\]]+)\]', s)
    raw_vals: list[tuple[float, float, float, float]] = []
    for m in matches:
        parts = [p.strip() for p in m.split(",")]
        if len(parts) != 4:
            continue
        try:
            vals = [float(p) for p in parts]
        except Exception:
            continue
        x0, x1 = sorted((vals[0], vals[2]))
        y0, y1 = sorted((vals[1], vals[3]))
        raw_vals.append((x0, y0, x1, y1))
    if not raw_vals:
        return []
    # qwen3.5-ocr normally returns 0-1000 normalized coords; tolerate 0-1 fractions too.
    max_val = max(max(v) for v in raw_vals)
    norm = 1000.0 if max_val > 1.5 else 1.0
    boxes: list[list[int]] = []
    seen: set[tuple[int, int, int, int]] = set()
    for x0, y0, x1, y1 in raw_vals:
        nx0 = max(0.0, min(1000.0, x0 / norm * 1000.0 if norm == 1.0 else x0))
        ny0 = max(0.0, min(1000.0, y0 / norm * 1000.0 if norm == 1.0 else y0))
        nx1 = max(0.0, min(1000.0, x1 / norm * 1000.0 if norm == 1.0 else x1))
        ny1 = max(0.0, min(1000.0, y1 / norm * 1000.0 if norm == 1.0 else y1))
        px = [
            int(round(nx0 / 1000.0 * width)),
            int(round(ny0 / 1000.0 * height)),
            int(round(nx1 / 1000.0 * width)),
            int(round(ny1 / 1000.0 * height)),
        ]
        px = [max(0, min(width, px[0])), max(0, min(height, px[1])),
              max(0, min(width, px[2])), max(0, min(height, px[3]))]
        if px[2] - px[0] < 8 or px[3] - px[1] < 8:
            continue
        key = (px[0], px[1], px[2], px[3])
        if key in seen:
            continue
        seen.add(key)
        boxes.append(px)
    return boxes


def _normalize_line_item(item: dict, width: int, height: int) -> dict | None:
    b = item.get("bbox_2d") or item.get("bbox")
    if not (isinstance(b, (list, tuple)) and len(b) == 4):
        return None
    try:
        vals = [float(v) for v in b]
    except Exception:
        return None
    max_val = max(vals)
    norm = 1000.0 if max_val > 1.5 else 1.0
    x0, x1 = sorted((vals[0], vals[2]))
    y0, y1 = sorted((vals[1], vals[3]))
    if norm == 1.0:
        x0, x1, y0, y1 = x0 * 1000.0, x1 * 1000.0, y0 * 1000.0, y1 * 1000.0
    x0 = max(0.0, min(1000.0, x0))
    y0 = max(0.0, min(1000.0, y0))
    x1 = max(0.0, min(1000.0, x1))
    y1 = max(0.0, min(1000.0, y1))
    text = item.get("text")
    text = "" if text is None else str(text)
    return {
        "bbox_norm": [round(x0, 3), round(y0, 3), round(x1, 3), round(y1, 3)],
        "bbox_px": [round(x0 / 1000.0 * width, 1), round(y0 / 1000.0 * height, 1),
                    round(x1 / 1000.0 * width, 1), round(y1 / 1000.0 * height, 1)],
        "text": text,
    }


def parse_lines(raw_text: str, width: int, height: int) -> list[dict]:
    """Tolerant parse of qwen3.5-ocr line localization output."""
    s = (raw_text or "").strip()
    s = re.sub(r"^```(?:json)?\s*", "", s)
    s = re.sub(r"\s*```$", "", s)
    items: list[dict] = []
    parsed = None
    try:
        i, j = s.find("["), s.rfind("]")
        candidate = s[i:j + 1] if i >= 0 and j > i else s
        parsed = json.loads(_fix_json_escapes(candidate))
    except Exception:
        parsed = None
    if isinstance(parsed, list):
        items = [it for it in parsed if isinstance(it, dict)]
    lines: list[dict] = []
    for it in items:
        ln = _normalize_line_item(it, width, height)
        if ln is not None:
            lines.append(ln)
    if not lines:
        # Regex fallback for malformed JSON (e.g. duplicated keys / bad escapes).
        pat_bbox_first = re.compile(
            r'"bbox_2d"\s*:\s*\[([^\]]+)\]\s*,\s*"text"\s*:\s*"((?:[^"\\]|\\.)*)"'
        )
        for m in pat_bbox_first.finditer(s):
            vals = []
            try:
                vals = [float(v.strip()) for v in m.group(1).split(",")]
            except Exception:
                continue
            if len(vals) != 4:
                continue
            text = m.group(2).replace('\\"', '"')
            ln = _normalize_line_item({"bbox_2d": vals, "text": text}, width, height)
            if ln is not None:
                lines.append(ln)
        if not lines:
            pat_text_first = re.compile(
                r'"text"\s*:\s*"((?:[^"\\]|\\.)*)"\s*,\s*"bbox_2d"\s*:\s*\[([^\]]+)\]'
            )
            for m in pat_text_first.finditer(s):
                try:
                    vals = [float(v.strip()) for v in m.group(2).split(",")]
                except Exception:
                    continue
                if len(vals) != 4:
                    continue
                text = m.group(1).replace('\\"', '"')
                ln = _normalize_line_item({"bbox_2d": vals, "text": text}, width, height)
                if ln is not None:
                    lines.append(ln)
    # Dedupe exact repeated lines and drop degenerate loops.
    deduped: list[dict] = []
    seen: set[tuple] = set()
    for ln in lines:
        key = (tuple(round(float(v), 2) for v in ln["bbox_norm"]), ln["text"])
        if key in seen:
            continue
        seen.add(key)
        deduped.append(ln)
    for idx, ln in enumerate(deduped):
        ln["_idx"] = idx
        t = ln["text"].strip()
        ln["_header"] = bool(HEADER_RE.match(t)) and any(k in t for k in HEADER_KEYWORDS)
        ln["_header_start"] = bool(ln["_header"])
        ln["_header_cont"] = False
        ln["_ignored"] = False
        m = ANCHOR_RE.match(t)
        ln["_anchor"] = int(m.group(1)) if m else None
        cy = (ln["bbox_px"][1] + ln["bbox_px"][3]) / 2.0
        ln["_footer"] = bool(FOOTER_RE.search(t)) and cy > 0.85 * height
        if VOLUME_RE.match(t):
            ln["_ignored"] = True
    _mark_non_question_blocks(deduped, width, height)
    _mark_cn_question_anchors(deduped, height)
    return deduped


def _ends_sentence(text: str) -> bool:
    return text.strip().endswith(("。", "；", "！", "？"))


def _cn_to_int(text: str) -> int | None:
    s = (text or "").strip()
    if not s:
        return None
    if s == "十":
        return 10
    if "十" in s:
        left, _, right = s.partition("十")
        tens = CN_DIGITS.get(left, 1 if not left else None)
        ones = CN_DIGITS.get(right, 0 if not right else None)
        if tens is None or ones is None:
            return None
        return tens * 10 + ones
    return CN_DIGITS.get(s)


def _looks_like_document_title(ln: dict, height: int) -> bool:
    t = str(ln.get("text") or "").strip()
    if not t or len(t) > 90:
        return False
    yc = (ln["bbox_px"][1] + ln["bbox_px"][3]) / 2.0
    if yc > 0.35 * height:
        return False
    return bool(VOLUME_RE.match(t)) or any(k in t for k in TITLE_KEYWORDS)


def _mark_cn_question_anchors(lines: list[dict], height: int) -> None:
    """Recognize Chinese-numeral questions such as 一、（本题满分 40 分）... .

    Section headers (一、选择题 / 二、解答题 ...) are already marked _header and
    skipped; only lines carrying an explicit score annotation (满分/本小题...) are
    treated as standalone questions. If the page title above them contains 加试
    or 附加题, label them 加试1... / 附加题1...; otherwise keep the Chinese numeral.
    """
    ordered = sorted(lines, key=lambda ln: (ln["bbox_px"][1], ln["bbox_px"][0]))
    candidates: list[tuple[dict, int, str]] = []
    for ln in ordered:
        if ln.get("_header") or ln.get("_footer") or ln.get("_ignored"):
            continue
        if ln.get("_anchor") is not None:
            continue
        t = str(ln.get("text") or "").strip()
        m = CN_ANCHOR_RE.match(t)
        if not m:
            continue
        head = t[:60]
        if not re.search(r"满\s*分|本\s*小\s*题|本\s*大\s*题", head):
            continue
        n = _cn_to_int(m.group(1))
        if n is None:
            continue
        candidates.append((ln, n, m.group(1)))
    if not candidates:
        return
    first_y = candidates[0][0]["bbox_px"][1]
    prefix = ""
    for ln in ordered:
        if ln["bbox_px"][3] > first_y:
            break
        t = str(ln.get("text") or "").strip()
        if len(t) <= 90:
            if "加试" in t:
                prefix = "加试"
            elif "附加题" in t:
                prefix = "附加题"
    for ln, n, raw in candidates:
        ln["_anchor"] = f"{prefix}{n}" if prefix else raw
        ln["_anchor_kind"] = "cn"


def _mark_non_question_blocks(lines: list[dict], width: int, height: int) -> None:
    """Tag non-question exam boilerplate without hardcoding a specific paper.

    1. Multi-line section headers (e.g. "一、选择题：...只" + "有一项是符合题目要求的。")
       are merged into one header block and masked.
    2. A "注意事项/考生须知/考试说明/答题须知" block before the first section header is
       marked ignored (its numbered items must not become question anchors).
    3. As a fallback, any anchor above the first section header whose number repeats
       below that header is treated as a numbered instruction item, not a question.
    """
    ordered = sorted(lines, key=lambda ln: (ln["bbox_px"][1], ln["bbox_px"][0]))
    hs = sorted(max(1.0, ln["bbox_px"][3] - ln["bbox_px"][1]) for ln in ordered)
    line_h = hs[len(hs) // 2] if hs else 24.0
    max_gap = max(2.0 * line_h, 36.0 * (width / 2400.0))

    for i, ln in enumerate(ordered):
        if not ln.get("_header") or ln.get("_header_cont"):
            continue
        ln["_header_start"] = True
        cur = ln
        for _ in range(3):
            cur_text = str(cur.get("text") or "").strip()
            if _ends_sentence(cur_text):
                break
            if (not cur.get("_header_cont")
                    and "：" not in cur_text and ":" not in cur_text
                    and len(cur_text) < 12):
                break
            cur_b = cur["bbox_px"]
            tol = 0.05 * width
            below = []
            for cand in ordered:
                if cand is cur:
                    continue
                cb = cand["bbox_px"]
                if cb[1] <= cur_b[1] + 1:
                    continue
                ccx = (cb[0] + cb[2]) / 2.0
                if not (cur_b[0] - tol <= ccx <= cur_b[2] + tol):
                    continue
                below.append(cand)
            if not below:
                break
            nxt = min(below, key=lambda c: (c["bbox_px"][1], c["bbox_px"][0]))
            if nxt.get("_header") or nxt.get("_footer"):
                break
            if nxt.get("_anchor") is not None:
                break
            gap = nxt["bbox_px"][1] - cur_b[3]
            if gap < -4 or gap > max_gap:
                break
            t = str(nxt.get("text") or "").strip()
            if (not t or "$" in t or not re.match(r"^[\u4e00-\u9fff]", t)
                    or t.startswith(("(", "（"))
                    or OPTION_RE.match(t) or SUBPART_RE.match(t)):
                break
            nxt["_header"] = True
            nxt["_header_cont"] = True
            cur = nxt

    header_tops = [
        ln["bbox_px"][1] for ln in ordered
        if ln.get("_header") and ln.get("_header_start")
    ]
    # Instruction block under 注意事项 / 考生须知 before the first section header.
    for ln in ordered:
        t = str(ln.get("text") or "").strip()
        if len(t) > 24 or not any(k in t for k in INSTRUCTION_KEYWORDS):
            continue
        below_headers = [hy for hy in header_tops if hy > ln["bbox_px"][3]]
        if not below_headers or ln["bbox_px"][1] > 0.6 * height:
            continue
        stop_y = min(below_headers)
        inst_x0 = float(ln["bbox_px"][0])
        x_tol = max(40.0, 0.20 * width)
        for other in ordered:
            if other.get("_header"):
                continue
            # Restrict to the instruction block's column: on two-column exam
            # pages, the other column starts higher and its questions can sit
            # in the same y-range as the instructions.
            if float(other["bbox_px"][0]) > inst_x0 + x_tol:
                continue
            if ln["bbox_px"][1] - 2 <= other["bbox_px"][1] < stop_y:
                other["_ignored"] = True

    # Fallback: repeated numbered items above the first section header are instructions.
    if header_tops:
        first_header_top = min(header_tops)
        below_nums = {
            ln["_anchor"] for ln in ordered
            if ln.get("_anchor") is not None
            and not ln.get("_ignored")
            and ln["bbox_px"][1] >= first_header_top
        }
        for ln in ordered:
            if (
                ln.get("_anchor") is not None
                and not ln.get("_ignored")
                and ln["bbox_px"][1] < first_header_top
                and ln["_anchor"] in below_nums
            ):
                ln["_ignored"] = True


# ---------------------------------------------------------------------------
# Rule post-processing (A1-75 logic, scaled by page width)
# ---------------------------------------------------------------------------

def _cy(line: dict) -> float:
    return (line["bbox_px"][1] + line["bbox_px"][3]) / 2.0


def _cx(line: dict) -> float:
    return (line["bbox_px"][0] + line["bbox_px"][2]) / 2.0


def _center_in(line: dict, box: list[float], pad: float) -> bool:
    x0, y0, x1, y1 = box
    cx, cy = _cx(line), _cy(line)
    return (x0 - pad) <= cx <= (x1 + pad) and (y0 - pad) <= cy <= (y1 + pad)


def postprocess_page(
    raw_boxes: list[list[int]],
    lines: list[dict],
    width: int,
    height: int,
    initial_prev_q: int | str | None = None,
) -> tuple[list[dict], list[dict], int | str | None, dict[str, int]]:
    """Trim section headers, split multi-anchor boxes, and attach anchorless fragments."""
    scale = width / 2400.0
    pad = max(3.0, 6.0 * scale)
    stats = {"headers_trimmed": 0, "dropped_regions": 0, "boxes_split": 0}
    frags: list[dict] = []
    audit: list[dict] = []
    prev_q = initial_prev_q

    for r_idx, raw_box in enumerate(raw_boxes, 1):
        box = [int(round(float(v))) for v in raw_box]
        box = [max(0, min(width, box[0])), max(0, min(height, box[1])),
               max(0, min(width, box[2])), max(0, min(height, box[3]))]
        x0, y0, x1, y1 = box
        inside = [ln for ln in lines if _center_in(ln, box, pad)]
        headers = sorted([ln for ln in inside if ln["_header"]],
                         key=lambda ln: ln["bbox_px"][1])
        ignored_lines = sorted([ln for ln in inside if ln.get("_ignored")],
                               key=lambda ln: ln["bbox_px"][1])
        cut_lines = sorted(headers + ignored_lines, key=lambda ln: ln["bbox_px"][1])
        anchors_all = sorted([
            ln for ln in inside
            if ln["_anchor"] is not None and not ln.get("_ignored")
        ], key=lambda ln: _cy(ln))
        info: dict[str, Any] = {
            "region": r_idx,
            "orig_bbox": box,
            "headers": [ln["text"].strip() for ln in cut_lines],
            "anchors": [ln["_anchor"] for ln in anchors_all],
        }
        if cut_lines:
            if not anchors_all:
                stats["dropped_regions"] += 1
                audit.append({**info, "dropped": "header_only_no_anchor"})
                continue
            hb = cut_lines[-1]["bbox_px"]
            first_anchor = anchors_all[0]
            if hb[3] <= first_anchor["bbox_px"][1]:
                y0 = int(round((hb[3] + first_anchor["bbox_px"][1]) / 2.0))
                box = [x0, y0, x1, y1]
                info["trimmed_top"] = y0
                stats["headers_trimmed"] += 1

        anchors = [a for a in anchors_all
                   if a["bbox_px"][3] > box[1] and _cy(a) < box[3]]
        contained = [ln for ln in lines
                     if _center_in(ln, box, pad) and not ln["_header"] and not ln.get("_ignored")]

        if len(anchors) <= 1:
            segs = [(box, anchors[0]["_anchor"] if anchors else None)]
        else:
            stats["boxes_split"] += 1
            segs = []
            cur_top = box[1]
            heights = sorted([ln["bbox_px"][3] - ln["bbox_px"][1] for ln in contained])
            line_h = heights[len(heights) // 2] if heights else 24.0 * scale
            overlap = int(round(0.5 * line_h))
            near_tol = max(2.0 * line_h, 46.0 * scale)
            top_margin = max(2.0, 4.0 * scale)
            anchor_margin = max(3.0, 8.0 * scale)
            for i, a in enumerate(anchors):
                if i == len(anchors) - 1:
                    segs.append(([box[0], cur_top, box[2], box[3]], a["_anchor"]))
                    break
                nxt = anchors[i + 1]
                near = [
                    ln for ln in contained
                    if abs(_cy(ln) - _cy(nxt)) <= near_tol
                    and ln["bbox_px"][1] > cur_top - top_margin
                ]
                vis_top = min([ln["bbox_px"][1] for ln in near] + [nxt["bbox_px"][1]])
                prev_lines = [
                    ln for ln in contained
                    if _cy(ln) < vis_top - 1 and _cy(ln) > _cy(a) - anchor_margin
                ]
                prev_bottom = max([ln["bbox_px"][3] for ln in prev_lines] + [a["bbox_px"][3]])
                if prev_bottom < vis_top:
                    boundary = int(round((prev_bottom + vis_top) / 2.0))
                else:
                    boundary = int(round(vis_top - max(1.0, 2.0 * scale)))
                if boundary <= cur_top:
                    boundary = min(box[3], cur_top + 1)
                segs.append(([box[0], cur_top, box[2], boundary], a["_anchor"]))
                cur_top = max(box[1], boundary - overlap)
        for sbox, qno in segs:
            sb = [max(0, min(width, int(round(v)))) for v in sbox]
            if sb[2] - sb[0] < 4 or sb[3] - sb[1] < 4:
                continue
            frags.append({"bbox_px": sb, "question_no": qno, "src_region": r_idx})
        audit.append({**info, "segments": [[s[0], s[1]] for s in segs]})

    if not frags:
        return [], audit, prev_q, stats

    # Columns by left-edge x clusters; threshold = 300px on a 2400px-wide page.
    xs = sorted(set(int(f["bbox_px"][0]) for f in frags))
    clusters = [[xs[0]]]
    col_gap = 300.0 * scale
    for v in xs[1:]:
        if v - clusters[-1][-1] > col_gap:
            clusters.append([v])
        else:
            clusters[-1].append(v)
    col_margin = max(3.0, 5.0 * scale)

    def col_of(x: int) -> int:
        for ci, cl in enumerate(clusters):
            if min(cl) - col_margin <= x <= max(cl) + col_margin:
                return ci
        return min(
            range(len(clusters)),
            key=lambda ci: abs(((min(clusters[ci]) + max(clusters[ci])) / 2.0) - x),
        )

    for f in frags:
        f["col"] = col_of(int(f["bbox_px"][0]))
    order = sorted(
        range(len(frags)),
        key=lambda i: (frags[i]["col"], frags[i]["bbox_px"][1], frags[i]["bbox_px"][0]),
    )
    for pos, idx in enumerate(order):
        f = frags[idx]
        if f["question_no"] is None:
            if prev_q is not None:
                f["question_no"] = prev_q
                f["assigned_by"] = "previous_anchor"
            else:
                next_q = None
                for j in order[pos + 1:]:
                    if frags[j]["question_no"] is not None:
                        next_q = frags[j]["question_no"]
                        break
                f["question_no"] = next_q if next_q is not None else "1"
                f["assigned_by"] = "next_anchor_fallback" if next_q is not None else "fallback_one"
        else:
            prev_q = f["question_no"]
        f["order"] = pos

    ordered = [frags[i] for i in order]
    return ordered, audit, prev_q, stats


# ---------------------------------------------------------------------------
# Anchor + ink segmentation (stable rule path when the VLM returns boxes
# at line/fragment granularity or with missing figure areas)
# ---------------------------------------------------------------------------

def _split_bottom(rows: np.ndarray, top: int, next_top: int) -> int:
    """Find split boundary between two vertical anchors in a column.

    Scan upward from the next anchor top; skip any ink belonging to the next
    question (e.g. a tall brace above its first text line), then take the
    midpoint of the first blank vertical run (>=2px). This keeps adjacent
    questions separated without splitting on internal table whitespace.
    """
    y = min(len(rows) - 1, next_top - 1)
    run_start = run_end = None
    found = None
    while y > top:
        if rows[y]:
            if run_start is not None:
                if run_end - run_start + 1 >= 2:
                    found = (run_start, run_end)
                    break
                run_start = run_end = None
            while y > top and rows[y]:
                y -= 1
        else:
            if run_start is None:
                run_end = y
            run_start = y
            y -= 1
    if found is None and run_start is not None and run_end is not None:
        if run_end - run_start + 1 >= 2:
            found = (run_start, run_end)
    if found:
        return max(top + 1, (found[0] + found[1]) // 2)
    return max(top + 1, next_top - 1)


def segment_page_by_anchors(
    lines: list[dict],
    image_path: Path,
    width: int,
    height: int,
    initial_prev_q: int | str | None = None,
) -> tuple[list[dict], list[dict], int | str | None, dict[str, Any]]:
    """Pure rule segmentation: line-OCR question-number anchors + ink bboxes.

    - Masks section headers (一、选择题 etc.) and page-number footers.
    - Detects columns by anchor x clustering, then blank vertical gutter runs.
    - For each anchor, cuts a column band; if a question starts above its
      anchor line (tall formula / brace), scanning upward attaches that ink to
      the current question rather than the previous one.
    - Ink before the first anchor of a column belongs to the previous question
      in reading order (cross-column / cross-page continuation).
    """
    scale = width / 2400.0
    gray = np.asarray(Image.open(image_path).convert("L"))
    if gray.shape[1] != width or gray.shape[0] != height:
        # Defensive: preview sizes should match; if not, scale factor still applies.
        height = gray.shape[0]
        width = gray.shape[1]
        scale = width / 2400.0
    ink = gray < INK_THRESHOLD
    mask = np.ones_like(ink, dtype=bool)

    pad = max(3, int(round(6.0 * scale)))
    headers = [ln for ln in lines if ln.get("_header")]
    footers = [ln for ln in lines if ln.get("_footer")]
    ignored = [ln for ln in lines if ln.get("_ignored")]
    for ln in headers + footers + ignored:
        b = [int(round(float(v))) for v in ln["bbox_px"]]
        mask[max(0, b[1] - pad):min(height, b[3] + pad),
             max(0, b[0] - pad):min(width, b[2] + pad)] = False
    clean = ink & mask

    # Suppress scanner border lines / long rules sitting in the outer page
    # margin. A continuous vertical line at the page edge makes every scan row
    # "contain ink", which destroys blank-gap splitting between questions.
    edge_x = max(4, int(round(0.04 * width)))
    edge_y = max(4, int(round(0.04 * height)))
    col_cover = clean.sum(axis=0)
    for x in list(range(0, min(width, edge_x))) + list(range(max(0, width - edge_x), width)):
        if col_cover[x] > 0.10 * height:
            clean[:, x] = False
    row_cover = clean.sum(axis=1)
    for y in list(range(0, min(height, edge_y))) + list(range(max(0, height - edge_y), height)):
        if row_cover[y] > 0.10 * width:
            clean[y, :] = False
    # Remove small isolated scan marks / broken border fragments that live
    # entirely inside the outer 4% page margin.
    try:
        import cv2
        num, labels, cstats, _ = cv2.connectedComponentsWithStats(
            clean.astype(np.uint8), 8
        )
        drop_labels = []
        thin_x = max(2, int(round(0.002 * width)))
        thin_y = max(2, int(round(0.002 * height)))
        for l in range(1, num):
            lx, ly, lw, lh, area = [int(v) for v in cstats[l]]
            in_margin = (lx + lw <= edge_x or lx >= width - edge_x
                         or ly + lh <= edge_y or ly >= height - edge_y)
            thin_edge = (
                (lw <= thin_x and lh >= max(8, lw * 3))
                or (lh <= thin_y and lw >= max(8, lh * 3))
            )
            if (in_margin and thin_edge) or area <= 4:
                drop_labels.append(l)
        if drop_labels:
            clean[np.isin(labels, drop_labels)] = False
    except Exception:
        pass

    anchors = [
        ln for ln in lines
        if ln.get("_anchor") is not None
        and not ln.get("_header")
        and not ln.get("_footer")
        and not ln.get("_ignored")
    ]
    header_block_count = sum(1 for ln in lines if ln.get("_header_start"))
    stats: dict[str, Any] = {
        "method": "anchor_ink",
        "anchors": len(anchors),
        "columns": 0,
        "headers_excluded": header_block_count or len(headers),
        "footers_excluded": len(footers),
        "ignored_lines_excluded": len(ignored),
    }
    if not anchors:
        return [], [], initial_prev_q, stats

    # Cluster anchors into columns by their left x.
    xs = sorted(anchors, key=lambda ln: ln["bbox_px"][0])
    clusters: list[list[dict]] = [[xs[0]]]
    for ln in xs[1:]:
        if ln["bbox_px"][0] - clusters[-1][-1]["bbox_px"][0] > 0.125 * width:
            clusters.append([ln])
        else:
            clusters[-1].append(ln)
    stats["columns"] = len(clusters)

    # Column boundaries: widest blank vertical gutter between adjacent anchor clusters.
    colsum = clean.sum(axis=0)
    bounds = [0]
    for ci in range(len(clusters) - 1):
        lo = int(max(ln["bbox_px"][0] for ln in clusters[ci]) + max(6, round(20.0 * scale)))
        lo = max(0, min(width - 1, lo))
        hi = int(min(ln["bbox_px"][0] for ln in clusters[ci + 1]))
        hi = max(lo + 1, min(width, hi))
        best = None
        s = None
        for x in range(lo, hi + 1):
            v = colsum[x] if x < hi else 1
            if v == 0 and s is None:
                s = x
            elif v != 0 and s is not None:
                if best is None or (x - s) > (best[1] - best[0]):
                    best = (s, x)
                s = None
        bounds.append((best[0] + best[1]) // 2 if best else (lo + hi) // 2)
    bounds.append(width)
    ranges = [(bounds[i], bounds[i + 1]) for i in range(len(bounds) - 1)]
    stats["column_ranges"] = ranges

    cols: list[list[dict]] = [[] for _ in ranges]
    for a in anchors:
        x0 = a["bbox_px"][0]
        placed = False
        for ci, (xlo, xhi) in enumerate(ranges):
            if xlo <= x0 < xhi:
                cols[ci].append(a)
                placed = True
                break
        if not placed:
            cols[-1].append(a)
    for c in cols:
        c.sort(key=lambda ln: (ln["bbox_px"][1], ln["bbox_px"][0]))

    frags: list[dict[str, Any]] = []
    audit: list[dict[str, Any]] = []
    prev_q = initial_prev_q
    title_lines = [
        ln for ln in lines
        if not ln.get("_header") and not ln.get("_ignored")
        and _looks_like_document_title(ln, height)
    ]
    content_lines = [ln for ln in lines if not ln.get("_footer")] or lines
    content_x0 = min(int(round(ln["bbox_px"][0])) for ln in content_lines)
    content_x1 = max(int(round(ln["bbox_px"][2])) for ln in content_lines)
    content_pad = max(20, int(round(0.025 * width)))

    def ink_bbox(xlo: int, xhi: int, ylo: int, yhi: int) -> list[int] | None:
        y0 = max(0, int(ylo))
        y1 = min(height, int(yhi))
        x0 = max(0, int(xlo))
        x1 = min(width, int(xhi))
        if y1 <= y0 or x1 <= x0:
            return None
        sub = clean[y0:y1, x0:x1]
        if not sub.any():
            return None
        ys, xs_ = np.where(sub)
        return [int(x0 + xs_.min()), int(y0 + ys.min()),
                int(x0 + xs_.max() + 1), int(y0 + ys.max() + 1)]

    for ci, (xlo, xhi) in enumerate(ranges):
        c = cols[ci]
        if not c:
            continue
        rows = clean[:, xlo:xhi].any(axis=1)
        first_top = int(round(c[0]["bbox_px"][1]))

        # Column front matter (multi-line header, ignored volume label / title /
# instruction block) blocks ink above the first anchor from blindly attaching
# to the previous question.
        front_tops = []
        for ln in headers + ignored + title_lines:
            b = ln["bbox_px"]
            if b[3] <= first_top + 2 and b[0] < xhi and b[2] > xlo:
                front_tops.append(int(round(b[1])))
        prefix_limit = min(front_tops) if front_tops else None

        # Split above the first anchor the same way as between adjacent anchors:
        # scan upward past ink attached to this anchor (superscripts, tall
        # braces/fractions whose top exceeds the OCR text line bbox), then put
        # the boundary in the first real blank gap. Anything above that gap is
        # previous-question continuation; it must not steal the first anchor's
        # own formula top (nor leave it out of the first question on a page).
        prefix_end = _split_bottom(rows, 0, first_top)
        if prev_q is not None:
            pxlo = max(xlo, content_x0 - content_pad)
            pxhi = min(xhi, content_x1 + content_pad)
            limit = prefix_end if prefix_limit is None else min(prefix_limit, prefix_end)
            b = ink_bbox(pxlo, pxhi, 0, limit)
            if b is not None and (b[3] - b[1]) <= max(3, int(round(0.004 * height))):
                b = None  # thin horizontal rule / scan artifact, not text
            if b is not None:
                frags.append({
                    "bbox_px": b, "question_no": prev_q, "col": ci,
                    "src": "column_prefix",
                })
                audit.append({
                    "page_col": ci + 1, "kind": "column_prefix",
                    "assigned_to": prev_q, "bbox_px": b,
                })

        # Build vertical bands first. When full-width ink projection has no
        # real blank gap between two adjacent anchors (e.g. next question's
        # side figure reaches up beside the previous question's tail), fall
        # back to the gap between their OCR text lines and mark both bands for
        # component-aware bbox extraction.
        bands: list[dict[str, Any]] = []
        top = prefix_end
        fallback_band_idxs: set[int] = set()
        block_lines_all = headers + ignored
        for i, a in enumerate(c):
            if i == len(c) - 1:
                bottom = height
                interval_end = height
            else:
                nxt = c[i + 1]
                nxt_top = int(round(nxt["bbox_px"][1]))
                interval_end = nxt_top
                bottom = _split_bottom(rows, top, nxt_top)
                last_bottom = int(round(a["bbox_px"][3]))
                for ln in lines:
                    if ln is a or ln is nxt:
                        continue
                    if ln.get("_header") or ln.get("_footer") or ln.get("_ignored"):
                        continue
                    lb = ln["bbox_px"]
                    lcx = (lb[0] + lb[2]) / 2.0
                    lcy = (lb[1] + lb[3]) / 2.0
                    if xlo <= lcx <= xhi and top < lcy < nxt_top - 1:
                        last_bottom = max(last_bottom, int(round(lb[3])))
                if bottom <= last_bottom:
                    bottom = (last_bottom + nxt_top) // 2
                    bottom = max(top + 1, min(nxt_top - 1, bottom))
                    fallback_band_idxs.add(i)
                    fallback_band_idxs.add(i + 1)
            a_top = int(round(a["bbox_px"][1]))
            blocks_in_col = []
            for bln in block_lines_all:
                lb = bln["bbox_px"]
                lcx = (lb[0] + lb[2]) / 2.0
                if not (xlo <= lcx <= xhi):
                    continue
                if lb[1] >= a_top - 2 and lb[1] < interval_end:
                    blocks_in_col.append(lb)
            skip_bottom = bottom
            if blocks_in_col:
                b_top = min(int(round(lb[1])) for lb in blocks_in_col)
                b_bot = max(int(round(lb[3])) for lb in blocks_in_col)
                if b_top > top:
                    bottom = max(top + 1, min(bottom, b_top))
                skip_bottom = max(bottom, min(interval_end, b_bot))
            bands.append({"i": i, "anchor": a, "top": int(top), "bottom": int(bottom)})
            top = skip_bottom

        comp_groups: dict[int, list[tuple[np.ndarray, np.ndarray, bool]]] = {}
        if fallback_band_idxs:
            try:
                import cv2
                sub_mask = clean[:, xlo:xhi].astype(np.uint8)
                num, labels, cstats, cents = cv2.connectedComponentsWithStats(sub_mask, 8)
                text_boxes = []
                for ln in lines:
                    if ln.get("_header") or ln.get("_footer") or ln.get("_ignored"):
                        continue
                    lb = ln["bbox_px"]
                    if xlo <= (lb[0] + lb[2]) / 2.0 <= xhi:
                        text_boxes.append(lb)

                def is_text_comp(l: int) -> bool:
                    cx = float(cents[l][0]) + xlo
                    cy = float(cents[l][1])
                    for lb in text_boxes:
                        if (lb[0] - 2 <= cx <= lb[2] + 2
                                and lb[1] - 2 <= cy <= lb[3] + 2):
                            return True
                    return False

                fallback_ranges = [
                    (bands[bi]["top"], bands[bi]["bottom"])
                    for bi in sorted(fallback_band_idxs)
                ]
                fmin = min(t for t, _ in fallback_ranges)
                fmax = max(b for _, b in fallback_ranges)
                fig_labels = []
                for l in range(1, num):
                    lx, ly, lw, lh, _a = [int(v) for v in cstats[l]]
                    if ly + lh <= fmin or ly >= fmax:
                        continue
                    if not is_text_comp(l):
                        fig_labels.append(l)

                blob_target: dict[int, int] = {}
                band_fig_blobs: dict[int, list[list[int]]] = {bi: [] for bi in fallback_band_idxs}
                if fig_labels:
                    fig_mask = np.isin(labels, fig_labels).astype(np.uint8)
                    k = max(9, int(round(0.012 * width)))
                    if k % 2 == 0:
                        k += 1
                    dilated = cv2.dilate(fig_mask, np.ones((k, k), np.uint8), iterations=1)
                    _n2, lab2, _s2, _c2 = cv2.connectedComponentsWithStats(dilated, 8)
                    blobs: dict[int, list[int]] = {}
                    for l in fig_labels:
                        lx, ly = int(cstats[l][0]), int(cstats[l][1])
                        bid = int(lab2[ly, lx])
                        blobs.setdefault(bid, []).append(l)
                    for bid, members in blobs.items():
                        by0 = min(int(cstats[l][1]) for l in members)
                        by1 = max(int(cstats[l][1] + cstats[l][3]) for l in members)
                        best_bi = None
                        best_ov = -1
                        for bi in sorted(fallback_band_idxs):
                            bd = bands[bi]
                            ov = max(0, min(by1, bd["bottom"]) - max(by0, bd["top"]))
                            if ov > best_ov:
                                best_ov = ov
                                best_bi = bi
                        if best_bi is not None:
                            band_fig_blobs[best_bi].append(members)
                            for l in members:
                                blob_target[l] = best_bi

                fig_label_set = set(fig_labels)
                band_text_labels: dict[int, set[int]] = {bi: set() for bi in fallback_band_idxs}
                for l in range(1, num):
                    if l in fig_label_set:
                        continue
                    cy = float(cents[l][1])
                    for bi in fallback_band_idxs:
                        bd = bands[bi]
                        if bd["top"] <= cy < bd["bottom"]:
                            band_text_labels[bi].add(l)
                            break

                for bi in sorted(fallback_band_idxs):
                    groups: list[tuple[np.ndarray, np.ndarray, bool]] = []
                    text_sel = sorted(band_text_labels.get(bi, set()))
                    if text_sel:
                        mask = np.isin(labels, text_sel)
                        ys, xs_ = np.where(mask)
                        if len(ys):
                            groups.append((ys, xs_ + xlo, False))
                    for members in band_fig_blobs.get(bi, []):
                        mask = np.isin(labels, sorted(members))
                        ys, xs_ = np.where(mask)
                        if len(ys):
                            groups.append((ys, xs_ + xlo, True))
                    if len(groups) > 1 and any(g[2] for g in groups):
                        fig_members = sorted({
                            l for members in band_fig_blobs.get(bi, []) for l in members
                        })
                        if fig_members:
                            groups = [g for g in groups if not g[2]]
                            mask = np.isin(labels, fig_members)
                            ys, xs_ = np.where(mask)
                            if len(ys):
                                groups.append((ys, xs_ + xlo, True))
                    comp_groups[bi] = groups
            except Exception:
                comp_groups = {}

        def pix_bbox(ys: np.ndarray, xs_: np.ndarray) -> list[int] | None:
            if len(xs_) == 0 or len(ys) == 0:
                return None
            return [int(xs_.min()), int(ys.min()), int(xs_.max()) + 1, int(ys.max()) + 1]

        def gutter_groups(ys: np.ndarray, xs_: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
            """Split one question's pixels along a wide blank vertical gutter
            (side figure next to text), preserving left-to-right order."""
            if len(xs_) == 0:
                return []
            gap_thr = max(12, int(round(0.02 * width)))
            present = np.zeros(width, dtype=bool)
            present[xs_] = True
            idxs = np.where(present)[0]
            if len(idxs) == 0:
                return []
            gaps = []
            prev = idxs[0]
            for xv in idxs[1:]:
                if int(xv) - int(prev) - 1 >= gap_thr:
                    gaps.append((int(prev) + 1, int(xv)))
                prev = xv
            if not gaps:
                return [(ys, xs_)]
            cuts = [((g0 + g1) // 2) for g0, g1 in gaps]
            out = []
            lo = -1
            for cut in cuts + [width + 1]:
                m = (xs_ > lo) & (xs_ < cut)
                if m.any():
                    out.append((ys[m], xs_[m]))
                lo = cut
            return out

        col_frag_recs: list[dict[str, Any]] = []
        for bi, bd in enumerate(bands):
            a = bd["anchor"]
            qno = a["_anchor"]
            btop, bbot = bd["top"], bd["bottom"]
            pieces: list[tuple[np.ndarray | None, np.ndarray | None, list[int]]] = []
            cgroups = comp_groups.get(bi) or []
            if cgroups:
                band_pieces: list[tuple[np.ndarray, np.ndarray, list[int]]] = []
                for gy, gx, is_fig in cgroups:
                    if is_fig:
                        gb = pix_bbox(gy, gx)
                        if gb is not None:
                            band_pieces.append((gy, gx, gb))
                    else:
                        for sgy, sgx in gutter_groups(gy, gx):
                            gb = pix_bbox(sgy, sgx)
                            if gb is not None:
                                band_pieces.append((sgy, sgx, gb))
                band_pieces.sort(key=lambda t: t[2][0])
                pieces.extend(band_pieces)
            else:
                b = ink_bbox(xlo, xhi, btop, bbot)
                if b is not None:
                    pieces.append((None, None, b))
            for py, px, pb in pieces:
                col_frag_recs.append({
                    "question_no": qno, "anchor": a, "band": [xlo, btop, xhi, bbot],
                    "bbox": pb, "ys": py, "xs": px, "col": ci,
                })

        # If a later question's side figure starts above the earlier question's
        # bottom (rectangles overlap), split the earlier question's own pixels
        # at the figure top so the two questions don't cover each other.
        changed = True
        guard = 0
        while changed and guard < 10:
            changed = False
            guard += 1
            for ia in range(len(col_frag_recs)):
                A = col_frag_recs[ia]
                if A.get("ys") is None:
                    continue
                for ib in range(len(col_frag_recs)):
                    if ia == ib:
                        continue
                    B = col_frag_recs[ib]
                    if str(B["question_no"]) == str(A["question_no"]):
                        continue
                    ax0, ay0, ax1, ay1 = A["bbox"]
                    bx0, by0, bx1, by1 = B["bbox"]
                    if min(ax1, bx1) <= max(ax0, bx0):
                        continue
                    if ay0 < by0 < ay1 and ay0 < by1:
                        ays, axs = A["ys"], A["xs"]
                        split_y = by0
                        present_rows = set(int(v) for v in np.unique(ays))
                        max_adj = max(4, int(round(0.006 * height)))
                        lo_y = max(ay0, by0 - max_adj)
                        yv = by0 - 1
                        while yv >= lo_y and yv in present_rows:
                            yv -= 1
                        if yv >= lo_y:
                            run_end = yv
                            while yv >= lo_y and yv not in present_rows:
                                yv -= 1
                            run_start = yv + 1
                            if run_end - run_start + 1 >= 2:
                                split_y = (run_start + run_end) // 2
                        m_up = ays < split_y
                        m_dn = ~m_up
                        repl = []
                        for m in (m_up, m_dn):
                            if m.any():
                                bbx = pix_bbox(ays[m], axs[m])
                                if bbx is not None:
                                    repl.append({**A, "bbox": bbx, "ys": ays[m], "xs": axs[m]})
                        if len(repl) >= 2:
                            col_frag_recs[ia:ia + 1] = repl
                            changed = True
                            break
                if changed:
                    break

        for rec in col_frag_recs:
            a = rec["anchor"]
            qno = rec["question_no"]
            b = rec["bbox"]
            frags.append({
                "bbox_px": b, "question_no": qno, "col": ci,
                "src": "anchor",
            })
            audit.append({
                "page_col": ci + 1, "kind": "anchor", "anchor": qno,
                "anchor_text": a.get("text", "").strip()[:80],
                "band": rec["band"],
                "bbox_px": b, "col": ci,
            })
        if bands:
            prev_q = bands[-1]["anchor"]["_anchor"]

    return frags, audit, prev_q, stats


# ---------------------------------------------------------------------------
# Qwen call orchestration
# ---------------------------------------------------------------------------

def _call_qwen(client, image_path: Path, prompt: str, max_tokens: int) -> dict[str, Any]:
    last_err = ""
    for attempt in range(2):
        t0 = time.perf_counter()
        resp = client.chat_images(MODEL, [image_path], prompt, max_tokens=max_tokens, temperature=0)
        wall = time.perf_counter() - t0
        data = resp.get("data") if isinstance(resp.get("data"), dict) else {}
        status = resp.get("status")
        err = data.get("error")
        content = client.extract_chat_text(resp)
        if status == 200 and not err and content.strip():
            return {
                "raw_text": content,
                "usage": data.get("usage") or {},
                "seconds": float(resp.get("seconds") or 0.0),
                "wall_seconds": round(wall, 3),
                "status": status,
                "finish_reason": ((data.get("choices") or [{}])[0]).get("finish_reason"),
                "reported_model": data.get("model"),
            }
        last_err = f"ocr_http_{status}: {str(err or 'empty_response')[:200]}"
        if status not in (429, 500, 502, 503, 504) and content.strip():
            break
        if attempt == 0:
            time.sleep(1.5)
    raise RuntimeError(last_err or "qwen3.5-ocr 调用失败")


def _build_usage_records(
    results_by_key: dict[tuple[int, str], dict[str, Any]],
    total_pages: int,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for kind, operation, label in (
        ("regions", QWEN_OPERATION_REGIONS, "题目区域识别"),
        ("lines", QWEN_OPERATION_LINES, "行定位"),
    ):
        items = [res for (page, k), res in results_by_key.items() if k == kind]
        calls = len(items)
        prompt_tokens = completion_tokens = total_tokens = 0
        secs: list[float] = []
        for res in items:
            pt, ct, tt = token_counts(res.get("usage") or {})
            prompt_tokens += pt
            completion_tokens += ct
            total_tokens += tt
            secs.append(float(res.get("seconds") or 0.0))
        cost = qwen_cost_cny(prompt_tokens, completion_tokens)
        max_sec = max(secs) if secs else 0.0
        min_sec = min(secs) if secs else 0.0
        records.append(make_usage(
            "dashscope",
            MODEL,
            operation,
            calls=calls,
            duration_ms=round(max_sec * 1000),
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            cost_cny=cost,
            detail={
                "pages": total_pages,
                "phase_pages": calls,
                "phase": label,
                "min_call_seconds": round(min_sec, 3),
                "max_call_seconds": round(max_sec, 3),
                "sum_call_seconds": round(sum(secs), 3),
                "pricing_note": "按 qwen3.5-ocr 估算价 输入 ¥0.5/M、输出 ¥2/M 统计 token 与费用。",
            },
        ))
    return records


# ---------------------------------------------------------------------------
# Strategy entry
# ---------------------------------------------------------------------------

def run_workflow2(
    page_rows: list[dict],
    run_dir: Path,
    config: dict[str, Any] | None = None,
) -> StrategyResult:
    ensure_runtime_env()
    if not get_env("DASHSCOPE_API_KEY", "QWEN_API_KEY"):
        raise StrategyError("缺少 DASHSCOPE_API_KEY，无法调用 qwen3.5-ocr")
    if not page_rows:
        raise StrategyError("任务没有可切题的页面")

    question_prompt = _load_prompt(QUESTION_PROMPT_FILE)
    line_prompt = _load_prompt(LINE_PROMPT_FILE)

    work = run_dir / "workflow2"
    if work.exists():
        shutil.rmtree(work)
    input_dir = work / "input"
    input_dir.mkdir(parents=True, exist_ok=True)

    page_paths: list[Path] = []
    for idx, row in enumerate(page_rows, 1):
        src = Path(row.get("local_preview_path") or (DATA_DIR / row["preview_path"]))
        dst = input_dir / f"page{idx:04d}.jpg"
        shutil.copyfile(src, dst)
        page_paths.append(dst)
    total_pages = len(page_paths)
    page_sizes: dict[int, tuple[int, int]] = {}
    for pi, p in enumerate(page_paths, 1):
        with Image.open(p) as im:
            page_sizes[pi] = im.size

    t_all = time.perf_counter()
    client = _qwen_module()
    tasks: list[tuple[int, str, Path, str, int]] = []
    for pi, path in enumerate(page_paths, 1):
        tasks.append((pi, "regions", path, question_prompt, MAX_TOKENS_QUESTION))
        tasks.append((pi, "lines", path, line_prompt, MAX_TOKENS_LINES))

    try:
        workers = max(1, int(os.environ.get("JSXST_WORKFLOW2_WORKERS", "6") or 6))
    except Exception:
        workers = 6
    workers = min(workers, len(tasks))

    results_by_key: dict[tuple[int, str], dict[str, Any]] = {}
    errors: list[str] = []
    t_qwen = time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        fut_map = {
            ex.submit(_call_qwen, client, path, prompt, max_tokens): (pi, kind)
            for pi, kind, path, prompt, max_tokens in tasks
        }
        for fut in as_completed(fut_map):
            pi, kind = fut_map[fut]
            try:
                results_by_key[(pi, kind)] = fut.result()
            except Exception as exc:
                errors.append(f"page{pi} {kind}: {type(exc).__name__}: {exc}")
    qwen_wall_ms = round((time.perf_counter() - t_qwen) * 1000)
    usage_records = _build_usage_records(results_by_key, total_pages)
    if errors:
        raise StrategyError("工作流2 qwen3.5-ocr 调用失败: " + "; ".join(errors[:4]), usage_records)

    region_dir = work / "qwen_regions"
    line_dir = work / "qwen_lines"
    region_dir.mkdir(parents=True, exist_ok=True)
    line_dir.mkdir(parents=True, exist_ok=True)

    pages: list[dict[str, Any]] = []
    for pi in range(1, total_pages + 1):
        W, H = page_sizes[pi]
        r_res = results_by_key[(pi, "regions")]
        l_res = results_by_key[(pi, "lines")]
        (region_dir / f"p{pi:03d}.json").write_text(json.dumps({
            "page": pi, "width": W, "height": H, "model": MODEL,
            "prompt": question_prompt, "raw_text": r_res["raw_text"],
            "usage": r_res.get("usage"), "seconds": r_res.get("seconds"),
            "wall_seconds": r_res.get("wall_seconds"), "status": r_res.get("status"),
            "finish_reason": r_res.get("finish_reason"),
            "reported_model": r_res.get("reported_model"),
        }, ensure_ascii=False, indent=2), encoding="utf-8")
        (line_dir / f"p{pi:03d}.json").write_text(json.dumps({
            "page": pi, "width": W, "height": H, "model": MODEL,
            "prompt": line_prompt, "raw_text": l_res["raw_text"],
            "usage": l_res.get("usage"), "seconds": l_res.get("seconds"),
            "wall_seconds": l_res.get("wall_seconds"), "status": l_res.get("status"),
            "finish_reason": l_res.get("finish_reason"),
            "reported_model": l_res.get("reported_model"),
        }, ensure_ascii=False, indent=2), encoding="utf-8")
        raw_boxes = parse_question_boxes(r_res["raw_text"], W, H)
        lines = parse_lines(l_res["raw_text"], W, H)
        has_anchor = any(
            ln.get("_anchor") is not None
            and not ln.get("_header")
            and not ln.get("_footer")
            and not ln.get("_ignored")
            for ln in lines
        )
        if not raw_boxes and not has_anchor:
            raise StrategyError(f"工作流2第 {pi} 页未解析到任何题目框", usage_records)
        if not lines:
            raise StrategyError(f"工作流2第 {pi} 页未解析到任何文字行", usage_records)
        pages.append({
            "page": pi, "width": W, "height": H,
            "raw_boxes": raw_boxes, "lines": lines,
        })

    # Rule post-processing across pages in order (previous anchor carries across pages).
    all_frags: list[dict[str, Any]] = []
    page_audits: list[dict[str, Any]] = []
    page_stats_out: list[dict[str, Any]] = []
    prev_q: int | str | None = None
    total_headers = total_footers = total_dropped = total_split = total_anchor_q = 0
    total_ignored_lines = 0
    anchor_pages = fallback_pages = 0
    for p in pages:
        anchors_here = [
            ln for ln in p["lines"]
            if ln.get("_anchor") is not None
            and not ln.get("_header")
            and not ln.get("_footer")
            and not ln.get("_ignored")
        ]
        if anchors_here:
            method = "anchor_ink"
            frags, audit, prev_q, stats = segment_page_by_anchors(
                p["lines"], page_paths[p["page"] - 1], p["width"], p["height"],
                initial_prev_q=prev_q,
            )
            anchor_pages += 1
            total_headers += int(stats.get("headers_excluded", 0))
            total_footers += int(stats.get("footers_excluded", 0))
            total_anchor_q += int(stats.get("anchors", 0))
            total_ignored_lines += int(stats.get("ignored_lines_excluded", 0))
        else:
            method = "raw_region_fallback"
            frags, audit, prev_q, stats = postprocess_page(
                p["raw_boxes"], p["lines"], p["width"], p["height"], initial_prev_q=prev_q
            )
            fallback_pages += 1
            total_headers += int(stats.get("headers_trimmed", 0))
            total_dropped += int(stats.get("dropped_regions", 0))
            total_split += int(stats.get("boxes_split", 0))
        for f in frags:
            f["page"] = p["page"]
        all_frags.extend(frags)
        page_audits.append({"page": p["page"], "method": method, "audit": audit})
        page_stats_out.append({
            "page": p["page"], "width": p["width"], "height": p["height"],
            "method": method,
            "raw_regions": len(p["raw_boxes"]), "ocr_lines": len(p["lines"]),
            "raw_boxes": p["raw_boxes"], **stats,
        })

    by_q: dict[str, list[dict[str, Any]]] = {}
    for f in all_frags:
        qno = f.get("question_no")
        key = str(qno) if qno is not None else "1"
        by_q.setdefault(key, []).append(f)
    if not by_q:
        raise StrategyError("工作流2后处理没有生成任何题目片段", usage_records)

    def _text_for(frags: list[dict[str, Any]]) -> str:
        parts: list[str] = []
        seen: set[tuple] = set()
        for frag in frags:
            page_no = int(frag["page"])
            box = frag["bbox_px"]
            lines = pages[page_no - 1]["lines"]
            inside = [ln for ln in lines if _center_in(ln, box, 1.0)]
            inside.sort(key=lambda ln: (_cy(ln), ln["bbox_px"][0]))
            for ln in inside:
                if ln.get("_header") or ln.get("_footer") or ln.get("_ignored"):
                    continue
                key = (page_no, ln.get("_idx"))
                if key in seen:
                    continue
                seen.add(key)
                text = str(ln.get("text") or "").strip()
                if text:
                    parts.append(text)
        return "\n".join(parts)[:4000]

    questions: list[dict[str, Any]] = []
    for order_idx, (qno, frags) in enumerate(by_q.items(), 1):
        out_frags: list[dict[str, Any]] = []
        for frag in frags:
            page_no = int(frag["page"])
            W, H = page_sizes[page_no]
            box = frag["bbox_px"]
            out_frags.append({
                "page": page_no,
                "column": int(frag.get("col")) + 1 if frag.get("col") is not None else None,
                "bbox_px": [round(float(v), 1) for v in box],
                "bbox_norm": [
                    round(max(0.0, min(1.0, float(box[0]) / W)), 6),
                    round(max(0.0, min(1.0, float(box[1]) / H)), 6),
                    round(max(0.0, min(1.0, float(box[2]) / W)), 6),
                    round(max(0.0, min(1.0, float(box[3]) / H)), 6),
                ],
                # White out the delivery pad outside the fragment itself so
                # adjacent headers / neighbour lines never leak into the crop.
                "mask_rects": [[float(box[0]), float(box[1]), float(box[2]), float(box[3])]],
            })
        questions.append({
            "order": order_idx,
            "question_no": qno,
            "page": out_frags[0]["page"],
            "fragments": out_frags,
            "text": _text_for(frags),
            "crop_path": None,
            "source": {
                "raw_regions": sorted({
                    int(frag["src_region"]) for frag in frags if frag.get("src_region") is not None
                }),
                "rule_sources": sorted({
                    str(frag["src"]) for frag in frags if frag.get("src")
                }),
                "assigned_by": [frag.get("assigned_by") for frag in frags if frag.get("assigned_by")],
                "pages": sorted({int(frag["page"]) for frag in frags}),
            },
        })

    total_real_wall_ms = round((time.perf_counter() - t_all) * 1000)
    raw_regions_total = sum(len(p["raw_boxes"]) for p in pages)
    lines_total = sum(len(p["lines"]) for p in pages)
    total_frags = sum(len(q["fragments"]) for q in questions)

    predictions_doc = {
        "strategy": "workflow2",
        "total_pages": total_pages,
        "page_stats": page_stats_out,
        "audit": page_audits,
        "questions": questions,
    }
    (work / "predictions.json").write_text(
        json.dumps(predictions_doc, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # Enrich usage details with parsed counts.
    for u in usage_records:
        if u.get("operation") == QWEN_OPERATION_REGIONS:
            u.setdefault("detail", {})["raw_regions"] = raw_regions_total
        elif u.get("operation") == QWEN_OPERATION_LINES:
            u.setdefault("detail", {})["ocr_lines"] = lines_total

    return StrategyResult(
        questions=questions,
        usage=usage_records,
        total_pages=total_pages,
        meta={
            "pages": total_pages,
            "raw_regions": raw_regions_total,
            "ocr_lines": lines_total,
            "headers_trimmed": total_headers,
            "headers_excluded": total_headers,
            "footers_excluded": total_footers,
            "non_question_lines_excluded": total_ignored_lines,
            "anchor_questions": total_anchor_q,
            "anchor_ink_pages": anchor_pages,
            "fallback_pages": fallback_pages,
            "dropped_header_only_regions": total_dropped,
            "boxes_split": total_split,
            "question_count": len(questions),
            "fragment_count": total_frags,
            "page_stats": page_stats_out,
            "qwen_wall_ms": qwen_wall_ms,
            "total_real_wall_ms": total_real_wall_ms,
            "config": {},
            "strategy_note": (
                "切题工作流2：qwen3.5-ocr 直接识别每页题目框 + qwen3.5-ocr 行定位 "
                "→ 规则后处理：优先用题号锚点+页面墨迹包围盒切分（屏蔽“一、选择题”等可能跨行的大题标题、"
                "页码，以及首个大题标题前的“注意事项/考生须知”说明块，不把说明编号当题号；"
                "按空白间隙拆开相邻题，公式/配图上沿随下一题，跨栏/跨页前缀归上一题）；"
                "无题号锚点的页回退到原始题目框裁标题/拆分/归并 → 片段/裁图交付。"
            ),
        },
    )