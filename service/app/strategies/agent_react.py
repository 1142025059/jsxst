"""Strict ReAct question-splitting Agent strategy.

The controller (deepseek-flash) is given the page images plus the initial
qwen3.5-ocr question-region result, then runs a classic
Thought -> Action -> Observation loop with generic tools.  All semantic
question-boundary decisions are made by the Agent; this module only exposes
tools, validates coordinates, records traces and packages the final result.
"""
from __future__ import annotations

import base64
import hashlib
import http.client
import json
import os
import re
import shutil
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ..config import DATA_DIR, get_env
from . import workflow2 as w2
from .common import (
    StrategyError,
    StrategyResult,
    deepseek_cost_cny,
    make_usage,
    qwen_cost_cny,
    token_counts,
)

STRATEGY_ID = "agent_react"
MODEL_OCR = w2.MODEL
MODEL_AGENT = "deepseek-flash"
SOP_FILE = Path(__file__).resolve().parent / "prompts" / "agent_react_skill.md"
DEFAULT_MAX_STEPS = 64
MAX_DS_TOKENS = 8192
DEEPSEEK_HOST = "api.deepseek.com"
DEEPSEEK_PATH = "/chat/completions"


# ---------------------------------------------------------------------------
# Generic helpers
# ---------------------------------------------------------------------------

def _sanitize_for_trace(obj: Any) -> Any:
    """Remove base64 payloads / huge data URIs from trace records."""
    if isinstance(obj, str):
        if obj.startswith("data:image"):
            return "<image data uri omitted>"
        if len(obj) > 20000:
            return obj[:20000] + f"...<truncated {len(obj) - 20000} chars>"
        return obj
    if isinstance(obj, list):
        return [_sanitize_for_trace(x) for x in obj]
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            if k in ("data", "base64", "image_base64"):
                out[k] = "<omitted>"
            else:
                out[k] = _sanitize_for_trace(v)
        return out
    return obj


def _img_data_uri(path: str | Path) -> str:
    p = Path(path)
    suffix = p.suffix.lower()
    mime = "image/png" if suffix == ".png" else "image/jpeg"
    return f"data:{mime};base64," + base64.b64encode(p.read_bytes()).decode("ascii")


def _load_font(size: int) -> ImageFont.ImageFont:
    for fp in (
        "C:/Windows/Fonts/msyh.ttc",
        "C:/Windows/Fonts/simhei.ttf",
        "C:/Windows/Fonts/arial.ttf",
    ):
        try:
            if Path(fp).exists():
                return ImageFont.truetype(fp, size=size)
        except Exception:
            pass
    return ImageFont.load_default()


def _clip_box(box: list[float], W: int, H: int) -> list[float]:
    x0, y0, x1, y1 = [float(v) for v in box]
    x0, x1 = sorted((x0, x1))
    y0, y1 = sorted((y0, y1))
    x0 = max(0.0, min(float(W), x0))
    x1 = max(0.0, min(float(W), x1))
    y0 = max(0.0, min(float(H), y0))
    y1 = max(0.0, min(float(H), y1))
    return [x0, y0, x1, y1]


def _parse_box(val: Any, W: int, H: int) -> list[float] | None:
    if isinstance(val, dict):
        val = val.get("bbox") or val.get("bbox_px") or val.get("bbox_2d")
    if not isinstance(val, (list, tuple)) or len(val) != 4:
        return None
    try:
        b = [float(v) for v in val]
    except Exception:
        return None
    b = _clip_box(b, W, H)
    if b[2] - b[0] < 2 or b[3] - b[1] < 2:
        return None
    return [round(v, 1) for v in b]


def _normalize_questions(raw: Any, page_sizes: dict[int, tuple[int, int]]) -> list[dict[str, Any]]:
    if isinstance(raw, dict):
        raw = raw.get("questions")
    if not isinstance(raw, list) or not raw:
        raise ValueError("questions 必须是非空数组")
    out: list[dict[str, Any]] = []
    for qi, q in enumerate(raw, 1):
        if not isinstance(q, dict):
            raise ValueError(f"第 {qi} 道题不是对象")
        num = q.get("number", q.get("question_no", q.get("id")))
        num = str(num).strip() if num is not None else ""
        if not num:
            num = str(qi)
        frags_raw = q.get("fragments")
        if frags_raw is None and ("bbox" in q or "bbox_px" in q):
            frags_raw = [{"page": q.get("page", 1), "bbox": q.get("bbox", q.get("bbox_px"))}]
        if not isinstance(frags_raw, list) or not frags_raw:
            raise ValueError(f"第 {qi} 题（{num}）没有 fragments")
        frags: list[dict[str, Any]] = []
        for fi, f in enumerate(frags_raw, 1):
            if not isinstance(f, dict):
                raise ValueError(f"第 {qi} 题片段 {fi} 不是对象")
            try:
                pg = int(f.get("page"))
            except Exception:
                raise ValueError(f"第 {qi} 题片段 {fi} 缺少合法 page")
            if pg not in page_sizes:
                raise ValueError(f"第 {qi} 题片段 {fi} page={pg} 超出页面范围 1..{len(page_sizes)}")
            W, H = page_sizes[pg]
            b = _parse_box(f.get("bbox", f.get("bbox_px")), W, H)
            if b is None:
                raise ValueError(f"第 {qi} 题片段 {fi} bbox 非法（应为原图像素 [x0,y0,x1,y1]）")
            frags.append({"page": pg, "bbox": b})
        out.append({"number": num, "fragments": frags})
    return out


def _questions_to_text(questions: list[dict[str, Any]]) -> str:
    lines = []
    for i, q in enumerate(questions, 1):
        fs = []
        for j, f in enumerate(q.get("fragments") or [], 1):
            b = f["bbox"]
            fs.append(f"p{f['page']} [{int(round(b[0]))},{int(round(b[1]))},{int(round(b[2]))},{int(round(b[3]))}]")
        lines.append(f"{i}. 题号={q.get('number')} | " + " ; ".join(fs))
    return "\n".join(lines) if lines else "(空)"


# ---------------------------------------------------------------------------
# DeepSeek controller client
# ---------------------------------------------------------------------------

def _deepseek_chat(messages: list[dict[str, Any]], max_tokens: int = MAX_DS_TOKENS,
                   temperature: float = 0.0, timeout: int = 240) -> dict[str, Any]:
    key = (get_env("DEEPSEEK_API_KEY") or "").strip()
    if not key:
        raise RuntimeError("DEEPSEEK_API_KEY 未配置")
    payload = {
        "model": MODEL_AGENT,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": False,
        "thinking": {"type": "disabled"},
        "response_format": {"type": "json_object"},
    }
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    last_err: Exception | None = None
    for attempt in range(3):
        conn = http.client.HTTPSConnection(DEEPSEEK_HOST, timeout=timeout)
        t0 = time.perf_counter()
        try:
            conn.request("POST", DEEPSEEK_PATH, body, {
                "Content-Type": "application/json",
                "Authorization": "Bearer " + key,
            })
            r = conn.getresponse()
            raw = r.read().decode("utf-8", "replace")
            sec = round(time.perf_counter() - t0, 3)
            if r.status != 200:
                # Keep only a short safe error snippet; never include credentials.
                try:
                    data = json.loads(raw)
                    msg = ((data.get("error") or {}).get("message") if isinstance(data, dict) else None) or raw[:500]
                except Exception:
                    msg = raw[:500]
                if r.status in (429, 500, 502, 503, 504) and attempt < 2:
                    last_err = RuntimeError(f"DeepSeek HTTP {r.status}: {msg}")
                    time.sleep(2.0 * (attempt + 1))
                    continue
                raise RuntimeError(f"DeepSeek HTTP {r.status}: {msg}")
            data = json.loads(raw)
            content = ""
            try:
                content = data["choices"][0]["message"].get("content") or ""
            except Exception:
                pass
            usage = data.get("usage") or {}
            return {"content": content, "usage": usage, "seconds": sec,
                    "finish_reason": ((data.get("choices") or [{}])[0].get("finish_reason"))}
        except Exception as exc:
            last_err = exc
            if attempt < 2:
                time.sleep(2.0 * (attempt + 1))
                continue
            raise
        finally:
            conn.close()
    raise last_err or RuntimeError("DeepSeek 调用失败")


# ---------------------------------------------------------------------------
# ReAct Agent
# ---------------------------------------------------------------------------

TOOL_SPECS: dict[str, dict[str, Any]] = {
    "ocr_lines": {
        "description": "对指定页面（或页面内的一个矩形区域）调用 qwen3.5-ocr 做文字行定位，返回文字行及其原图像素 bbox。用于核对题号、题干、选项、标题、页脚等。",
        "input": {"page": "int, 1-based", "bbox": "optional [x0,y0,x1,y1] 原图像素区域，省略=整页"},
    },
    "ocr_question_regions": {
        "description": "对指定页面或页面区域重新调用 qwen3.5-ocr 的题目区域识别提示词，返回候选矩形框（原图像素坐标）和原始输出摘要。",
        "input": {"page": "int, 1-based", "bbox": "optional [x0,y0,x1,y1] 原图像素区域，省略=整页"},
    },
    "render_overlay": {
        "description": "在指定页面上绘制边界框并返回带标注图片，用于人工式视觉检查。省略 boxes 时绘制当前候选结果；也可传 boxes 临时检查。",
        "input": {"page": "int, 1-based", "boxes": "optional [[x0,y0,x1,y1], ...] 或 [{label,bbox}, ...]",
                  "labels": "optional [str, ...] 与 boxes 对应"},
    },
    "crop_page": {
        "description": "裁剪并适当放大页面区域，返回图片用于查看细节（标题、配图、截断边缘、跨栏处等）。可传 show_candidates=true 把当前候选框叠加在裁剪图上检查边界。",
        "input": {"page": "int, 1-based", "bbox": "[x0,y0,x1,y1] 原图像素区域", "scale": "optional float 放大倍数（默认自动）",
                  "show_candidates": "optional bool 默认 false"},
    },
    "ink_profile": {
        "description": "查看指定页面区域在 y 方向（逐行）或 x 方向（逐列）的墨迹空白带，用于在相邻题非常接近时选择不切到墨迹的边界线；返回 ROI 内墨迹总范围与空白带列表。",
        "input": {"page": "int, 1-based", "bbox": "optional [x0,y0,x1,y1] 原图像素区域，省略=整页",
                  "axis": "optional 'y' 或 'x'，默认 'y'", "min_gap": "optional int 最小空白带长度，默认 3"},
    },
    "set_candidates": {
        "description": "用你整理后的完整题目列表替换当前候选结果。题号按阅读顺序；同一题多个片段放同一个 fragments 数组。执行后会自动返回受影响页面的当前切题结果叠加图，供你观察实际框选效果。",
        "input": {"questions": [{"number": "题号", "fragments": [{"page": 1, "bbox": "[x0,y0,x1,y1]"}]}]},
    },
    "get_candidates": {
        "description": "查看当前候选题目列表及各片段坐标。",
        "input": {},
    },
    "snap_candidates_to_ink": {
        "description": "将当前候选结果的每个片段框收紧到该框内（按 gray<170 口径）的墨迹外接矩形；只调整框边缘，不改变题目归属。可传 pad 像素可选扩张（默认 0）。执行后会自动返回发生变化页面的收紧结果叠加图，供你继续观察。",
        "input": {"pad": "optional int, 默认 0"},
    },
    "geometry_check": {
        "description": "检查当前候选结果（或你传入的 questions）的空框、越界、重复题号、不同题目片段之间的重叠等几何问题。",
        "input": {"questions": "optional 同 set_candidates；省略检查当前候选"},
    },
    "finish": {
        "description": "当你已经观察过当前候选结果的最新叠加图/局部裁剪图，并确认当前结果完全正确时调用，结束 Agent。可同时传入最终 questions；省略则使用当前候选结果。",
        "input": {"questions": "optional 最终题目列表；省略使用当前候选", "reason": "str 简述确认依据"},
    },
}


def _draw_box_label(dr: ImageDraw.ImageDraw, W: int, H: int, lab: str, box: tuple[int, int, int, int],
                    col: tuple[int, int, int], font: ImageFont.ImageFont) -> None:
    """Draw a label outside the box horizontally (left/right) when possible so it never hides
    content in a neighboring question or header above the box."""
    x0, y0, x1, y1 = box
    tl = dr.textbbox((0, 0), lab, font=font)
    tw, th = tl[2] - tl[0], tl[3] - tl[1]
    bw, bh = tw + 8, th + 6
    ty = max(0, min(H - bh, y0))
    if x0 - bw - 3 >= 0:
        tx = x0 - bw - 3
    elif x1 + bw + 3 <= W:
        tx = x1 + 3
    else:
        # fall back inside top-left; still better than covering a header/question above
        tx, ty = x0 + 1, y0 + 1
    dr.rectangle([tx, ty, tx + bw, ty + bh], fill=col)
    dr.text((tx + 4, ty + 2), lab, fill=(255, 255, 255), font=font)


class ReactAgent:
    def __init__(self, page_paths: list[Path], work: Path, config: dict[str, Any]):
        self.page_paths = [Path(p) for p in page_paths]
        self.work = Path(work)
        self.work.mkdir(parents=True, exist_ok=True)
        self.config = config or {}
        self.obs_dir = self.work / "observations"
        self.tool_dir = self.work / "tool_outputs"
        self.obs_dir.mkdir(parents=True, exist_ok=True)
        self.tool_dir.mkdir(parents=True, exist_ok=True)
        self.page_sizes: dict[int, tuple[int, int]] = {}
        for i, p in enumerate(self.page_paths, 1):
            with Image.open(p) as im:
                self.page_sizes[i] = (im.width, im.height)
        self.client_qwen = w2._qwen_module()
        self.qwen_usage_events: list[dict[str, Any]] = []
        self.ds_usage_events: list[dict[str, Any]] = []
        self.initial_regions: dict[int, dict[str, Any]] = {}
        self.initial_overlay_paths: dict[int, Path] = {}
        self.candidates: list[dict[str, Any]] = []
        self.final_questions: list[dict[str, Any]] | None = None
        self.finish_reason = ""
        self.trace_steps: list[dict[str, Any]] = []
        self.trace_started = time.time()
        self.lines_cache: dict[tuple, list[dict[str, Any]]] = {}
        self.session_id = self.work.parent.name if self.work.parent else "run"
        try:
            self.max_steps = int(self.config.get("max_steps")
                                 or os.environ.get("JSXST_REACT_MAX_STEPS", DEFAULT_MAX_STEPS))
        except Exception:
            self.max_steps = DEFAULT_MAX_STEPS
        self.max_steps = max(1, min(64, self.max_steps))

    # ---- qwen wrapper -------------------------------------------------
    def _qwen_call(self, image_path: Path, prompt: str, max_tokens: int,
                   operation: str) -> dict[str, Any]:
        t0 = time.perf_counter()
        res = w2._call_qwen(self.client_qwen, image_path, prompt, max_tokens)
        sec = round(time.perf_counter() - t0, 3)
        self.qwen_usage_events.append({
            "operation": operation,
            "usage": res.get("usage") or {},
            "seconds": sec,
            "status": res.get("status"),
        })
        return res

    def _usage_records(self) -> list[dict[str, Any]]:
        records: list[dict[str, Any]] = []
        by_op: dict[str, list[dict[str, Any]]] = {}
        for ev in self.qwen_usage_events:
            by_op.setdefault(ev["operation"], []).append(ev)
        for op, evs in by_op.items():
            pt = ct = tt = 0
            dur = 0
            for ev in evs:
                p, c, t = token_counts(ev.get("usage"))
                pt += p
                ct += c
                tt += t
                dur += int(round((ev.get("seconds") or 0) * 1000))
            cost = sum(qwen_cost_cny(*token_counts(ev.get("usage"))[:2]) for ev in evs)
            records.append(make_usage(
                "dashscope", MODEL_OCR, op, calls=len(evs), duration_ms=dur,
                prompt_tokens=pt, completion_tokens=ct, total_tokens=tt,
                cost_cny=cost, detail={"events": len(evs)},
            ))
        if self.ds_usage_events:
            pt = ct = tt = 0
            dur = 0
            cost = 0.0
            for ev in self.ds_usage_events:
                p, c, t = token_counts(ev.get("usage"))
                pt += p
                ct += c
                tt += t
                dur += int(round((ev.get("seconds") or 0) * 1000))
                cost += deepseek_cost_cny(ev.get("usage"))
            records.append(make_usage(
                "deepseek", MODEL_AGENT, "react_agent_step", calls=len(self.ds_usage_events),
                duration_ms=dur, prompt_tokens=pt, completion_tokens=ct,
                total_tokens=tt, cost_cny=cost,
                detail={"steps": len(self.ds_usage_events)},
            ))
        return records

    # ---- initial qwen regions ----------------------------------------
    def run_initial_regions(self) -> None:
        prompt = w2.QUESTION_PROMPT_FILE.read_text(encoding="utf-8")
        tasks = list(enumerate(self.page_paths, 1))
        results: dict[int, dict[str, Any]] = {}
        errors: list[str] = []
        workers = min(4, len(tasks)) or 1
        with ThreadPoolExecutor(max_workers=workers) as ex:
            fut_map = {
                ex.submit(self._qwen_call, path, prompt, w2.MAX_TOKENS_QUESTION,
                          "initial_question_regions"): (pi, path)
                for pi, path in tasks
            }
            for fut in as_completed(fut_map):
                pi, _ = fut_map[fut]
                try:
                    results[pi] = fut.result()
                except Exception as exc:
                    errors.append(f"p{pi}: {type(exc).__name__}: {exc}")
        out_dir = self.work / "initial_regions"
        out_dir.mkdir(parents=True, exist_ok=True)
        boxes_all: list[dict[str, Any]] = []
        seq = 0
        for pi in range(1, len(self.page_paths) + 1):
            W, H = self.page_sizes[pi]
            item = results.get(pi)
            raw_text = (item or {}).get("raw_text") or ""
            boxes = w2.parse_question_boxes(raw_text, W, H) if raw_text else []
            err = next((e for e in errors if e.startswith(f"p{pi}:")), "")
            self.initial_regions[pi] = {
                "page": pi, "width": W, "height": H,
                "model": MODEL_OCR, "prompt": prompt,
                "raw_text": raw_text, "boxes": boxes, "error": err,
                "usage": (item or {}).get("usage"), "seconds": (item or {}).get("seconds"),
            }
            (out_dir / f"p{pi:03d}.json").write_text(json.dumps({
                "page": pi, "width": W, "height": H, "model": MODEL_OCR,
                "prompt": prompt, "raw_text": raw_text, "parsed_boxes_px": boxes,
                "error": err, "usage": (item or {}).get("usage"),
                "seconds": (item or {}).get("seconds"),
            }, ensure_ascii=False, indent=2), encoding="utf-8")
            for b in boxes:
                seq += 1
                boxes_all.append({"number": f"C{seq}", "fragments": [{"page": pi, "bbox": [float(v) for v in b]}]})
        self.candidates = boxes_all
        for pi in range(1, len(self.page_paths) + 1):
            items: list[tuple[str, list[float]]] = []
            for i, b in enumerate(self.initial_regions[pi].get("boxes") or [], 1):
                items.append((f"C{i}", [float(v) for v in b]))
            if items:
                out_path = self.obs_dir / f"initial_overlay_p{pi}.jpg"
                self._draw_overlay_to_file(pi, items, out_path)
                self.initial_overlay_paths[pi] = out_path

    # ---- tool implementations -----------------------------------------
    def tool_ocr_lines(self, args: dict[str, Any], step: int) -> tuple[str, list[Path]]:
        page = int(args.get("page"))
        if page not in self.page_sizes:
            raise ValueError(f"page 必须在 1..{len(self.page_sizes)} 之间")
        W, H = self.page_sizes[page]
        roi_raw = args.get("bbox")
        roi = None
        if roi_raw is not None:
            roi = _parse_box(roi_raw, W, H)
            if roi is None:
                raise ValueError("bbox 非法")
            key = (page, tuple(round(v, 1) for v in roi))
        else:
            key = (page, None)
        if key in self.lines_cache:
            lines = self.lines_cache[key]
            meta = {"cached": True, "page": page, "roi": roi, "width": W, "height": H}
            return self._format_lines_obs(meta, lines), []
        img_path = self.page_paths[page - 1]
        crop_path = None
        ox = oy = 0.0
        cw, ch = W, H
        if roi is not None:
            crop = Image.open(img_path).convert("RGB").crop(
                (int(round(roi[0])), int(round(roi[1])), int(round(roi[2])), int(round(roi[3])))
            )
            cw, ch = crop.width, crop.height
            crop_path = self.tool_dir / f"step{step:02d}_lines_roi_p{page}.jpg"
            crop.save(crop_path, quality=92)
            img_path = crop_path
            ox, oy = roi[0], roi[1]
        prompt = w2.LINE_PROMPT_FILE.read_text(encoding="utf-8")
        res = self._qwen_call(Path(img_path), prompt, w2.MAX_TOKENS_LINES, "agent_line_localization")
        parsed = w2.parse_lines(res.get("raw_text") or "", int(cw), int(ch))
        lines = []
        for idx, ln in enumerate(parsed):  # preserve qwen order (already top-down)
            b = ln["bbox_px"]
            lines.append({
                "idx": idx,
                "bbox_px": [round(float(b[0]) + ox, 1), round(float(b[1]) + oy, 1),
                            round(float(b[2]) + ox, 1), round(float(b[3]) + oy, 1)],
                "text": str(ln.get("text") or ""),
            })
        self.lines_cache[key] = lines
        meta = {"cached": False, "page": page, "roi": roi, "width": W, "height": H}
        (self.tool_dir / f"step{step:02d}_lines_p{page}.json").write_text(json.dumps({
            **meta, "raw_text": res.get("raw_text") or "", "lines": lines,
        }, ensure_ascii=False, indent=2), encoding="utf-8")
        return self._format_lines_obs(meta, lines), []

    def _format_lines_obs(self, meta: dict[str, Any], lines: list[dict[str, Any]]) -> str:
        page = meta["page"]
        roi = meta.get("roi")
        head = f"qwen3.5-ocr 文字行定位结果 page={page}"
        if roi:
            head += f" ROI=[{int(roi[0])},{int(roi[1])},{int(roi[2])},{int(roi[3])}]"
        head += f" 页面尺寸={meta['width']}x{meta['height']} 共 {len(lines)} 行" + ("（缓存）" if meta.get("cached") else "")
        out = [head, "说明：每行格式 L序号 | [x0,y0,x1,y1] | 文本"]
        for i, ln in enumerate(lines, 1):
            b = ln["bbox_px"]
            txt = str(ln["text"]).replace("\n", " ")
            out.append(f"L{i} | [{int(round(b[0]))},{int(round(b[1]))},{int(round(b[2]))},{int(round(b[3]))}] | {txt}")
        return "\n".join(out)

    def tool_ocr_question_regions(self, args: dict[str, Any], step: int) -> tuple[str, list[Path]]:
        page = int(args.get("page"))
        if page not in self.page_sizes:
            raise ValueError(f"page 必须在 1..{len(self.page_sizes)} 之间")
        W, H = self.page_sizes[page]
        roi = None
        if args.get("bbox") is not None:
            roi = _parse_box(args.get("bbox"), W, H)
            if roi is None:
                raise ValueError("bbox 非法")
        img_path = self.page_paths[page - 1]
        ox = oy = 0.0
        cw, ch = W, H
        if roi is not None:
            crop = Image.open(img_path).convert("RGB").crop(
                (int(round(roi[0])), int(round(roi[1])), int(round(roi[2])), int(round(roi[3])))
            )
            cw, ch = crop.width, crop.height
            crop_path = self.tool_dir / f"step{step:02d}_regions_roi_p{page}.jpg"
            crop.save(crop_path, quality=92)
            img_path = crop_path
            ox, oy = roi[0], roi[1]
        prompt = w2.QUESTION_PROMPT_FILE.read_text(encoding="utf-8")
        res = self._qwen_call(Path(img_path), prompt, w2.MAX_TOKENS_QUESTION, "agent_question_regions")
        raw = res.get("raw_text") or ""
        boxes = w2.parse_question_boxes(raw, int(cw), int(ch))
        mapped = []
        for b in boxes:
            mapped.append([round(b[0] + ox, 1), round(b[1] + oy, 1),
                           round(b[2] + ox, 1), round(b[3] + oy, 1)])
        (self.tool_dir / f"step{step:02d}_regions_p{page}.json").write_text(json.dumps({
            "page": page, "roi": roi, "width": W, "height": H,
            "raw_text": raw, "boxes_px": mapped,
        }, ensure_ascii=False, indent=2), encoding="utf-8")
        head = f"qwen3.5-ocr 题目区域识别 page={page}"
        if roi:
            head += f" ROI=[{int(roi[0])},{int(roi[1])},{int(roi[2])},{int(roi[3])}]"
        head += f" 共解析出 {len(mapped)} 个框："
        lines = [head]
        for i, b in enumerate(mapped, 1):
            lines.append(f"R{i} | [{int(round(b[0]))},{int(round(b[1]))},{int(round(b[2]))},{int(round(b[3]))}]")
        if not mapped:
            lines.append("(未解析出框)")
        lines.append("原始输出摘要：" + raw[:2500] + ("..." if len(raw) > 2500 else ""))
        return "\n".join(lines), []

    def _resolve_boxes_for_render(self, args: dict[str, Any], page: int) -> list[tuple[str, list[float]]]:
        W, H = self.page_sizes[page]
        boxes_arg = args.get("boxes")
        labels_arg = args.get("labels")
        out: list[tuple[str, list[float]]] = []
        if boxes_arg is None:
            for q in self.candidates:
                num = str(q.get("number"))
                frags = [f for f in q.get("fragments", []) if int(f.get("page")) == page]
                for fi, f in enumerate(frags, 1):
                    b = _parse_box(f.get("bbox"), W, H)
                    if b:
                        lab = f"Q{num}" if len(frags) == 1 else f"Q{num}.{fi}"
                        out.append((lab, b))
        else:
            if not isinstance(boxes_arg, list):
                raise ValueError("boxes 必须是数组")
            for i, item in enumerate(boxes_arg, 1):
                lab = None
                val = item
                if isinstance(item, dict):
                    lab = item.get("label") or item.get("name")
                    val = item.get("bbox", item.get("bbox_px"))
                b = _parse_box(val, W, H)
                if b is None:
                    continue
                if not lab and isinstance(labels_arg, list) and i - 1 < len(labels_arg):
                    lab = str(labels_arg[i - 1])
                out.append((str(lab) if lab else f"B{i}", b))
        return out

    def _draw_overlay_to_file(self, page: int, items: list[tuple[str, list[float]]], out_path: Path) -> Path:
        W, H = self.page_sizes[page]
        im = Image.open(self.page_paths[page - 1]).convert("RGB")
        dr = ImageDraw.Draw(im)
        palette = [(220, 30, 30), (30, 110, 220), (20, 160, 60), (200, 120, 0),
                   (150, 40, 200), (0, 160, 160), (200, 40, 120), (90, 90, 90)]
        lw = max(3, W // 450)
        fsize = max(18, H // 80)
        font = _load_font(fsize)
        for i, (lab, b) in enumerate(items):
            col = palette[i % len(palette)]
            x0, y0, x1, y1 = [int(round(v)) for v in b]
            dr.rectangle([x0, y0, x1, y1], outline=col, width=lw)
            _draw_box_label(dr, W, H, lab, (x0, y0, x1, y1), col, font)
        im.save(out_path, quality=90)
        return out_path

    def _candidate_page_signature(self) -> dict[int, list[tuple]]:
        sig: dict[int, list[tuple]] = {}
        for q in self.candidates:
            num = str(q.get("number"))
            for f in q.get("fragments", []):
                pg = int(f["page"])
                sig.setdefault(pg, []).append(
                    (num, tuple(round(float(v), 1) for v in f["bbox"])))
        return {pg: sorted(v) for pg, v in sig.items()}

    def _auto_overlay_candidates(self, changed_pages: list[int], step: int
                                 ) -> tuple[list[Path], list[int]]:
        """Render current candidates for pages whose candidate state changed.
        This is returned as the observation image of a state-changing action so the
        Agent always sees the current cut result it just produced."""
        paths: list[Path] = []
        rendered: list[int] = []
        for pg in sorted(changed_pages):
            items = self._resolve_boxes_for_render({}, pg)
            if not items:
                continue
            out_path = self.obs_dir / f"step{step:02d}_overlay_p{pg}.jpg"
            self._draw_overlay_to_file(pg, items, out_path)
            paths.append(out_path)
            rendered.append(pg)
        return paths, rendered

    def tool_render_overlay(self, args: dict[str, Any], step: int) -> tuple[str, list[Path]]:
        page = int(args.get("page"))
        if page not in self.page_sizes:
            raise ValueError(f"page 必须在 1..{len(self.page_sizes)} 之间")
        items = self._resolve_boxes_for_render(args, page)
        out_path = self.obs_dir / f"step{step:02d}_overlay_p{page}.jpg"
        self._draw_overlay_to_file(page, items, out_path)
        text = f"已渲染 page={page} 共 {len(items)} 个框：" + "; ".join(
            f"{lab}=[{int(round(b[0]))},{int(round(b[1]))},{int(round(b[2]))},{int(round(b[3]))}]"
            for lab, b in items
        )
        return text, [out_path]

    def tool_crop_page(self, args: dict[str, Any], step: int) -> tuple[str, list[Path]]:
        page = int(args.get("page"))
        if page not in self.page_sizes:
            raise ValueError(f"page 必须在 1..{len(self.page_sizes)} 之间")
        W, H = self.page_sizes[page]
        b = _parse_box(args.get("bbox"), W, H)
        if b is None:
            raise ValueError("bbox 非法")
        x0, y0, x1, y1 = [int(round(v)) for v in b]
        base_img = Image.open(self.page_paths[page - 1]).convert("RGB")
        crop = base_img.crop((x0, y0, x1, y1))
        if bool(args.get("show_candidates")):
            dr = ImageDraw.Draw(crop)
            font = _load_font(max(14, min(34, int(crop.width / 45))))
            palette = [(220, 30, 30), (30, 110, 220), (20, 160, 60), (200, 120, 0),
                       (150, 40, 200), (0, 160, 160), (200, 40, 120), (90, 90, 90)]
            for qi, q in enumerate(self.candidates):
                num = str(q.get("number"))
                col = palette[qi % len(palette)]
                frags = [f for f in q.get("fragments", []) if int(f.get("page")) == page]
                for fi, f in enumerate(frags, 1):
                    qb = _clip_box(f["bbox"], W, H)
                    rx0, ry0, rx1, ry1 = [int(round(v)) for v in qb]
                    if rx1 < x0 or rx0 > x1 or ry1 < y0 or ry0 > y1:
                        continue
                    lab = f"Q{num}" if len(frags) == 1 else f"Q{num}.{fi}"
                    dr.rectangle([rx0 - x0, ry0 - y0, rx1 - x0, ry1 - y0], outline=col, width=3)
                    _draw_box_label(dr, crop.width, crop.height, lab,
                                    (rx0 - x0, ry0 - y0, rx1 - x0, ry1 - y0), col, font)
        cw, ch = crop.size
        if args.get("scale") is not None:
            scale = float(args.get("scale"))
        else:
            scale = max(1.0, min(2.5, 1200.0 / max(1, max(cw, ch))))
        scale = max(0.25, min(4.0, scale))
        nw, nh = max(1, int(round(cw * scale))), max(1, int(round(ch * scale)))
        if scale != 1.0:
            crop = crop.resize((nw, nh), Image.LANCZOS)
        # cap output size
        if max(crop.width, crop.height) > 1800:
            r = 1800.0 / max(crop.width, crop.height)
            crop = crop.resize((max(1, int(crop.width * r)), max(1, int(crop.height * r))), Image.LANCZOS)
        out_path = self.obs_dir / f"step{step:02d}_crop_p{page}.jpg"
        crop.save(out_path, quality=92)
        return (f"已裁剪 page={page} bbox=[{x0},{y0},{x1},{y1}] "
                f"原图尺寸 {W}x{H}，裁剪后显示尺寸 {crop.width}x{crop.height}"), [out_path]

    def tool_ink_profile(self, args: dict[str, Any]) -> tuple[str, list[Path]]:
        page = int(args.get("page"))
        if page not in self.page_sizes:
            raise ValueError(f"page 必须在 1..{len(self.page_sizes)} 之间")
        W, H = self.page_sizes[page]
        roi = None
        if args.get("bbox") is not None:
            roi = _parse_box(args.get("bbox"), W, H)
            if roi is None:
                raise ValueError("bbox 非法")
        axis = str(args.get("axis") or "y").strip().lower()
        if axis not in ("x", "y"):
            raise ValueError("axis 只能是 'x' 或 'y'")
        try:
            min_gap = max(1, int(args.get("min_gap") or 3))
        except Exception:
            min_gap = 3
        arr = np.asarray(Image.open(self.page_paths[page - 1]).convert("L"))
        if roi is None:
            rx0, ry0, rx1, ry1 = 0, 0, W, H
        else:
            rx0, ry0, rx1, ry1 = [int(round(v)) for v in roi]
            rx0, ry0 = max(0, rx0), max(0, ry0)
            rx1, ry1 = min(W, rx1), min(H, ry1)
        sub = arr[ry0:ry1, rx0:rx1] < 170
        if axis == "y":
            proj = sub.any(axis=1)
            origin, limit = ry0, ry1
        else:
            proj = sub.any(axis=0)
            origin, limit = rx0, rx1
        ink_idx = np.where(proj)[0]
        if ink_idx.size == 0:
            return f"ink_profile page={page} bbox=[{rx0},{ry0},{rx1},{ry1}] axis={axis}: 该区域没有墨迹。", []
        span_a, span_b = int(origin + ink_idx.min()), int(origin + ink_idx.max() + 1)
        gaps: list[str] = []
        run_start = None
        for i, has_ink in enumerate(proj.tolist()):
            if not has_ink:
                if run_start is None:
                    run_start = i
            else:
                if run_start is not None:
                    glen = i - run_start
                    if glen >= min_gap:
                        gaps.append(f"{axis}={origin + run_start}..{origin + i} (长度 {glen})")
                    run_start = None
        if run_start is not None:
            glen = len(proj) - run_start
            if glen >= min_gap:
                gaps.append(f"{axis}={origin + run_start}..{origin + len(proj)} (长度 {glen})")
        head = (f"ink_profile page={page} bbox=[{rx0},{ry0},{rx1},{ry1}] axis={axis} "
                f"min_gap={min_gap}：墨迹范围 {axis}={span_a}..{span_b}。")
        if gaps:
            return head + "\n空白带（可把两题切分线放在空白带内，避免切到墨迹）：\n" + "\n".join(gaps[:80]), []
        return head + "\n未发现长度 >= min_gap 的空白带。", []

    def tool_set_candidates(self, args: dict[str, Any], step: int = 0) -> tuple[str, list[Path]]:
        before = self._candidate_page_signature()
        qs = _normalize_questions(args.get("questions"), self.page_sizes)
        self.candidates = qs
        after = self._candidate_page_signature()
        changed_pages = sorted(
            pg for pg in set(before) | set(after) if before.get(pg) != after.get(pg))
        imgs, rendered = self._auto_overlay_candidates(changed_pages, step)
        text = (f"已更新当前候选结果：共 {len(qs)} 道题，"
                f"{sum(len(q['fragments']) for q in qs)} 个片段。\n{_questions_to_text(qs)}")
        if imgs:
            text += (f"\n\n已自动附带当前切题结果叠加图（第 {'、'.join(map(str, rendered))} 页）。"
                     "请观察图中实际框选效果：题目内容是否完整、题号是否对应、是否有选项/题干错位或混入邻题/标题；"
                     "若发现问题，继续调整后再次观察。")
        return text, imgs

    def tool_get_candidates(self, args: dict[str, Any]) -> tuple[str, list[Path]]:
        return f"当前候选结果（{len(self.candidates)} 道题）：\n{_questions_to_text(self.candidates)}", []

    def tool_snap_candidates_to_ink(self, args: dict[str, Any], step: int = 0) -> tuple[str, list[Path]]:
        if not self.candidates:
            raise ValueError("当前没有候选结果")
        before = self._candidate_page_signature()
        try:
            pad = int(args.get("pad", 0) or 0)
        except Exception:
            pad = 0
        pad = max(0, min(30, pad))
        changed = 0
        notes: list[str] = []
        for qi, q in enumerate(self.candidates, 1):
            for fi, f in enumerate(q.get("fragments", []), 1):
                pg = int(f["page"])
                W, H = self.page_sizes[pg]
                b = _clip_box(f["bbox"], W, H)
                x0, y0, x1, y1 = [int(round(v)) for v in b]
                arr = np.asarray(Image.open(self.page_paths[pg - 1]).convert("L"))
                sub = arr[y0:y1, x0:x1]
                ys, xs = np.where(sub < 170)
                if xs.size == 0:
                    notes.append(f"Q{q['number']} f{fi} p{pg} ROI 内无墨迹，保留原框")
                    continue
                nx0 = max(0, x0 + int(xs.min()) - pad)
                ny0 = max(0, y0 + int(ys.min()) - pad)
                nx1 = min(W, x0 + int(xs.max()) + 1 + pad)
                ny1 = min(H, y0 + int(ys.max()) + 1 + pad)
                nb = [float(nx0), float(ny0), float(nx1), float(ny1)]
                if nb != [round(v, 1) for v in f["bbox"]]:
                    changed += 1
                f["bbox"] = nb
        after = self._candidate_page_signature()
        changed_pages = sorted(
            pg for pg in set(before) | set(after) if before.get(pg) != after.get(pg))
        imgs, rendered = self._auto_overlay_candidates(changed_pages, step)
        text = (f"已将 {changed} 个片段框收紧到框内墨迹外接矩形（gray<170, pad={pad}）。"
                + ("\n" + "；".join(notes[:12]) if notes else ""))
        if imgs:
            text += (f"\n\n已自动附带收紧后的当前切题结果叠加图（第 {'、'.join(map(str, rendered))} 页）。"
                     "请继续观察当前框选是否完整合理，再决定下一步。")
        return text, imgs

    def tool_geometry_check(self, args: dict[str, Any]) -> tuple[str, list[Path]]:
        if args.get("questions") is not None:
            qs = _normalize_questions(args.get("questions"), self.page_sizes)
            source = "传入的 questions"
        else:
            qs = self.candidates
            source = "当前候选结果"
        if not qs:
            return "几何检查：当前没有候选结果。", []
        issues: list[str] = []
        nums = [str(q.get("number")) for q in qs]
        dup = sorted({n for n in nums if nums.count(n) > 1})
        if dup:
            issues.append("重复题号: " + ",".join(dup))
        flat: list[tuple[str, int, list[float]]] = []
        for q in qs:
            num = str(q.get("number"))
            for fi, f in enumerate(q.get("fragments", []), 1):
                pg = int(f["page"])
                W, H = self.page_sizes[pg]
                b = [float(v) for v in f["bbox"]]
                if not (0 <= b[0] < b[2] <= W and 0 <= b[1] < b[3] <= H):
                    issues.append(f"Q{num} f{fi} p{pg} 越界或非法: {b}")
                if (b[2] - b[0]) < 4 or (b[3] - b[1]) < 4:
                    issues.append(f"Q{num} f{fi} p{pg} 框过小: {b}")
                flat.append((num, pg, b))
        for i in range(len(flat)):
            n1, p1, b1 = flat[i]
            for j in range(i + 1, len(flat)):
                n2, p2, b2 = flat[j]
                if p1 != p2 or n1 == n2:
                    continue
                ix0, iy0 = max(b1[0], b2[0]), max(b1[1], b2[1])
                ix1, iy1 = min(b1[2], b2[2]), min(b1[3], b2[3])
                if ix1 > ix0 and iy1 > iy0:
                    area = int(round((ix1 - ix0) * (iy1 - iy0)))
                    if area >= 16:
                        issues.append(f"Q{n1} 与 Q{n2} 在 p{p1} 重叠 {area}px: {b1} vs {b2}")
        summary = f"几何检查（{source}）：{len(qs)} 题 / {len(flat)} 片段。"
        if issues:
            summary += "\n发现 " + str(len(issues)) + " 个问题：\n" + "\n".join(issues[:60])
        else:
            summary += "\n未发现越界、重复题号或不同题之间的重叠框。"
        # Generic coverage audit against OCR lines previously obtained by ocr_lines.
        # This is evidence only: headers/notes/footers may legitimately remain uncovered,
        # while option/stem lines left outside every box reveal an omitted boundary.
        if self.lines_cache:
            merged_by_page: dict[int, list[dict[str, Any]]] = {}
            for (pg, _roi), lns in self.lines_cache.items():
                bucket = merged_by_page.setdefault(pg, [])
                for ln in lns:
                    bucket.append(ln)
            uncovered: list[str] = []
            seen_ln: set[tuple] = set()
            for pg in sorted(merged_by_page):
                page_boxes = [b for (_n, p, b) in flat if p == pg]
                for ln in merged_by_page[pg]:
                    b = [float(v) for v in ln["bbox_px"]]
                    text = str(ln.get("text") or "").strip()
                    if not text:
                        continue
                    key = (pg, tuple(round(v, 1) for v in b), text)
                    if key in seen_ln:
                        continue
                    seen_ln.add(key)
                    cx, cy = (b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0
                    center_inside = any(qb[0] <= cx <= qb[2] and qb[1] <= cy <= qb[3] for qb in page_boxes)
                    if not center_inside:
                        uncovered.append(f"p{pg} [{int(b[0])},{int(b[1])},{int(b[2])},{int(b[3])}] {text[:80]}")
            if uncovered:
                summary += (
                    "\n\nOCR 文字行覆盖审计（仅使用你已调用 ocr_lines 得到的行；大题标题/注意事项/页眉页脚/页码可保持未覆盖，"
                    "但选项/题干/题号行若未覆盖说明框不完整）：\n"
                    + "\n".join(uncovered[:80])
                )
            else:
                summary += "\nOCR 文字行覆盖审计：所有已缓存的 OCR 文字行均被某个题目框覆盖。"
        # Generic near-boundary ink audit: report unclaimed ink components within 6px
        # outside each candidate fragment border.  For each detected component we
        # report its FULL connected-component bbox, so clipped braces/answer lines/
        # figures reveal their true extent without applying any semantic rule.
        if flat:
            ring_w = 6
            gray_cache: dict[int, np.ndarray] = {}
            comp_cache: dict[int, tuple[np.ndarray, np.ndarray, dict[int, tuple[int, int, int, int, int]]]] = {}
            nearby: list[str] = []
            try:
                import cv2
            except Exception:
                cv2 = None
            for num, pg, b in flat:
                if pg not in gray_cache:
                    gray = np.asarray(Image.open(self.page_paths[pg - 1]).convert("L"))
                    gray_cache[pg] = gray
                    if cv2 is not None:
                        mask = (gray < 170).astype(np.uint8)
                        nlab, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
                        comps = {}
                        for lid in range(1, nlab):
                            x, y, w, h, area = [int(v) for v in stats[lid]]
                            comps[lid] = (x, y, x + w, y + h, area)
                        comp_cache[pg] = (gray, labels, comps)
                    else:
                        comp_cache[pg] = (gray, np.zeros_like(gray, dtype=np.int32), {})
                arr, labels_map, comps = comp_cache[pg]
                H, W = arr.shape
                x0, y0, x1, y1 = [int(round(v)) for v in b]
                x0, y0 = max(0, min(W, x0)), max(0, min(H, y0))
                x1, y1 = max(0, min(W, x1)), max(0, min(H, y1))
                page_boxes = [qb for (_n, p, qb) in flat if p == pg and qb is not b]
                sides = {
                    "左": (max(0, x0 - ring_w), y0, x0, y1),
                    "右": (x1, y0, min(W, x1 + ring_w), y1),
                    "上": (x0, max(0, y0 - ring_w), x1, y0),
                    "下": (x0, y1, x1, min(H, y1 + ring_w)),
                }
                for side, (bx0, by0, bx1, by1) in sides.items():
                    if bx1 <= bx0 or by1 <= by0:
                        continue
                    sub = arr[by0:by1, bx0:bx1]
                    ys, xs = np.where(sub < 170)
                    if xs.size < 3:
                        continue
                    found: list[tuple[int, tuple[int, int, int, int, int]]] = []
                    if cv2 is not None and comps:
                        sub_labels = labels_map[by0:by1, bx0:bx1]
                        for lid in np.unique(sub_labels[ys, xs]).tolist():
                            lid = int(lid)
                            if lid <= 0 or lid not in comps:
                                continue
                            cx0, cy0, cx1, cy1, area = comps[lid]
                            ccx, ccy = (cx0 + cx1) / 2.0, (cy0 + cy1) / 2.0
                            # Skip components claimed by another candidate question box.
                            if any(qb[0] - 0.5 <= ccx <= qb[2] + 0.5 and qb[1] - 0.5 <= ccy <= qb[3] + 0.5
                                   for qb in page_boxes):
                                continue
                            # Only include components actually touching the ring with meaningful ink.
                            found.append((area, comps[lid]))
                        found.sort(key=lambda t: -t[0])
                        for area, (cx0, cy0, cx1, cy1, _a) in found[:3]:
                            nearby.append(
                                f"Q{num} p{pg} {side}侧外 {ring_w}px 内检测到未归属墨迹连通域："
                                f"bbox=[{cx0},{cy0},{cx1},{cy1}] area={area}"
                            )
                    else:
                        # Fallback without OpenCV: report raw ring pixels.
                        pts = []
                        for xx, yy in zip(xs.tolist(), ys.tolist()):
                            gx, gy = bx0 + xx, by0 + yy
                            if any(qb[0] - 0.5 <= gx <= qb[2] + 0.5 and qb[1] - 0.5 <= gy <= qb[3] + 0.5 for qb in page_boxes):
                                continue
                            pts.append((gx, gy))
                        if len(pts) >= 3:
                            xs2 = [p[0] for p in pts]
                            ys2 = [p[1] for p in pts]
                            nearby.append(
                                f"Q{num} p{pg} {side}侧外 {ring_w}px 内有 {len(pts)} 个未归属墨迹像素，"
                                f"bbox=[{min(xs2)},{min(ys2)},{max(xs2)+1},{max(ys2)+1}]"
                            )
            if nearby:
                summary += (
                    "\n\n框外近邻墨迹审计（框外 6px 内未被其他题目框覆盖的墨迹连通域，给出连通域完整 bbox；"
                    "可能是被截断的本题内容，也可能是紧邻标题/页眉页脚/相邻行；请对提示处 crop_page 后判断）：\n"
                    + "\n".join(nearby[:80])
                )
        return summary, []

    def tool_finish(self, args: dict[str, Any]) -> tuple[str, list[Path]]:
        if args.get("questions") is not None:
            qs = _normalize_questions(args.get("questions"), self.page_sizes)
            self.candidates = qs
        if not self.candidates:
            raise ValueError("没有可提交的候选结果")
        self.final_questions = _normalize_questions(self.candidates, self.page_sizes)
        self.finish_reason = str(args.get("reason") or "")
        return f"FINISHED: 已提交 {len(self.final_questions)} 道题，{sum(len(q['fragments']) for q in self.final_questions)} 个片段。", []

    # ---- prompt / message construction --------------------------------
    def _system_prompt(self) -> str:
        sop = SOP_FILE.read_text(encoding="utf-8")
        tool_lines = []
        for name, spec in TOOL_SPECS.items():
            tool_lines.append(f"- `{name}`: {spec['description']}\n  参数: {json.dumps(spec['input'], ensure_ascii=False)}")
        return sop + "\n\n## 可用工具（Action 必须使用以下名字）\n" + "\n".join(tool_lines) + (
            f"\n\n本任务最多允许 {self.max_steps} 步（包含最后一次 finish）；请高效规划工具调用。"
            "\n严格要求：每次只输出一个合法 JSON 对象，包含 thought / action / action_input 三个字段；"
            "不要附带 Markdown 代码块。坐标均为原图像素。"
        )

    def _initial_user_content(self) -> list[dict[str, Any]]:
        parts: list[str] = []
        parts.append("下面是本次任务的页面信息和第一轮 qwen3.5-ocr 题目区域识别结果（供你初始检查，不是最终答案；初始框可能是逐行碎片、缺失或格式异常）。")
        parts.append("初始候选框叠加图展示当前环境的初始切题结果；请你实际观察图像中的框选效果（如题目错位、选项缺失、混入邻题等），再决定下一步如何调整，不要仅凭坐标文本就结束。")
        for pi in range(1, len(self.page_paths) + 1):
            W, H = self.page_sizes[pi]
            reg = self.initial_regions.get(pi, {})
            parts.append(f"\n### 第 {pi} 页（page={pi}，尺寸 {W}x{H}）")
            if reg.get("error"):
                parts.append("初始 OCR 调用错误：" + str(reg.get("error")))
            raw = str(reg.get("raw_text") or "")
            if raw:
                parts.append("初始 qwen3.5-ocr 原始输出：\n" + raw[:5000] + ("\n...(已截断)" if len(raw) > 5000 else ""))
            elif not reg.get("error"):
                parts.append("初始 qwen3.5-ocr 未返回原始文本。")
            boxes = reg.get("boxes") or []
            if boxes:
                parts.append("解析出的初始候选框（原图像素，编号 C 仅为初始候选顺序，不代表最终题号）：")
                for i, b in enumerate(boxes, 1):
                    parts.append(f"- 初始页内框 {i}: [{int(round(b[0]))},{int(round(b[1]))},{int(round(b[2]))},{int(round(b[3]))}]")
            else:
                parts.append("解析出的初始候选框：无。")
        img_plan: list[str] = []
        for pi in range(1, len(self.page_paths) + 1):
            img_plan.append(f"第{pi}页原图")
            if pi in self.initial_overlay_paths:
                img_plan.append(f"第{pi}页初始候选框叠加图（标签 C 为初始候选编号）")
        parts.append("\n图片顺序：接下来依次附带 " + "；".join(img_plan) + "。")
        content: list[dict[str, Any]] = [{"type": "text", "text": "\n".join(parts)}]
        for pi, p in enumerate(self.page_paths, 1):
            content.append({"type": "image_url", "image_url": {"url": _img_data_uri(p)}})
            ov = self.initial_overlay_paths.get(pi)
            if ov is not None:
                content.append({"type": "image_url", "image_url": {"url": _img_data_uri(ov)}})
        return content

    def _append_observation(self, messages: list[dict[str, Any]], text: str, images: list[Path],
                            step: int) -> None:
        content: list[dict[str, Any]] = [{"type": "text", "text": f"Observation (step {step}):\n{text}"}]
        for p in images:
            content.append({"type": "image_url", "image_url": {"url": _img_data_uri(p)}})
        messages.append({"role": "user", "content": content})

    def _parse_action(self, content: str) -> dict[str, Any]:
        s = (content or "").strip()
        s = re.sub(r"^```(?:json)?\s*", "", s)
        s = re.sub(r"\s*```$", "", s)
        try:
            obj = json.loads(s)
        except Exception:
            i, j = s.find("{"), s.rfind("}")
            if i >= 0 and j > i:
                obj = json.loads(s[i:j + 1])
            else:
                raise ValueError("输出不是合法 JSON 对象")
        if not isinstance(obj, dict):
            raise ValueError("输出不是 JSON 对象")
        action = obj.get("action")
        if action is None:
            raise ValueError("JSON 缺少 action 字段")
        action_input = obj.get("action_input")
        if action_input is None:
            action_input = {}
        if not isinstance(action_input, dict):
            raise ValueError("action_input 必须是 JSON 对象")
        return {
            "thought": str(obj.get("thought") or ""),
            "action": str(action).strip(),
            "action_input": action_input,
        }

    def _execute_action(self, action: str, args: dict[str, Any], step: int) -> tuple[str, list[Path]]:
        if action == "ocr_lines":
            return self.tool_ocr_lines(args, step)
        if action == "ocr_question_regions":
            return self.tool_ocr_question_regions(args, step)
        if action == "render_overlay":
            return self.tool_render_overlay(args, step)
        if action == "crop_page":
            return self.tool_crop_page(args, step)
        if action == "ink_profile":
            return self.tool_ink_profile(args)
        if action == "set_candidates":
            return self.tool_set_candidates(args, step)
        if action == "get_candidates":
            return self.tool_get_candidates(args)
        if action == "snap_candidates_to_ink":
            return self.tool_snap_candidates_to_ink(args, step)
        if action == "geometry_check":
            return self.tool_geometry_check(args)
        if action == "finish":
            return self.tool_finish(args)
        raise ValueError(f"未知工具: {action}。可用工具: {', '.join(TOOL_SPECS)}")

    # ---- main loop -----------------------------------------------------
    def run(self) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        self.run_initial_regions()
        if not any((r.get("boxes") or r.get("error") is None) for r in self.initial_regions.values()):
            # Initial OCR failed everywhere; still let the agent observe errors and retry tools.
            pass
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": self._system_prompt()},
            {"role": "user", "content": self._initial_user_content()},
        ]
        stop_reason = "max_steps"
        try:
            for step in range(1, self.max_steps + 1):
                t0 = time.perf_counter()
                try:
                    resp = _deepseek_chat(messages)
                except Exception as exc:
                    stop_reason = f"controller_error: {type(exc).__name__}: {exc}"
                    self.trace_steps.append({"step": step, "error": stop_reason})
                    break
                content = resp.get("content") or ""
                self.ds_usage_events.append({
                    "usage": resp.get("usage") or {},
                    "seconds": resp.get("seconds") or 0,
                })
                step_rec: dict[str, Any] = {
                    "step": step,
                    "assistant_raw": content,
                    "seconds": round(time.perf_counter() - t0, 3),
                    "deepseek_usage": resp.get("usage") or {},
                    "finish_reason": resp.get("finish_reason"),
                }
                try:
                    parsed = self._parse_action(content)
                except Exception as exc:
                    obs = f"ACTION_FORMAT_ERROR: {type(exc).__name__}: {exc}。请只输出一个 JSON 对象，包含 thought/action/action_input。"
                    step_rec["parse_error"] = str(exc)
                    step_rec["observation"] = obs
                    step_rec["candidates_after"] = _sanitize_for_trace(self.candidates)
                    self.trace_steps.append(step_rec)
                    messages.append({"role": "assistant", "content": content})
                    self._append_observation(messages, obs, [], step)
                    continue
                thought = parsed["thought"]
                action = parsed["action"]
                action_input = parsed["action_input"]
                step_rec.update({"thought": thought, "action": action,
                                 "action_input": _sanitize_for_trace(action_input)})
                messages.append({"role": "assistant", "content": content})
                try:
                    obs_text, obs_images = self._execute_action(action, action_input, step)
                except Exception as exc:
                    obs_text = f"TOOL_ERROR: {type(exc).__name__}: {exc}"
                    obs_images = []
                    step_rec["tool_error"] = obs_text
                step_rec["observation"] = _sanitize_for_trace(obs_text)
                step_rec["observation_images"] = [str(p.relative_to(self.work)) for p in obs_images]
                step_rec["candidates_after"] = _sanitize_for_trace(self.candidates)
                self.trace_steps.append(step_rec)
                # persist step incrementally
                self._write_trace(stop_reason="running")
                if action == "finish" and self.final_questions is not None:
                    stop_reason = "finished"
                    messages.append({"role": "user", "content": [{"type": "text", "text": f"Observation (step {step}):\n{obs_text}"}]})
                    break
                self._append_observation(messages, obs_text, obs_images, step)
            if self.final_questions is None:
                # No finish action: never invent a hidden rule fallback. Keep last candidates as failed attempt
                # only for diagnostics; raise so the run is marked failed.
                self._write_trace(stop_reason=stop_reason)
                raise StrategyError(
                    f"切题 Agent 未在 {self.max_steps} 步内通过 finish 提交结果（{stop_reason}）。"
                    f"最后候选 {len(self.candidates)} 题，请查看 trace。",
                    self._usage_records(),
                )
        except StrategyError:
            raise
        except Exception as exc:
            self._write_trace(stop_reason=f"exception: {type(exc).__name__}: {exc}")
            raise StrategyError(f"切题 Agent 执行异常: {type(exc).__name__}: {exc}", self._usage_records()) from exc
        self._write_trace(stop_reason=stop_reason)
        trace_meta = {
            "steps": len(self.trace_steps),
            "max_steps": self.max_steps,
            "stop_reason": stop_reason,
            "finish_reason": self.finish_reason,
            "candidate_questions": len(self.candidates),
            "final_questions": len(self.final_questions or []),
            "trace_path": str((self.work / "trace.json").relative_to(self.work)),
            "initial_regions": {
                str(pi): {"boxes": len(r.get("boxes") or []), "error": r.get("error")}
                for pi, r in self.initial_regions.items()
            },
        }
        return self.final_questions or [], trace_meta

    def _write_trace(self, stop_reason: str) -> None:
        doc = {
            "strategy": STRATEGY_ID,
            "controller_model": MODEL_AGENT,
            "ocr_model": MODEL_OCR,
            "pages": [
                {"page": pi, "width": self.page_sizes[pi][0], "height": self.page_sizes[pi][1],
                 "path": str(self.page_paths[pi - 1])}
                for pi in sorted(self.page_sizes)
            ],
            "max_steps": self.max_steps,
            "stop_reason": stop_reason,
            "finish_reason": self.finish_reason,
            "initial_regions": {
                str(pi): {
                    "width": r.get("width"), "height": r.get("height"),
                    "raw_text": _sanitize_for_trace(r.get("raw_text") or ""),
                    "boxes": r.get("boxes") or [], "error": r.get("error"),
                }
                for pi, r in self.initial_regions.items()
            },
            "steps": _sanitize_for_trace(self.trace_steps),
            "candidates": _sanitize_for_trace(self.candidates),
            "final_questions": _sanitize_for_trace(self.final_questions),
            "qwen_usage_events": _sanitize_for_trace(self.qwen_usage_events),
            "deepseek_usage_events": _sanitize_for_trace(self.ds_usage_events),
            "seconds": round(time.time() - self.trace_started, 3),
        }
        (self.work / "trace.json").write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")


# ---------------------------------------------------------------------------
# Strategy entry point
# ---------------------------------------------------------------------------

def _text_for_question(q: dict[str, Any], agent: ReactAgent) -> str:
    parts: list[str] = []
    seen: set[tuple[int, int]] = set()
    for f in q.get("fragments", []):
        pg = int(f["page"])
        b = f["bbox"]
        # find cached lines for this page (full page or ROI)
        for (cp, roi), lines in agent.lines_cache.items():
            if cp != pg:
                continue
            for ln in lines:
                lb = ln["bbox_px"]
                cx, cy = (lb[0] + lb[2]) / 2.0, (lb[1] + lb[3]) / 2.0
                if b[0] - 2 <= cx <= b[2] + 2 and b[1] - 2 <= cy <= b[3] + 2:
                    key = (pg, hash(ln.get("text")))
                    if key not in seen:
                        seen.add(key)
                        parts.append(str(ln.get("text") or "").strip())
    return "\n".join(p for p in parts if p)[:4000]


def run_agent_react(page_rows: list[dict[str, Any]], run_dir: Path, config: dict[str, Any] | None = None) -> StrategyResult:
    if not (get_env("DASHSCOPE_API_KEY") or "").strip():
        raise StrategyError("DASHSCOPE_API_KEY 未配置，无法调用 qwen3.5-ocr")
    if not (get_env("DEEPSEEK_API_KEY") or "").strip():
        raise StrategyError("DEEPSEEK_API_KEY 未配置，无法调用切题 Agent 控制器 deepseek-flash")
    run_dir = Path(run_dir)
    work = run_dir / "agent_react"
    if work.exists():
        shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True, exist_ok=True)
    input_dir = work / "input"
    input_dir.mkdir(parents=True, exist_ok=True)
    page_paths: list[Path] = []
    for idx, row in enumerate(page_rows, 1):
        local_preview = row.get("local_preview_path")
        if local_preview:
            src = Path(local_preview)
        else:
            pv = Path(row.get("preview_path") or row.get("file_path") or row.get("path"))
            src = pv if pv.is_absolute() else (DATA_DIR / pv)
        dst = input_dir / f"page{idx:04d}{src.suffix.lower() or '.jpg'}"
        shutil.copyfile(src, dst)
        page_paths.append(dst)
    if not page_paths:
        raise StrategyError("任务没有页面图片")
    agent = ReactAgent(page_paths, work, config or {})
    t0 = time.perf_counter()
    final_qs, trace_meta = agent.run()
    questions: list[dict[str, Any]] = []
    for order, q in enumerate(final_qs, 1):
        frags_out: list[dict[str, Any]] = []
        for f in q["fragments"]:
            pg = int(f["page"])
            W, H = agent.page_sizes[pg]
            b = [round(float(v), 1) for v in f["bbox"]]
            frags_out.append({
                "page": pg,
                "column": None,
                "bbox_px": b,
                "bbox_norm": [
                    round(max(0.0, min(1.0, b[0] / W)), 6),
                    round(max(0.0, min(1.0, b[1] / H)), 6),
                    round(max(0.0, min(1.0, b[2] / W)), 6),
                    round(max(0.0, min(1.0, b[3] / H)), 6),
                ],
                "mask_rects": [[float(b[0]), float(b[1]), float(b[2]), float(b[3])]],
            })
        questions.append({
            "order": order,
            "question_no": str(q["number"]),
            "page": frags_out[0]["page"],
            "fragments": frags_out,
            "text": _text_for_question(q, agent),
            "crop_path": None,
            "source": {"agent_react": True, "strategy": STRATEGY_ID},
        })
    predictions_doc = {
        "strategy": STRATEGY_ID,
        "total_pages": len(page_paths),
        "controller_model": MODEL_AGENT,
        "ocr_model": MODEL_OCR,
        "react": trace_meta,
        "questions": questions,
    }
    (work / "predictions.json").write_text(json.dumps(predictions_doc, ensure_ascii=False, indent=2), encoding="utf-8")
    total_questions = len(questions)
    total_frags = sum(len(q["fragments"]) for q in questions)
    meta = {
        "pages": len(page_paths),
        "questions": total_questions,
        "fragments": total_frags,
        "controller_model": MODEL_AGENT,
        "ocr_model": MODEL_OCR,
        "react_steps": trace_meta.get("steps"),
        "react_max_steps": trace_meta.get("max_steps"),
        "react_stop_reason": trace_meta.get("stop_reason"),
        "react_finish_reason": trace_meta.get("finish_reason"),
        "trace_path": str(work / "trace.json"),
        "seconds": round(time.perf_counter() - t0, 2),
    }
    return StrategyResult(
        questions=questions,
        usage=agent._usage_records(),
        meta=meta,
        total_pages=len(page_paths),
    )