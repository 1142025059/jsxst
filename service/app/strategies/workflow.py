"""A1-64 workflow strategy (best judge-v2 version across the five eval sets).

Stages (implementation from scripts/A1-64/):
  1. extract_qwen35_ocr.py       qwen3.5-ocr line-level OCR (parallel DashScope calls)
  2. build_candidates_nomerge.py local candidate blocks + candidate_filter pseudo-figure filter
  3. run_grouping_v32.py         deepseek-flash thinking semantic grouping (external calls)
  4. run_clean.py                rule postprocess + deepseek-flash all-block VLM cleanup

Each run gets its own workspace under service/data/runs/run_<id>/workflow so runs cannot
overwrite each other's predictions/freeze files.
"""
from __future__ import annotations

import importlib.util
import json
import os
import shutil
import sys
import threading
import time
from pathlib import Path
from typing import Any

from ..config import DATA_DIR, PROJECT_ROOT, ensure_runtime_env, get_env
from .common import (
    StrategyError,
    StrategyResult,
    deepseek_cost_cny,
    make_usage,
    qwen_cost_cny,
    token_counts,
)

WORKFLOW_LOCK = threading.Lock()
SCRIPTS = PROJECT_ROOT / "scripts" / "A1-64"


def _load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"无法加载模块: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _ensure_placeholder_tasks_file() -> None:
    """A1-64's grouping module reads data/A1-36/tasks.json at import time; data/ is git-ignored.

    Create an empty placeholder in a fresh clone before importing the module. The module
    globals TASKS are patched immediately afterward for each isolated run.
    """
    p = PROJECT_ROOT / "data" / "A1-36" / "tasks.json"
    if not p.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("{}", encoding="utf-8")


def _run_main(module, argv: list[str]) -> None:
    old = sys.argv[:]
    sys.argv = argv
    try:
        module.main()
    finally:
        sys.argv = old


def _merge_usage(dst: dict[str, Any], src: dict[str, Any] | None) -> None:
    """Accumulate OpenAI-compatible usage dicts (tokens + cache fields)."""
    for k, v in (src or {}).items():
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            dst[k] = dst.get(k, 0) + v


def run_workflow(page_rows: list[dict], run_dir: Path, config: dict[str, Any] | None = None) -> StrategyResult:
    ensure_runtime_env()
    if not get_env("DASHSCOPE_API_KEY", "QWEN_API_KEY"):
        raise StrategyError("缺少 DASHSCOPE_API_KEY，无法调用 qwen3.5-ocr")
    if not get_env("DEEPSEEK_API_KEY"):
        raise StrategyError("缺少 DEEPSEEK_API_KEY，无法调用 deepseek-flash")

    with WORKFLOW_LOCK:
        return _run_workflow_locked(page_rows, run_dir)


def _run_workflow_locked(page_rows: list[dict], run_dir: Path) -> StrategyResult:
    work = run_dir / "workflow"
    input_dir = work / "input"
    input_dir.mkdir(parents=True, exist_ok=True)

    names: list[str] = []
    for idx, row in enumerate(page_rows, 1):
        src = DATA_DIR / row["preview_path"]
        name = f"page{idx:04d}.jpg"
        shutil.copyfile(src, input_dir / name)
        names.append(name)
    tasks = {1: names}
    (work / "tasks.json").write_text(json.dumps({"1": names}, ensure_ascii=False, indent=2), encoding="utf-8")
    total_pages = len(names)
    usage_records: list[dict[str, Any]] = []
    stage_timings_ms: dict[str, int] = {}
    run_tag = f"jsxst_{run_dir.name}"
    workers = max(1, int(os.environ.get("JSXST_OCR_WORKERS", "4") or 4))

    _ensure_placeholder_tasks_file()
    t_all = time.perf_counter()

    # ---------- Stage 1: qwen3.5-ocr line-level OCR ----------
    t0 = time.perf_counter()
    try:
        m_ocr = _load_module(SCRIPTS / "extract_qwen35_ocr.py", f"{run_tag}_ocr")
        m_ocr.INPUT = input_dir
        m_ocr.OUT = work / "ocr_qwen35"
        m_ocr.TASKS = tasks
        if hasattr(m_ocr, "WORKERS"):
            m_ocr.WORKERS = workers
        _run_main(m_ocr, ["extract_ocr"])
    except Exception as exc:
        raise StrategyError(f"工作流 OCR 阶段异常: {type(exc).__name__}: {exc}") from exc
    stage_timings_ms["ocr"] = round((time.perf_counter() - t0) * 1000)

    q_prompt = q_completion = q_total = 0
    q_seconds = 0.0
    ocr_errors: list[str] = []
    ocr_lines = 0
    for pi in range(1, total_pages + 1):
        doc_path = work / "ocr_qwen35" / f"t1_p{pi}_loc.json"
        if not doc_path.exists():
            ocr_errors.append(f"page{pi}: missing output")
            continue
        doc = json.loads(doc_path.read_text(encoding="utf-8"))
        if doc.get("error"):
            ocr_errors.append(f"page{pi}: {doc['error']}")
        pt, ct, tt = token_counts(doc.get("usage") or {})
        q_prompt += pt
        q_completion += ct
        q_total += tt
        q_seconds += float(doc.get("seconds") or 0.0)
        ocr_lines += len(doc.get("lines") or [])
    q_cost = qwen_cost_cny(q_prompt, q_completion)
    q_usage = make_usage(
        "dashscope",
        "qwen3.5-ocr",
        "page_line_ocr",
        calls=total_pages,
        duration_ms=round(q_seconds * 1000),
        prompt_tokens=q_prompt,
        completion_tokens=q_completion,
        total_tokens=q_total,
        cost_cny=q_cost,
        detail={"pages": total_pages, "ocr_lines": ocr_lines, "errors": ocr_errors,
                "pricing_note": "按 qwen3.5-ocr 估算价 输入 ¥0.5/M、输出 ¥2/M token 统计。"},
    )
    usage_records.append(q_usage)
    if ocr_errors:
        raise StrategyError("工作流 OCR 阶段存在失败页面: " + "; ".join(ocr_errors[:4]), usage_records)

    # ---------- Stage 2: candidate blocks + pseudo-figure filter (local) ----------
    t0 = time.perf_counter()
    try:
        m_cand = _load_module(SCRIPTS / "build_candidates_nomerge.py", f"{run_tag}_cand")
        m_cand.INPUT = input_dir
        m_cand.OUTBASE = work
        m_cand.TASKS = tasks
        _run_main(m_cand, ["build_candidates", "--engine", "qwen3.5-ocr", "--tag", "candidates"])

        blocks_path = work / "candidates" / "t1" / "blocks.json"
        raw_doc = json.loads(blocks_path.read_text(encoding="utf-8"))
        raw_blocks = raw_doc.get("blocks") or []
        (work / "candidates" / "t1" / "blocks_raw.json").write_text(
            json.dumps(raw_doc, ensure_ascii=False, indent=2), encoding="utf-8")
        m_filter = _load_module(SCRIPTS / "candidate_filter.py", f"{run_tag}_filter")
        filtered_doc, dropped_pseudo = m_filter.filter_blocks_doc(raw_doc, input_dir, names)
        blocks_path.write_text(json.dumps(filtered_doc, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception as exc:
        raise StrategyError(f"工作流候选块阶段异常: {type(exc).__name__}: {exc}", usage_records) from exc
    stage_timings_ms["candidates"] = round((time.perf_counter() - t0) * 1000)

    blocks = filtered_doc.get("blocks") or []
    blocks_by_id = {b["id"]: b for b in blocks}

    # A1-64 expects a stage directory <proj>/data/A1-64/<tag> holding group_think / rule_post / clean.
    a1root = work / "a1_64"
    stage_dir = a1root / "data" / "A1-64" / "service"
    group_out = stage_dir / "group_think"

    # ---------- Stage 3: deepseek-flash thinking semantic grouping ----------
    t0 = time.perf_counter()
    group_error: str | None = None
    try:
        m_group = _load_module(SCRIPTS / "run_grouping_v32.py", f"{run_tag}_group")
        m_group.DATA = work
        m_group.INPUT = input_dir
        m_group.CANDS = work / "candidates"
        m_group.OUT_DIR = group_out
        m_group.PROMPT_FILE = SCRIPTS / "prompt_v3_2.txt"
        m_group.SCHEMA_FILE = SCRIPTS / "schema.json"
        m_group.TASKS = tasks
        m_group.PARAMS = {"thinking": {"type": "enabled"}}
        m_group.MAX_TOKENS = 8192
        _run_main(m_group, ["group", "--live"])
    except Exception as exc:
        group_error = f"{type(exc).__name__}: {exc}"
    stage_timings_ms["grouping"] = round((time.perf_counter() - t0) * 1000)

    group_pred_path = group_out / "predictions.json"
    d_prompt = d_completion = d_total = 0
    d_hit = d_miss = 0
    d_calls = 0
    d_reported_models: list[str] = []
    d_error_from_pred = None
    if group_pred_path.exists():
        gp = json.loads(group_pred_path.read_text(encoding="utf-8"))
        gt = (gp.get("tasks") or [{}])[0]
        d_error_from_pred = gt.get("error")
        attempts = gt.get("attempts") or []
        d_calls = len(attempts)
        usage_tot = gt.get("usage") or {}
        d_prompt, d_completion, d_total = token_counts(usage_tot)
        d_hit = int(usage_tot.get("prompt_cache_hit_tokens") or 0)
        d_miss = int(usage_tot.get("prompt_cache_miss_tokens") or max(0, d_prompt - d_hit))
        d_reported_models = sorted({str(a.get("reported_model")) for a in attempts if a.get("reported_model")})
        d_cny = deepseek_cost_cny(usage_tot)
        d_duration_ms = round(float(gt.get("api_seconds") or 0.0) * 1000)
        d_detail = {"attempts": len(attempts), "reported_models": d_reported_models,
                    "cache_hit_tokens": d_hit, "cache_miss_tokens": d_miss,
                    "thinking": True,
                    "pricing_note": "按 deepseek-flash 人民币高峰价估算：缓存命中 ¥0.04/M、未命中 ¥2/M、输出 ¥8/M；空闲时段 5 折。"}
    else:
        d_cny = 0.0
        d_duration_ms = stage_timings_ms.get("grouping", 0)
        d_detail = {"attempts": 0, "thinking": True}
    d_usage = make_usage(
        "deepseek",
        "deepseek-flash",
        "semantic_grouping",
        calls=d_calls,
        duration_ms=d_duration_ms,
        prompt_tokens=d_prompt,
        completion_tokens=d_completion,
        total_tokens=d_total,
        cost_cny=d_cny,
        cost_usd=0.0,
        detail=d_detail,
    )
    usage_records.append(d_usage)
    if group_error or d_error_from_pred or not group_pred_path.exists():
        msg = d_error_from_pred or group_error or "未生成分组结果"
        raise StrategyError(f"工作流分组阶段失败: {msg}", usage_records)

    # ---------- Stage 4: rule postprocess + VLM all-block clean (A1-64) ----------
    t0 = time.perf_counter()
    try:
        m_clean = _load_module(SCRIPTS / "run_clean.py", f"{run_tag}_clean")
        m_clean.PROJ = a1root
        # run_clean uses PROJ/data/A1-64/<tag> for its stage outputs; --base test maps to D36.
        m_clean.D36 = work
        m_clean.D57 = work
        m_clean.D61 = work
        m_clean.D61B = work
        _run_main(m_clean, ["clean", "--base", "test", "--tag", "service", "--workers", str(workers)])
    except Exception as exc:
        raise StrategyError(f"工作流清洗阶段异常: {type(exc).__name__}: {exc}", usage_records) from exc
    stage_timings_ms["clean"] = round((time.perf_counter() - t0) * 1000)

    clean_dir = stage_dir / "clean"
    clean_pred_path = clean_dir / "predictions.json"
    if not clean_pred_path.exists():
        raise StrategyError("工作流清洗阶段未生成 predictions.json", usage_records)

    # Aggregate VLM cleanup usage (one JSON per called question, retry_log keeps every attempt).
    c_calls = c_prompt = c_completion = c_total = 0
    c_hit = c_miss = 0
    c_seconds = 0.0
    c_called_questions = 0
    c_removed_total = 0
    c_errors: list[str] = []
    c_reported_models: list[str] = []
    clean_usage_all: dict[str, Any] = {}
    vlm_dir = clean_dir / "vlm"
    if vlm_dir.exists():
        for vf in sorted(vlm_dir.glob("*.json")):
            try:
                rec = json.loads(vf.read_text(encoding="utf-8"))
            except Exception:
                continue
            if not rec.get("called"):
                continue
            c_called_questions += 1
            log = rec.get("retry_log") or []
            if log:
                for a in log:
                    c_calls += 1
                    _merge_usage(clean_usage_all, a.get("usage"))
                    c_seconds += float(a.get("seconds") or 0.0)
            else:
                resp = rec.get("response") or {}
                c_calls += 1
                _merge_usage(clean_usage_all, resp.get("usage"))
                c_seconds += float(resp.get("seconds") or 0.0)
                if resp.get("reported_model"):
                    c_reported_models.append(str(resp["reported_model"]))
            if rec.get("error"):
                c_errors.append(f"{rec.get('case_id')}: {rec.get('error')}")
            c_removed_total += len(rec.get("removed") or [])
    c_prompt, c_completion, c_total = token_counts(clean_usage_all)
    c_hit = int(clean_usage_all.get("prompt_cache_hit_tokens") or 0)
    c_miss = int(clean_usage_all.get("prompt_cache_miss_tokens") or max(0, c_prompt - c_hit))
    c_cny = deepseek_cost_cny(clean_usage_all)
    c_usage = make_usage(
        "deepseek",
        "deepseek-flash",
        "vlm_cleanup",
        calls=c_calls,
        duration_ms=round(c_seconds * 1000),
        prompt_tokens=c_prompt,
        completion_tokens=c_completion,
        total_tokens=c_total,
        cost_cny=c_cny,
        cost_usd=0.0,
        detail={"called_questions": c_called_questions,
                "removed_blocks": c_removed_total,
                "errors": c_errors,
                "reported_models": sorted(set(c_reported_models)),
                "cache_hit_tokens": c_hit, "cache_miss_tokens": c_miss,
                "pricing_note": "按 deepseek-flash 人民币高峰价估算：缓存命中 ¥0.04/M、未命中 ¥2/M、输出 ¥8/M；空闲时段 5 折。"},
    )
    usage_records.append(c_usage)

    post_pred = json.loads(clean_pred_path.read_text(encoding="utf-8"))
    ptask = (post_pred.get("tasks") or [{}])[0]
    raw_questions = ptask.get("questions") or []
    if not raw_questions:
        raise StrategyError("工作流未输出任何题目", usage_records)

    # page dimensions of the run input images (same as task previews)
    from PIL import Image

    page_sizes: dict[int, tuple[int, int]] = {}
    for pi, name in enumerate(names, 1):
        with Image.open(input_dir / name) as im:
            page_sizes[pi] = im.size

    # best-effort question text from candidate blocks via grouping JSON
    text_by_number: dict[str, str] = {}
    grouping = ptask.get("grouping") or {}
    for gq in grouping.get("questions") or []:
        num = str(gq.get("number") or "")
        parts = []
        for bid in sorted(gq.get("block_ids") or [], key=lambda x: int(str(x)[1:]) if str(x)[1:].isdigit() else 0):
            b = blocks_by_id.get(bid)
            if b and b.get("text"):
                parts.append(str(b["text"]).strip())
        if num and parts:
            text_by_number[num] = "\n".join(parts)[:4000]

    questions: list[dict[str, Any]] = []
    for i, q in enumerate(raw_questions, 1):
        frags_out: list[dict[str, Any]] = []
        for frag in q.get("fragments") or []:
            page = int(frag.get("page") or 1)
            bbox = frag.get("bbox")
            if not bbox or len(bbox) != 4 or page not in page_sizes:
                continue
            W, H = page_sizes[page]
            x0, y0, x1, y1 = [float(v) for v in bbox]
            frags_out.append({
                "page": page,
                "column": frag.get("column"),
                "bbox_px": [round(x0, 1), round(y0, 1), round(x1, 1), round(y1, 1)],
                "bbox_norm": [round(max(0.0, min(1.0, x0 / W)), 6),
                              round(max(0.0, min(1.0, y0 / H)), 6),
                              round(max(0.0, min(1.0, x1 / W)), 6),
                              round(max(0.0, min(1.0, y1 / H)), 6)],
            })
        if not frags_out:
            continue
        num = str(q.get("number") or i)
        crop_rel = None
        full_image = q.get("full_image")
        if full_image:
            src_crop = clean_dir / full_image
            if src_crop.exists():
                dst_crop = run_dir / "crops" / f"q_{i:03d}{src_crop.suffix}"
                dst_crop.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src_crop, dst_crop)
                crop_rel = str(dst_crop.relative_to(DATA_DIR)).replace("\\", "/")
        questions.append({
            "order": i,
            "question_no": num,
            "page": frags_out[0]["page"],
            "fragments": frags_out,
            "text": text_by_number.get(num, ""),
            "crop_path": crop_rel,
            "source": {"post_id": q.get("id"), "full_image_legacy": full_image,
                       "vlm_clean_called": q.get("vlm_clean_called"),
                       "removed": q.get("removed")},
        })

    if not questions:
        raise StrategyError("工作流清洗结果中没有有效坐标", usage_records)

    stage_timings_ms["total"] = round((time.perf_counter() - t_all) * 1000)
    return StrategyResult(
        questions=questions,
        usage=usage_records,
        total_pages=total_pages,
        meta={
            "stages_ms": stage_timings_ms,
            "ocr_pages": total_pages,
            "ocr_lines": ocr_lines,
            "candidate_blocks": len(blocks),
            "candidate_blocks_raw": len(raw_blocks),
            "filtered_pseudo_figures": len(dropped_pseudo),
            "group_attempts": d_calls,
            "reported_models": d_reported_models,
            "clean_calls": c_calls,
            "clean_questions": c_called_questions,
            "clean_errors": c_errors,
            "strategy_note": "切题工作流（A1-64）：qwen3.5-ocr 行定位 → 候选块+伪图示过滤 → deepseek-flash thinking 分组 → 规则扩框 + deepseek-flash 全块清洗。",
        },
    )