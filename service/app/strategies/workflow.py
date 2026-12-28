"""Synced workflow strategy: A1-67 no-column pipeline + A1-68 duplicate-ink cleanup.

Stages:
  1. extract_qwen35_ocr.py       qwen3.5-ocr line-level OCR (parallel DashScope calls)
  2. no-column candidate blocks  whole-page OCR lines + residual figure blocks (A1-67)
  3. run_grouping_v32.py         deepseek-flash thinking semantic grouping (no column table)
  4. no-column spatial clean     spatial fragment clustering + deepseek-flash all-block VLM cleanup,
                                 unique-ownership resolution + cross-question conflict arbitration
  5. global overlap audit        conservative read-only cross-question overlap audit (A1-68, no reference)

Each run gets its own workspace under service/data/runs/run_<id>/workflow so runs cannot
overwrite each other's predictions/freeze files.
"""
from __future__ import annotations

import importlib.util
import json
import os
import shutil
import threading
import time
from pathlib import Path
from typing import Any

from ..config import DATA_DIR, PROJECT_ROOT, ensure_runtime_env, get_env
from .workflow_pipeline import (
    apply_global_duplicate_cleanup,
    build_candidates_no_columns,
    build_prompt_no_columns,
    run_clean_no_columns,
)
from .common import (
    StrategyError,
    StrategyResult,
    deepseek_cost_cny,
    make_usage,
    qwen_cost_cny,
    token_counts,
)

SCRIPTS = PROJECT_ROOT / "scripts" / "A1-64"
PROMPT_DIR = Path(__file__).resolve().parent / "prompts"
GROUP_PROMPT_FILE = PROMPT_DIR / "grouping_v3_3.txt"
_TASKS_FILE_LOCK = threading.Lock()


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
    with _TASKS_FILE_LOCK:
        if not p.exists():
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text("{}", encoding="utf-8")


def _merge_usage(dst: dict[str, Any], src: dict[str, Any] | None) -> None:
    """Accumulate OpenAI-compatible usage dicts (tokens + cache fields)."""
    for k, v in (src or {}).items():
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            dst[k] = dst.get(k, 0) + v


def _config_bool(config: dict[str, Any] | None, key: str, default: bool) -> bool:
    if not config or key not in config:
        return default
    value = config.get(key)
    if isinstance(value, str):
        return value.strip().lower() not in ("0", "false", "off", "no", "disabled", "")
    return bool(value)


def run_workflow(page_rows: list[dict], run_dir: Path, config: dict[str, Any] | None = None) -> StrategyResult:
    ensure_runtime_env()
    if not get_env("DASHSCOPE_API_KEY", "QWEN_API_KEY"):
        raise StrategyError("缺少 DASHSCOPE_API_KEY，无法调用 qwen3.5-ocr")
    if not get_env("DEEPSEEK_API_KEY"):
        raise StrategyError("缺少 DEEPSEEK_API_KEY，无法调用 deepseek-flash")

    return _run_workflow(page_rows, run_dir, config or {})


def _run_workflow(page_rows: list[dict], run_dir: Path, config: dict[str, Any] | None = None) -> StrategyResult:
    work = run_dir / "workflow"
    if "deepseek_disable_thinking" in (config or {}):
        deepseek_thinking = not _config_bool(config, "deepseek_disable_thinking", True)
    elif "deepseek_thinking" in (config or {}):
        # Backward compatibility for older API callers sending deepseek_thinking directly.
        deepseek_thinking = _config_bool(config, "deepseek_thinking", False)
    else:
        # Deterministic workflow fixes make non-thinking the safe default; thinking is
        # an explicit experiment override, not the normal path.
        deepseek_thinking = False
    ocr_split_accel = _config_bool(config, "ocr_split_accel", False)
    input_dir = work / "input"
    work.mkdir(parents=True, exist_ok=True)
    # A recovered/retried run reuses its run_dir. Keep the OCR cache (valid pages are
    # reused) but clear derived stage outputs, otherwise grouping/clean refuse to
    # overwrite a previous attempt's predictions/freeze files.
    for stale_name in ("candidates", "group_think", "clean", "rule_post"):
        stale_dir = work / stale_name
        if stale_dir.exists():
            shutil.rmtree(stale_dir)
    input_dir.mkdir(parents=True, exist_ok=True)

    names: list[str] = []
    for idx, row in enumerate(page_rows, 1):
        src = Path(row.get("local_preview_path") or (DATA_DIR / row["preview_path"]))
        name = f"page{idx:04d}.jpg"
        shutil.copyfile(src, input_dir / name)
        names.append(name)
    tasks = {1: names}
    (work / "tasks.json").write_text(json.dumps({"1": names}, ensure_ascii=False, indent=2), encoding="utf-8")
    total_pages = len(names)
    usage_records: list[dict[str, Any]] = []
    stage_timings_ms: dict[str, int] = {}
    run_tag = f"jsxst_{run_dir.name}"
    ocr_workers = max(1, int(os.environ.get("JSXST_OCR_WORKERS", "4") or 4))
    clean_workers = max(1, int(os.environ.get("JSXST_CLEAN_WORKERS", "50") or 50))

    _ensure_placeholder_tasks_file()
    t_all = time.perf_counter()

    # ---------- Stage 1: qwen3.5-ocr line-level OCR ----------
    t0 = time.perf_counter()
    try:
        m_ocr = _load_module(SCRIPTS / "extract_qwen35_ocr.py", f"{run_tag}_ocr")
        m_ocr.INPUT = input_dir
        m_ocr.OUT = work / "ocr_qwen35"
        m_ocr.TASKS = tasks
        # Cross-run content-addressed cache: same page bytes + split/prompt config reuses exact OCR
        # line boxes (eliminates cross-run sampling drift and avoids re-billing qwen3.5-ocr).
        m_ocr.GLOBAL_CACHE_DIR = DATA_DIR / "ocr_global_cache"
        if hasattr(m_ocr, "WORKERS"):
            m_ocr.WORKERS = ocr_workers
        if hasattr(m_ocr, "SPLIT_ACCEL"):
            m_ocr.SPLIT_ACCEL = ocr_split_accel
        # Each run loads its own module instance and works in run_<id>/workflow;
        # do not mutate global sys.argv, so concurrent runs stay isolated.
        m_ocr.main()
    except Exception as exc:
        raise StrategyError(f"工作流 OCR 阶段异常: {type(exc).__name__}: {exc}") from exc
    ocr_real_wall_ms = round((time.perf_counter() - t0) * 1000)
    stage_timings_ms["ocr"] = ocr_real_wall_ms

    q_prompt = q_completion = q_total = 0
    q_seconds = 0.0
    q_call_seconds: list[float] = []
    q_wall_seconds: list[float] = []
    q_calls = 0
    q_split_pages = 0
    ocr_errors: list[str] = []
    ocr_lines = 0
    ocr_global_cache_hits = 0
    for pi in range(1, total_pages + 1):
        doc_path = work / "ocr_qwen35" / f"t1_p{pi}_loc.json"
        if not doc_path.exists():
            ocr_errors.append(f"page{pi}: missing output")
            continue
        doc = json.loads(doc_path.read_text(encoding="utf-8"))
        if doc.get("ocr_global_cache_hit"):
            ocr_global_cache_hits += 1
        if doc.get("error"):
            ocr_errors.append(f"page{pi}: {doc['error']}")
        pt, ct, tt = token_counts(doc.get("usage") or {})
        q_prompt += pt
        q_completion += ct
        q_total += tt
        page_seconds = float(doc.get("seconds") or 0.0)
        q_seconds += page_seconds
        q_call_seconds.append(page_seconds)
        q_wall_seconds.append(float(doc.get("wall_seconds") or page_seconds or 0.0))
        q_calls += int(doc.get("calls") or 1)
        if doc.get("split"):
            q_split_pages += 1
        ocr_lines += len(doc.get("lines") or [])
    # Per-task OCR rule: either all pages hit global cache (reuse results AND original OCR timing)
    # or all pages rerun OCR live (actual wall time already contains full OCR).
    ocr_cache_mode = "full_hit" if (total_pages > 0 and ocr_global_cache_hits == total_pages) else "full_rerun"
    ocr_reused_wall_ms = 0
    if ocr_cache_mode == "full_hit":
        # Parallel page OCR wall time is bounded by the slowest page's original wall_seconds.
        ocr_reused_wall_ms = round(max(q_wall_seconds or [0.0]) * 1000)
        stage_timings_ms["ocr"] = ocr_real_wall_ms + ocr_reused_wall_ms
    q_cost = qwen_cost_cny(q_prompt, q_completion)
    q_max_seconds = max(q_call_seconds) if q_call_seconds else 0.0
    q_min_seconds = min(q_call_seconds) if q_call_seconds else 0.0
    q_usage = make_usage(
        "dashscope",
        "qwen3.5-ocr",
        "page_line_ocr",
        calls=q_calls,
        duration_ms=round(q_max_seconds * 1000),
        prompt_tokens=q_prompt,
        completion_tokens=q_completion,
        total_tokens=q_total,
        cost_cny=q_cost,
        detail={"pages": total_pages, "ocr_lines": ocr_lines, "errors": ocr_errors,
                "split_accel": ocr_split_accel, "split_pages": q_split_pages,
                "ocr_global_cache_hits": ocr_global_cache_hits,
                "ocr_cache_mode": ocr_cache_mode,
                "ocr_real_wall_ms": ocr_real_wall_ms,
                "ocr_reused_wall_ms": ocr_reused_wall_ms,
                "split_calls": max(0, q_calls - total_pages),
                "min_call_seconds": round(q_min_seconds, 3),
                "max_call_seconds": round(q_max_seconds, 3),
                "sum_call_seconds": round(q_seconds, 3),
                "stage_wall_ms": stage_timings_ms["ocr"],
                "pricing_note": "按 qwen3.5-ocr 估算价 输入 ¥0.5/M、输出 ¥2/M token 统计；缓存命中复用结果与原 OCR 耗时，不重复计 token/费用/API 调用次数。"},
    )
    usage_records.append(q_usage)
    if ocr_errors:
        raise StrategyError("工作流 OCR 阶段存在失败页面: " + "; ".join(ocr_errors[:4]), usage_records)

    # ---------- Stage 2: no-column whole-page candidates + pseudo-figure filter (A1-67) ----------
    t0 = time.perf_counter()
    try:
        filtered_doc, dropped_pseudo, raw_count = build_candidates_no_columns(
            work, input_dir, names, task_id=1)
    except Exception as exc:
        raise StrategyError(f"工作流候选块阶段异常: {type(exc).__name__}: {exc}", usage_records) from exc
    stage_timings_ms["candidates"] = round((time.perf_counter() - t0) * 1000)

    blocks = filtered_doc.get("blocks") or []
    blocks_by_id = {b["id"]: b for b in blocks}

    # Synced pipeline keeps research-stage paths directly under the isolated run workspace.
    group_out = work / "group_think"

    # ---------- Stage 3: deepseek-flash thinking semantic grouping ----------
    t0 = time.perf_counter()
    group_error: str | None = None
    try:
        m_group = _load_module(SCRIPTS / "run_grouping_v32.py", f"{run_tag}_group")
        m_group.DATA = work
        m_group.INPUT = input_dir
        m_group.CANDS = work / "candidates"
        m_group.OUT_DIR = group_out
        m_group.PROMPT_FILE = GROUP_PROMPT_FILE
        m_group.SCHEMA_FILE = SCRIPTS / "schema.json"
        m_group.TASKS = tasks
        m_group.PARAMS = {"thinking": {"type": "enabled" if deepseek_thinking else "disabled"}}
        m_group.MAX_TOKENS = 65536
        m_group.SIGNIFICANT_MISSING_RETRY = True
        # A1-67 direct blocks prompt: no column number in the candidate table.
        m_group.build_prompt = lambda ti, blks, imgs, _m=m_group: build_prompt_no_columns(
            _m.PROMPT_FILE, _m.SCHEMA_FILE, blks, imgs)
        m_group.main(["--live"])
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
                    "thinking": deepseek_thinking,
                    "stage_wall_ms": stage_timings_ms.get("grouping", 0),
                    "pricing_note": "按 deepseek-flash 人民币高峰价估算：缓存命中 ¥0.04/M、未命中 ¥2/M、输出 ¥8/M；空闲时段 5 折。"}
    else:
        d_cny = 0.0
        d_duration_ms = stage_timings_ms.get("grouping", 0)
        d_detail = {"attempts": 0, "thinking": deepseek_thinking}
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

    # ---------- Stage 4: spatial fragments + VLM all-block clean (A1-67, no column key) ----------
    t0 = time.perf_counter()
    try:
        run_clean_no_columns(work, input_dir, names, task_id=1, workers=clean_workers,
                             key=get_env("DEEPSEEK_API_KEY"), group_mod=m_group,
                             thinking=deepseek_thinking)
    except Exception as exc:
        raise StrategyError(f"工作流清洗阶段异常: {type(exc).__name__}: {exc}", usage_records) from exc
    stage_timings_ms["clean"] = round((time.perf_counter() - t0) * 1000)

    clean_dir = work / "clean"
    clean_pred_path = clean_dir / "predictions.json"
    if not clean_pred_path.exists():
        raise StrategyError("工作流清洗阶段未生成 predictions.json", usage_records)

    # ---------- Stage 5: conservative global duplicate-ink cleanup (A1-68) ----------
    t0 = time.perf_counter()
    try:
        dup_stats = apply_global_duplicate_cleanup(work, input_dir, names, task_id=1)
    except Exception as exc:
        raise StrategyError(f"全局重复墨迹校验阶段异常: {type(exc).__name__}: {exc}", usage_records) from exc
    stage_timings_ms["dup_check"] = round((time.perf_counter() - t0) * 1000)

    # Aggregate VLM cleanup usage (one JSON per called question, retry_log keeps every attempt).
    c_calls = c_prompt = c_completion = c_total = 0
    c_hit = c_miss = 0
    c_seconds = 0.0
    c_min_call_seconds = float("inf")
    c_max_call_seconds = 0.0
    c_min_question_seconds = float("inf")
    c_max_question_seconds = 0.0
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
            q_seconds = 0.0
            if log:
                for a in log:
                    c_calls += 1
                    _merge_usage(clean_usage_all, a.get("usage"))
                    sec = float(a.get("seconds") or 0.0)
                    c_seconds += sec
                    q_seconds += sec
                    c_min_call_seconds = min(c_min_call_seconds, sec)
                    c_max_call_seconds = max(c_max_call_seconds, sec)
                    if a.get("reported_model"):
                        c_reported_models.append(str(a["reported_model"]))
            else:
                resp = rec.get("response") or {}
                c_calls += 1
                _merge_usage(clean_usage_all, resp.get("usage"))
                sec = float(resp.get("seconds") or 0.0)
                c_seconds += sec
                q_seconds += sec
                c_min_call_seconds = min(c_min_call_seconds, sec)
                c_max_call_seconds = max(c_max_call_seconds, sec)
                if resp.get("reported_model"):
                    c_reported_models.append(str(resp["reported_model"]))
            # One question's retries are sequential inside one parallel slot.
            c_min_question_seconds = min(c_min_question_seconds, q_seconds)
            c_max_question_seconds = max(c_max_question_seconds, q_seconds)
            if rec.get("error"):
                c_errors.append(f"{rec.get('case_id')}: {rec.get('error')}")
            c_removed_total += len(rec.get("removed") or [])
    # Ownership-conflict arbiter calls (only emitted when >=2 questions claim a block).
    arbiter_groups = 0
    arbiter_calls = 0
    arbiter_max_group_seconds = 0.0
    arbiter_errors: list[str] = []
    arb_dir = clean_dir / "arbiter"
    if arb_dir.exists():
        for af in sorted(arb_dir.glob("group_*/result.json")):
            try:
                arec = json.loads(af.read_text(encoding="utf-8"))
            except Exception:
                continue
            arbiter_groups += 1
            log = arec.get("retry_log") or []
            g_sec = 0.0
            for a in log:
                c_calls += 1
                arbiter_calls += 1
                _merge_usage(clean_usage_all, a.get("usage"))
                sec = float(a.get("seconds") or 0.0)
                c_seconds += sec
                g_sec += sec
                c_min_call_seconds = min(c_min_call_seconds, sec)
                c_max_call_seconds = max(c_max_call_seconds, sec)
                if a.get("reported_model"):
                    c_reported_models.append(str(a["reported_model"]))
            arbiter_max_group_seconds = max(arbiter_max_group_seconds, g_sec)
            if arec.get("error"):
                arbiter_errors.append(f"group_{arec.get('group')}: {arec.get('error')}")

    ownership_summary: dict[str, Any] = {}
    trace_path = clean_dir / "ownership_trace.json"
    if trace_path.exists():
        try:
            ownership_summary = (json.loads(trace_path.read_text(encoding="utf-8")) or {}).get("summary") or {}
        except Exception:
            ownership_summary = {}

    if c_calls == 0:
        c_min_call_seconds = 0.0
        c_min_question_seconds = 0.0
    c_prompt, c_completion, c_total = token_counts(clean_usage_all)
    c_hit = int(clean_usage_all.get("prompt_cache_hit_tokens") or 0)
    c_miss = int(clean_usage_all.get("prompt_cache_miss_tokens") or max(0, c_prompt - c_hit))
    c_cny = deepseek_cost_cny(clean_usage_all)
    c_usage = make_usage(
        "deepseek",
        "deepseek-flash",
        "vlm_cleanup",
        calls=c_calls,
        duration_ms=round(c_max_question_seconds * 1000),
        prompt_tokens=c_prompt,
        completion_tokens=c_completion,
        total_tokens=c_total,
        cost_cny=c_cny,
        cost_usd=0.0,
        detail={"called_questions": c_called_questions,
                "removed_blocks": c_removed_total,
                "arbiter_groups": arbiter_groups,
                "arbiter_calls": arbiter_calls,
                "arbiter_max_group_seconds": round(arbiter_max_group_seconds, 3),
                "arbiter_errors": arbiter_errors,
                "errors": c_errors,
                "reported_models": sorted(set(c_reported_models)),
                "thinking": deepseek_thinking,
                "workers": clean_workers,
                "min_call_seconds": round(c_min_call_seconds, 3),
                "max_call_seconds": round(c_max_call_seconds, 3),
                "min_question_seconds": round(c_min_question_seconds, 3),
                "max_question_seconds": round(c_max_question_seconds, 3),
                "sum_call_seconds": round(c_seconds, 3),
                "stage_wall_ms": stage_timings_ms["clean"],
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

    total_real_wall_ms = round((time.perf_counter() - t_all) * 1000)
    stage_timings_ms["total_real_wall"] = total_real_wall_ms
    stage_timings_ms["total"] = total_real_wall_ms + ocr_reused_wall_ms
    return StrategyResult(
        questions=questions,
        usage=usage_records,
        total_pages=total_pages,
        meta={
            "stages_ms": stage_timings_ms,
            "ocr_cache_mode": ocr_cache_mode,
            "ocr_real_wall_ms": ocr_real_wall_ms,
            "ocr_reused_wall_ms": ocr_reused_wall_ms,
            "total_real_wall_ms": total_real_wall_ms,
            "ocr_pages": total_pages,
            "ocr_lines": ocr_lines,
            "candidate_blocks": len(blocks),
            "candidate_blocks_raw": raw_count,
            "filtered_pseudo_figures": len(dropped_pseudo),
            "group_attempts": d_calls,
            "reported_models": d_reported_models,
            "clean_calls": c_calls,
            "clean_questions": c_called_questions,
            "clean_errors": c_errors,
            "arbiter_groups": arbiter_groups,
            "arbiter_calls": arbiter_calls,
            "ownership_summary": ownership_summary,
            "dup_check": dup_stats,
            "reliability": post_pred.get("reliability"),
            "deepseek_thinking": deepseek_thinking,
            "ocr_split_accel": ocr_split_accel,
            "ocr_split_pages": q_split_pages,
            "config": {"deepseek_thinking": deepseek_thinking, "ocr_split_accel": ocr_split_accel},
            "strategy_note": f"切题工作流（唯一归属账本架构）：qwen3.5-ocr 全页行定位{'（密集页空白带切块并行）' if ocr_split_accel else ''} → 不分栏候选块 + 伪图示过滤 → deepseek-flash {'thinking' if deepseek_thinking else 'non-thinking'} 分组 → 逐题 VLM 清洗与认领(adopt/remove) → 唯一归属解析（冲突上下文仲裁）→ 按最终保留块重算框与精确涂白交付 → 只读跨题重叠审计。",
        },
    )