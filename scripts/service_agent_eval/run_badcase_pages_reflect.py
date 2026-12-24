#!/usr/bin/env python3
"""Page-only visual-reflection rerun for the two remaining bad cases.

Cases:
  - Task2 (task_id=12) page 2, Q9
  - Task7 (task_id=17) page 3, Q15

Only these two pages are normalized/prepared/called; historical runs are read-only.
"""
from __future__ import annotations

import base64
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "service"))
import app.strategies.agent as ag  # noqa: E402
from app.config import DATA_DIR  # noqa: E402
from app.files import crop_image_from_pages  # noqa: E402

REF_DIR = ROOT / "data/A1-36/regression49"
OUT_ROOT = ROOT / "results/service_agent_eval_t1_t10/whiteout_reflect_t2q9_t7q15_work"
RAW_OUT = ROOT / "results/service_agent_eval_t1_t10/whiteout_reflect_t2q9_t7q15_raw.json"
EVAL_OUT = ROOT / "results/service_agent_eval_t1_t10/whiteout_reflect_t2q9_t7q15_eval.json"
INK, TOL = 170, 30

CASES = [
    {
        "task_no": 2, "task_id": 12, "page_no": 2, "question_no": "9",
        "preview": "uploads/task_12/pages/file001_p002.jpg",
        "ref_image": "v1__t2-page2.jpg",
        "prev_run": 186, "prev_labels": ["extra_ink"], "prev_extra": 8135,
    },
    {
        "task_no": 7, "task_id": 17, "page_no": 3, "question_no": "15",
        "preview": "uploads/task_17/pages/file001_p003.jpg",
        "ref_image": "v1__t7-page3.jpg",
        "prev_run": 181, "prev_labels": ["missing_ink"], "prev_miss": 1840,
    },
]


def clip(b, W, H):
    x0, y0, x1, y1 = [int(round(v)) for v in b]
    return max(0, x0), max(0, y0), min(W, x1), min(H, y1)


def ref_to_a4(b, W0, H0):
    W, H = ag.A4_PAGE_WIDTH, ag.A4_PAGE_HEIGHT
    s = min(W / max(1, W0), H / max(1, H0))
    nw = max(1, int(round(W0 * s)))
    nh = max(1, int(round(H0 * s)))
    ox, oy = (W - nw) // 2, (H - nh) // 2
    return [ox + b[0] * s, oy + b[1] * s, ox + b[2] * s, oy + b[3] * s]


def frag_rects(f, W, H):
    rects = f.get("mask_rects") or []
    if not rects and f.get("mask_rects_norm"):
        rects = [[r[0] * W, r[1] * H, r[2] * W, r[3] * H] for r in f["mask_rects_norm"]]
    if not rects:
        rects = [f.get("bbox_px") or f.get("bbox")]
    out = []
    for r in rects or []:
        if not r or len(r) != 4:
            continue
        x0, y0, x1, y1 = clip(r, W, H)
        if x1 > x0 and y1 > y0:
            out.append([x0, y0, x1, y1])
    return out


def find_q(blocks, qno):
    for b in blocks or []:
        if isinstance(b, dict) and str(b.get("kind") or "").lower() == "question" \
                and str(b.get("printed_number") or "") == str(qno):
            return b
    return None


def block_refs(block):
    if not block:
        return []
    refs = []
    for it in block.get("blocks") or []:
        if not isinstance(it, dict):
            continue
        refs.append(it.get("figure") if it.get("figure") not in (None, "") else it.get("band"))
    return refs


def one_case(case: dict) -> dict:
    t0 = time.perf_counter()
    work = OUT_ROOT / f"task{case['task_id']}_page{case['page_no']}"
    agent_dir = work / "agent"
    pages_dir = agent_dir / "pages"
    annotated_dir = agent_dir / "annotated"
    reflect_dir = agent_dir / "visual_reflect"
    crops_dir = work / "crops"
    for d in (pages_dir, annotated_dir, reflect_dir, crops_dir):
        d.mkdir(parents=True, exist_ok=True)

    src = DATA_DIR / case["preview"]
    norm_path = pages_dir / f"page{case['page_no']:04d}.jpg"
    with Image.open(src) as raw:
        norm = ag._normalize_a4_page(raw.convert("RGB"))
    norm.save(norm_path, "JPEG", quality=95, optimize=True)
    prep = ag._prepare_page(norm_path, case["page_no"], annotated_dir / f"page{case['page_no']:04d}_bands.jpg")
    prep_ms = round((time.perf_counter() - t0) * 1000)

    # Initial VLM classification (same call shape as run_agent).
    content_init = [{"type": "text", "text": ag._page_prompt(prep)}]
    for img in prep.get("call_images") or [prep["annotated"]]:
        image_b64 = base64.b64encode(Path(img).read_bytes()).decode("ascii")
        content_init.append({"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + image_b64}})
    t_init = time.perf_counter()
    init_res = ag._call_agent(content_init, max_tokens=4096, thinking=False)
    init_wall = round(time.perf_counter() - t_init, 3)
    init_blocks = (init_res.get("json") or {}).get("blocks") or []

    # Visual reflection with the new whiteout checklist.
    refl_img = ag._visual_reflect_image(
        prep, init_blocks, reflect_dir / f"page{case['page_no']:04d}_classified.jpg", scale=1.5
    )
    refl_prompt = ag._visual_reflect_prompt(prep, init_blocks)
    (reflect_dir / f"page{case['page_no']:04d}_prompt.txt").write_text(refl_prompt, encoding="utf8")
    content_refl = [
        {"type": "text", "text": refl_prompt},
        {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," +
                                            base64.b64encode(Path(refl_img).read_bytes()).decode("ascii")}},
    ]
    t_refl = time.perf_counter()
    refl_res = ag._call_agent(content_refl, max_tokens=4096, thinking=False)
    refl_wall = round(time.perf_counter() - t_refl, 3)
    final_blocks = (refl_res.get("json") or {}).get("blocks") or init_blocks

    # Persist raw VLM pages for audit.
    (agent_dir / "raw_vlm_initial_pages.json").write_text(
        json.dumps({str(case["page_no"]): init_res.get("json")}, ensure_ascii=False, indent=2), encoding="utf8")
    (agent_dir / "raw_vlm_reflect_pages.json").write_text(
        json.dumps({str(case["page_no"]): refl_res.get("json")}, ensure_ascii=False, indent=2), encoding="utf8")
    (agent_dir / "raw_vlm_pages.json").write_text(
        json.dumps({str(case["page_no"]): {"blocks": final_blocks}}, ensure_ascii=False, indent=2), encoding="utf8")

    # Apply blocks -> normalized questions for this page.
    questions_raw, rejected = ag._apply_blocks(
        [{"page": case["page_no"], "blocks": final_blocks}], {case["page_no"]: prep}
    )
    questions = ag._normalize_questions(questions_raw, {case["page_no"]: prep})
    q = next((x for x in questions if str(x.get("question_no")) == str(case["question_no"])), None)
    if q is not None:
        crop_path = crops_dir / f"q_{case['question_no']}.jpg"
        try:
            crop_image_from_pages({case["page_no"]: norm_path}, q["fragments"], crop_path)
        except Exception:
            pass

    # Strict-mask evaluation against reference for this question only.
    ref_doc = json.loads((REF_DIR / "reference_source.json").read_text(encoding="utf8"))
    ref_task = next(t for t in ref_doc["tasks"] if int(t["task"]) == case["task_no"])
    rq = next((x for x in ref_task["questions"] if str(x.get("number")) == str(case["question_no"])), None)
    ref_im = Image.open(REF_DIR / "input" / case["ref_image"]).convert("RGB")
    W0, H0 = ref_im.size
    ink = np.array(ag._normalize_a4_page(ref_im).convert("L")) < INK
    H, W = ink.shape
    Rb = np.zeros((H, W), bool)
    ref_bboxes = []
    if rq:
        for f in rq.get("fragments") or []:
            if int(f.get("page") or 0) != case["page_no"]:
                continue
            bb = ref_to_a4(f["bbox"], W0, H0)
            ref_bboxes.append([case["page_no"], *bb])
            x0, y0, x1, y1 = clip(bb, W, H)
            Rb[y0:y1, x0:x1] = True
    Pb = np.zeros((H, W), bool)
    pred_mask_rects = []
    pred_bboxes = []
    if q:
        for f in q["fragments"]:
            if int(f.get("page") or 0) != case["page_no"]:
                continue
            pred_bboxes.append([case["page_no"], *[float(v) for v in (f.get("bbox_px") or f.get("bbox"))]])
            for x0, y0, x1, y1 in frag_rects(f, W, H):
                pred_mask_rects.append([case["page_no"], *[float(v) for v in (x0, y0, x1, y1)]])
                Pb[y0:y1, x0:x1] = True
    miss = int((ink & Rb & ~Pb).sum())
    extra = int((ink & Pb & ~Rb).sum())
    labels = []
    if miss > TOL:
        labels.append("missing_ink")
    if extra > TOL:
        labels.append("extra_ink")

    usage = {}
    for src_usage in (init_res.get("usage") or {}, refl_res.get("usage") or {}):
        for k, v in src_usage.items():
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                usage[k] = int(usage.get(k, 0)) + int(v)
    try:
        cost = ag.deepseek_cost_cny(usage)
    except Exception:
        cost = None

    iq = find_q(init_blocks, case["question_no"])
    fq = find_q(final_blocks, case["question_no"])
    return {
        "task_no": case["task_no"], "task_id": case["task_id"],
        "page_no": case["page_no"], "question_no": case["question_no"],
        "prev_run": case["prev_run"], "prev_labels": case.get("prev_labels"),
        "prev_miss": case.get("prev_miss"), "prev_extra": case.get("prev_extra"),
        "labels": labels, "miss_px": miss, "extra_px": extra,
        "strict_pass": not labels,
        "initial_q_refs": block_refs(iq),
        "reflect_q_refs": block_refs(fq),
        "reflect_changed": json.dumps(init_blocks, ensure_ascii=False, sort_keys=True)
                           != json.dumps(final_blocks, ensure_ascii=False, sort_keys=True),
        "whiteout_checklist": ag._reflect_whiteout_checklist(prep, init_blocks),
        "ref_bbox": ref_bboxes, "pred_bbox": pred_bboxes, "pred_mask_rects": pred_mask_rects,
        "questions_all": questions, "rejected": rejected,
        "usage": usage, "cost_cny": cost,
        "initial_seconds": init_res.get("seconds"), "initial_calls": init_res.get("calls"),
        "reflect_seconds": refl_res.get("seconds"), "reflect_calls": refl_res.get("calls"),
        "initial_wall_s": init_wall, "reflect_wall_s": refl_wall,
        "prepare_ms": prep_ms, "page_wall_s": round(time.perf_counter() - t0, 3),
        "work_dir": str(work),
        "reflect_prompt_path": str(reflect_dir / f"page{case['page_no']:04d}_prompt.txt"),
        "reflect_image_path": str(refl_img),
        "crop_path": str(crops_dir / f"q_{case['question_no']}.jpg"),
    }


def main():
    if RAW_OUT.exists() or EVAL_OUT.exists():
        raise SystemExit(f"output already exists, refusing to overwrite: {RAW_OUT}")
    ag.ensure_runtime_env()
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    results = []
    with ThreadPoolExecutor(max_workers=len(CASES)) as ex:
        futs = {ex.submit(one_case, c): c for c in CASES}
        for fut in as_completed(futs):
            results.append(fut.result())
    results.sort(key=lambda r: r["task_no"])
    wall = round(time.perf_counter() - t0, 3)
    raw = {"mode": "whiteout_reflect_page_only", "wall_s": wall,
           "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"), "cases": results}
    RAW_OUT.write_text(json.dumps(raw, ensure_ascii=False, indent=2), encoding="utf8")
    summary = {
        "rerun_pages": len(results),
        "strict_ok": sum(1 for r in results if r["strict_pass"]),
        "flagged": [f"T{r['task_no']}-Q{r['question_no']}" for r in results if not r["strict_pass"]],
        "miss_px_total": sum(r["miss_px"] for r in results),
        "extra_px_total": sum(r["extra_px"] for r in results),
        "llm_calls": sum((r.get("initial_calls") or 0) + (r.get("reflect_calls") or 0) for r in results),
        "cost_cny": round(sum(float(r.get("cost_cny") or 0) for r in results), 6),
        "wall_s": wall,
    }
    EVAL_OUT.write_text(json.dumps({"summary": summary, "cases": results}, ensure_ascii=False, indent=2), encoding="utf8")
    for r in results:
        print(f"T{r['task_no']}-Q{r['question_no']} pass={r['strict_pass']} labels={r['labels']} "
              f"miss={r['miss_px']} extra={r['extra_px']} changed={r['reflect_changed']} "
              f"init_refs={r['initial_q_refs']} reflect_refs={r['reflect_q_refs']} "
              f"init_s={r['initial_seconds']} refl_s={r['reflect_seconds']} cost={r['cost_cny']}")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()