"""A1-65: run ExamSplit open-source pipeline on the 99-Task benchmark using DeepSeek API.

We reuse ExamSplit's own:
  - DeepSeek prompt + JSON protocol (app/ai/prompt_manager.py, prompts/detect_markers_deepseek.txt)
  - response parser (app/ai/response_parser.py)
  - AIMarkerDetector marker conversion (app/detection/marker_detector.py)
  - BoundaryResolver, CrossPageResolver, ConsistencyChecker

Only transport differs: instead of the desktop GUI/PDF rendering, page images are sent
directly to DeepSeek's OpenAI-compatible chat completions API with thinking disabled.
The normalized bboxes are mapped back onto the original page pixel dimensions.
"""
import argparse
import base64
from dataclasses import dataclass
import io
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Optional, Tuple

from PIL import Image

HERE = Path(__file__).resolve().parent
PROJ = HERE.parents[1]
SRC = HERE / "examsplit_src"
sys.path.insert(0, str(SRC))

from app.ai.prompt_manager import PromptManager  # noqa: E402
from app.ai.response_parser import parse_exam_split_json  # noqa: E402

# Avoid PySide6 (GUI-only dependency): stub app.pdf submodules imported by marker_detector.
import types as _types
_pdf_pkg = _types.ModuleType("app.pdf")
_pdf_pkg.__path__ = [str(SRC / "app" / "pdf")]
sys.modules["app.pdf"] = _pdf_pkg
_reader = _types.ModuleType("app.pdf.reader")
class _PageType:
    TEXT_PDF = "TEXT_PDF"
    IMAGE_PDF = "IMAGE_PDF"
    MIXED_PDF = "MIXED_PDF"
class _PDFReader:
    pass
_reader.PDFReader = _PDFReader
_reader.PageType = _PageType
sys.modules["app.pdf.reader"] = _reader
_renderer = _types.ModuleType("app.pdf.renderer")
class _PDFRenderer:
    @staticmethod
    def render_page_to_image_file(*a, **k):
        raise RuntimeError("PDFRenderer stub should not be called")
_renderer.PDFRenderer = _PDFRenderer
sys.modules["app.pdf.renderer"] = _renderer

from app.detection.boundary_resolver import BoundaryResolver  # noqa: E402
from app.detection.cross_page_resolver import CrossPageResolver  # noqa: E402
from app.detection.consistency import ConsistencyChecker  # noqa: E402


@dataclass
class QuestionMarker:
    """Local copy of ExamSplit's QuestionMarker (avoid importing PySide6 via pdf package)."""
    number: str
    page_index: int
    normalized_point: Tuple[float, float]
    normalized_bbox: Optional[Tuple[float, float, float, float]] = None
    question_type: Optional[str] = None
    confidence: float = 1.0
    raw_text: str = ""
    is_section_header: bool = False

D36 = PROJ / "data/A1-36"
D57 = PROJ / "data/A1-57" / "base"
D61 = PROJ / "data/A1-61" / "base"
D61B = PROJ / "data/A1-61" / "base_new20"
OUT = PROJ / "data/A1-65"

TAG_CONFIG = {
    "val_reg": (D36 / "regression49", D36 / "regression49" / "reference_source.json"),
    "val_test": (D36, D36 / "reference_source.json"),
    "val_v6": (D57, D57 / "reference_source.json"),
    "test_new10": (D61, D61 / "reference_source.json"),
    "test_new20": (D61B, D61B / "reference_source.json"),
}

API_HOST = "api.deepseek.com"
API_PATH = "/chat/completions"
MODEL = "deepseek-flash"

SYSTEM_PROMPT = PromptManager.get_system_prompt(
    "detect_markers", {"provider_id": "deepseek", "model_name": MODEL}
)
USER_TEXT = "请根据给出的试卷页面图像，识别所有独立题目及其完整边界区域。"


def call_page(img_path: Path, thinking: str = "disabled", timeout: int = 180):
    key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if not key:
        raise RuntimeError("DEEPSEEK_API_KEY not set")
    img = Image.open(img_path).convert("RGB")
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=False)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    content = [
        {"type": "text", "text": USER_TEXT},
        {
            "type": "image_url",
            "image_url": {"url": f"data:image/png;base64,{b64}", "detail": "high"},
        },
    ]
    payload = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": content},
        ],
        "temperature": 0.1,
        "response_format": {"type": "json_object"},
        "thinking": {"type": thinking},
    }
    # Match ExamSplit provider: retry once without response_format if rejected.
    import http.client

    last_err = None
    for attempt in range(2):
        conn = http.client.HTTPSConnection(API_HOST, timeout=timeout)
        t0 = time.perf_counter()
        try:
            conn.request(
                "POST",
                API_PATH,
                json.dumps(payload, ensure_ascii=False).encode("utf8"),
                {
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {key}",
                },
            )
            r = conn.getresponse()
            raw = r.read().decode("utf8", "replace")
            sec = round(time.perf_counter() - t0, 3)
            if r.status == 200:
                data = json.loads(raw)
                text = data["choices"][0]["message"]["content"] or ""
                return {
                    "ok": True,
                    "seconds": sec,
                    "usage": data.get("usage") or {},
                    "content": text,
                    "raw_response": raw,
                    "attempt": attempt + 1,
                }
            # If response_format is rejected, retry once without it (ExamSplit behavior).
            if attempt == 0 and "response_format" in raw and "json_object" in raw:
                payload.pop("response_format", None)
                last_err = f"HTTP {r.status}: {raw[:300]}"
                continue
            # If response_format rejected silently or model unsupported, record error.
            last_err = f"HTTP {r.status}: {raw[:300]}"
            break
        except Exception as e:
            sec = round(time.perf_counter() - t0, 3)
            last_err = f"{type(e).__name__}: {str(e)[:250]}"
            if attempt == 0:
                time.sleep(1.0)
                continue
            break
        finally:
            conn.close()
    return {"ok": False, "error": last_err, "seconds": sec}


def marker_from_result_questions(questions, page_index: int):
    """Mirror AIMarkerDetector.detect_page marker conversion."""
    markers = []
    for q in questions:
        if q.segments:
            seg = q.segments[0]
            pt = (seg.normalized_bbox[0], seg.normalized_bbox[1])
            bbox = seg.normalized_bbox
        elif q.start_anchor:
            pt = q.start_anchor.normalized_point
            bbox = None
        else:
            pt = (0.05, 0.1)
            bbox = None
        markers.append(
            QuestionMarker(
                number=q.display_number,
                page_index=page_index,
                normalized_point=pt,
                normalized_bbox=bbox,
                question_type=q.question_type,
                confidence=q.confidence,
                raw_text="",
            )
        )
    markers.sort(key=lambda m: m.normalized_point[1])
    return markers


def fallback_markers(page_index: int, err: str = ""):
    slots = [(f"P{page_index + 1}-1", (0.05, 0.08)), (f"P{page_index + 1}-2", (0.05, 0.50))]
    return [
        QuestionMarker(
            number=num,
            page_index=page_index,
            normalized_point=pt,
            confidence=0.40,
            raw_text=f"fallback: {err[:80]}",
        )
        for num, pt in slots
    ]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="", help="tag:task[,tag:task...] e.g. val_reg:16")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--thinking", default="disabled", choices=["disabled", "enabled"])
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()

    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)

    selected = None
    if args.only.strip():
        selected = set()
        for item in args.only.split(","):
            tag, ti = item.split(":")
            selected.add((tag, int(ti)))

    # Build page jobs from the same task/image manifest used by A1-64.
    jobs = []
    task_pages = {}  # (tag, task) -> list of (page_index, img_path, W, H)
    task_meta = {}
    for tag, (base, ref_path) in TAG_CONFIG.items():
        pred = json.loads((PROJ / "data/A1-64" / tag / "clean/predictions.json").read_text(encoding="utf8"))
        for t in pred["tasks"]:
            ti = int(t["task"])
            if selected is not None and (tag, ti) not in selected:
                continue
            pages = []
            for pi, fn in enumerate(t["images"], 1):
                fp = base / "input" / fn
                with Image.open(fp) as im:
                    W, H = im.size
                pages.append((pi, fp, W, H))
                jobs.append((tag, ti, pi, fp))
            task_pages[(tag, ti)] = pages
            task_meta[(tag, ti)] = {"images": t["images"], "base": str(base), "ref": str(ref_path)}

    print(f"[A1-65] tasks={len(task_pages)} pages={len(jobs)} workers={args.workers} thinking={args.thinking}", flush=True)

    results = {}
    lock = threading.Lock()
    done = 0
    t_all = time.perf_counter()

    def run_job(job):
        tag, ti, pi, fp = job
        t0 = time.perf_counter()
        resp = call_page(fp, thinking=args.thinking)
        elapsed = round(time.perf_counter() - t0, 3)
        parsed = None
        err = None
        if resp.get("ok"):
            try:
                parsed = parse_exam_split_json(resp["content"])
            except Exception as e:
                err = f"parse: {type(e).__name__}: {str(e)[:300]}"
        else:
            err = resp.get("error")
        # Store parsed questions as plain dicts.
        parsed_doc = None
        if parsed is not None:
            parsed_doc = {
                "questions": [
                    {
                        "display_number": str(q.display_number),
                        "question_type": str(q.question_type.value if hasattr(q.question_type, "value") else q.question_type or ""),
                        "continuation": bool(q.continuation),
                        "confidence": q.confidence,
                        "segments": [
                            {"page_index": int(s.page_index), "normalized_bbox": list(s.normalized_bbox)}
                            for s in q.segments
                        ],
                    }
                    for q in parsed.questions
                ],
                "warnings": parsed.warnings,
            }
        return job, {
            "ok": bool(resp.get("ok")),
            "seconds": elapsed,
            "api_seconds": resp.get("seconds"),
            "usage": resp.get("usage") or {},
            "error": err,
            "parsed": parsed_doc,
            "raw_content": resp.get("content") if not parsed_doc else None,
        }

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(run_job, j) for j in jobs]
        for fu in as_completed(futs):
            job, res = fu.result()
            with lock:
                results[job[:3]] = res
                done += 1
                if done % 20 == 0 or done == len(jobs):
                    okc = sum(1 for v in results.values() if v.get("parsed") is not None)
                    errc = sum(1 for v in results.values() if v.get("parsed") is None)
                    print(
                        f"[A1-65] {done}/{len(jobs)} parsed_ok={okc} parse_err={errc} elapsed={time.perf_counter()-t_all:.0f}s",
                        flush=True,
                    )

    # Assemble per tag predictions.
    raw_root = out_root / "raw"
    raw_root.mkdir(parents=True, exist_ok=True)
    total_q = 0
    total_pages = 0
    total_api_ok = 0
    total_errors = 0
    total_usage = {}
    for tag, (base, ref_path) in TAG_CONFIG.items():
        pred_doc = {
            "experiment": "A1-65",
            "variant": "examsplit_deepseek_flash",
            "method": "ExamSplit prompt + response_parser + AIMarkerDetector markers + BoundaryResolver + CrossPageResolver + ConsistencyChecker",
            "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "model": MODEL,
            "thinking": args.thinking,
            "tasks": [],
        }
        task_keys = sorted([k for k in task_pages if k[0] == tag], key=lambda k: k[1])
        for _, ti in task_keys:
            pages = task_pages[(tag, ti)]
            page_qs_map = {}
            page_sizes = {}
            task_errs = []
            for pi, fp, W, H in pages:
                page_sizes[pi - 1] = (W, H)
                r = results[(tag, ti, pi)]
                total_pages += 1
                total_api_ok += 1 if r.get("ok") else 0
                if r.get("error"):
                    total_errors += 1
                    task_errs.append({"page": pi, "error": r["error"]})
                for k, v in (r.get("usage") or {}).items():
                    if isinstance(v, (int, float)) and not isinstance(v, bool):
                        total_usage[k] = total_usage.get(k, 0) + v
                parsed_doc = r.get("parsed")
                questions = []
                if parsed_doc is not None:
                    # Reconstruct lightweight question objects in the exact schema parser uses.
                    questions = parsed_doc["questions"]
                markers = []
                for qd in questions:
                    segs = qd.get("segments") or []
                    if segs:
                        nb = segs[0]["normalized_bbox"]
                        pt = (nb[0], nb[1])
                        bbox = tuple(nb)
                    else:
                        pt = (0.05, 0.1)
                        bbox = None
                    markers.append(
                        QuestionMarker(
                            number=qd["display_number"],
                            page_index=pi - 1,
                            normalized_point=pt,
                            normalized_bbox=bbox,
                            question_type=qd.get("question_type"),
                            confidence=qd.get("confidence", 0.95),
                            raw_text="",
                        )
                    )
                if not markers:
                    err = (task_errs[-1]["error"] if task_errs else "0 markers")
                    markers = fallback_markers(pi - 1, err)
                    task_errs.append({"page": pi, "error": f"fallback_2_markers: {err}"})
                markers.sort(key=lambda m: m.normalized_point[1])
                page_qs_map[pi - 1] = BoundaryResolver().resolve_page_questions(
                    markers, page_index=pi - 1, page_width=W, page_height=H, text_blocks=None
                )
                # dump raw page record for audit
                rp = raw_root / tag / f"t{ti}" / f"page{pi}.json"
                rp.parent.mkdir(parents=True, exist_ok=True)
                rp.write_text(
                    json.dumps(
                        {
                            "tag": tag,
                            "task": ti,
                            "page": pi,
                            "image": str(fp),
                            "size": [W, H],
                            "ok": r.get("ok"),
                            "api_seconds": r.get("api_seconds"),
                            "seconds": r.get("seconds"),
                            "error": r.get("error"),
                            "usage": r.get("usage"),
                            "parsed_questions": questions,
                            "raw_content": r.get("raw_content"),
                        },
                        ensure_ascii=False,
                        indent=2,
                    ),
                    encoding="utf8",
                )
            # Cross-page resolution + consistency check
            all_qs = CrossPageResolver().resolve(page_qs_map, len(pages))
            all_qs = ConsistencyChecker().check(all_qs)
            out_qs = []
            for qi, q in enumerate(all_qs, 1):
                frags = []
                for seg in q.segments or []:
                    p_idx = int(seg.page_index)
                    if p_idx not in page_sizes:
                        continue
                    W, H = page_sizes[p_idx]
                    x1, y1, x2, y2 = seg.normalized_bbox
                    px = [
                        max(0, min(W, int(round(x1 * W)))),
                        max(0, min(H, int(round(y1 * H)))),
                        max(0, min(W, int(round(x2 * W)))),
                        max(0, min(H, int(round(y2 * H)))),
                    ]
                    if px[2] > px[0] and px[3] > px[1]:
                        frags.append({"page": p_idx + 1, "column": 1, "bbox": px})
                out_qs.append({"id": qi, "number": str(q.display_number), "fragments": frags})
            total_q += len(out_qs)
            pred_doc["tasks"].append(
                {
                    "task": ti,
                    "images": task_meta[(tag, ti)]["images"],
                    "questions": out_qs,
                    "errors": task_errs,
                }
            )
        pred_doc["total"] = len(pred_doc["tasks"])
        (out_root / tag).mkdir(parents=True, exist_ok=True)
        (out_root / tag / "predictions.json").write_text(
            json.dumps(pred_doc, ensure_ascii=False, indent=2), encoding="utf8"
        )
        print(f"[A1-65] wrote {tag} tasks={len(pred_doc['tasks'])} questions={sum(len(t['questions']) for t in pred_doc['tasks'])}", flush=True)

    stats = {
        "tasks": len(task_pages),
        "pages": total_pages,
        "api_ok": total_api_ok,
        "errors": total_errors,
        "questions": total_q,
        "seconds": round(time.perf_counter() - t_all, 2),
        "usage": total_usage,
        "thinking": args.thinking,
        "model": MODEL,
    }
    (out_root / "run_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf8")
    print("STATS", json.dumps(stats, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()