"""A1-65: ExamSplit experimental Local Small-Model pipeline on 7 historical bad cases.

Adapted components (per user request):
  - OCR: Qwen3.5-OCR line locator (replaces PaddleOCR; returns text + normalized bbox)
  - VLM verification: DeepSeek-Flash (replaces local qwen2.5vl:3b)
  - Layout backend: NativeDocLayoutProvider (no PaddleOCR/PP-DocLayout installed)
  - Everything else uses the real ExamSplit `LocalAnalysisService` and local_detection modules unchanged.

Only the 6 Tasks / 16 pages containing the 7 historical bad cases are processed.
"""
import argparse
import json
import logging
import os
import re
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import fitz
import types
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
PROJ = HERE.parents[1]
SRC = HERE / "examsplit_src"
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(PROJ / "scripts" / "A1-13"))

# Avoid importing optional PySide6 UI modules via package __init__; we only need core service.
import app  # noqa: E402
for _pkg, _rel in [
    ("app.experimental", Path("app") / "experimental"),
    ("app.experimental.local_recognition", Path("app") / "experimental" / "local_recognition"),
]:
    _m = types.ModuleType(_pkg)
    _m.__path__ = [str(SRC / _rel)]
    sys.modules[_pkg] = _m

from qwen_client import chat_images, extract_chat_text  # noqa: E402

from app.experimental.local_ai.config import LocalModelConfig  # noqa: E402
from app.experimental.local_ai.types import OCRBlock  # noqa: E402
from app.experimental.local_ai.base import LocalOCRProvider  # noqa: E402
from app.experimental.local_ai.local_vlm import OpenAILocalVLMProvider  # noqa: E402
from app.experimental.local_ai.layout_backend import NativeDocLayoutProvider  # noqa: E402
from app.experimental.local_recognition.service import LocalAnalysisService  # noqa: E402

D36 = PROJ / "data/A1-36"
D57 = PROJ / "data/A1-57" / "base"
D61 = PROJ / "data/A1-61" / "base"
D61B = PROJ / "data/A1-61" / "base_new20"
BASE = {
    "val_reg": D36 / "regression49",
    "val_test": D36,
    "val_v6": D57,
    "test_new10": D61,
    "test_new20": D61B,
}
TASKS = [
    ("val_reg", 11, [("6", "Task11-6")]),
    ("val_reg", 16, [("4", "Task16-4")]),
    ("val_test", 2, [("11", "Task51-11")]),
    ("test_new20", 2, [("2", "Task81-2")]),
    ("test_new20", 8, [("8", "Task87-8")]),
    ("test_new20", 16, [("4", "Task95-4"), ("5", "Task95-5")]),
]
OUT = PROJ / "data/A1-65/local_qwen"
OCR_MODEL = "qwen3.5-ocr"
VLM_MODEL = "deepseek-flash"
Q35_LOC_PROMPT = (
    "定位所有的文字行，并且返回每个文字行的边界框和文字内容。请只输出 JSON 数组，"
    "格式为 [{\"bbox_2d\":[x1,y1,x2,y2],\"text\":\"...\"}]，其中坐标为 0-1000 归一化坐标，"
    "按阅读顺序排列。"
)


def load_meta():
    meta = {}
    for tag, ti, cases in TASKS:
        pred = json.loads((PROJ / "data/A1-64" / tag / "clean/predictions.json").read_text(encoding="utf8"))
        t = next(x for x in pred["tasks"] if int(x["task"]) == ti)
        meta[(tag, ti)] = t
    return meta


def make_pdf(images, out_pdf: Path):
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    doc = fitz.open()
    for fp in images:
        with Image.open(fp) as im:
            W, H = im.size
        wpt = W * 72.0 / 180.0
        hpt = H * 72.0 / 180.0
        page = doc.new_page(width=wpt, height=hpt)
        page.insert_image(fitz.Rect(0, 0, wpt, hpt), filename=str(fp), keep_proportion=False)
    doc.save(str(out_pdf))
    doc.close()


def fix_json_escapes(s):
    return re.sub(r'(?<!\\)\\(?!["\\/bfnrtu])', r'\\\\', s)


def parse_q35_loc(content, w, h):
    s = (content or "").strip()
    s = re.sub(r"^```(?:json)?\s*", "", s)
    s = re.sub(r"\s*```$", "", s)
    if not s.startswith("["):
        i, j = s.find("["), s.rfind("]")
        s = s[i:j + 1] if i >= 0 and j > i else s
    s = fix_json_escapes(s)
    arr = json.loads(s)
    lines = []
    for it in arr:
        b = it.get("bbox_2d") or it.get("bbox")
        if not (isinstance(b, (list, tuple)) and len(b) == 4):
            continue
        x0, y0, x1, y1 = [float(v) for v in b]
        x0, x1 = sorted((x0, x1)); y0, y1 = sorted((y0, y1))
        x0 = max(0.0, min(1000.0, x0)); x1 = max(0.0, min(1000.0, x1))
        y0 = max(0.0, min(1000.0, y0)); y1 = max(0.0, min(1000.0, y1))
        if x1 - x0 < 1 or y1 - y0 < 1:
            continue
        text = str(it.get("text", "")).strip()
        if not text:
            continue
        lines.append({
            "bbox_2d": [x0, y0, x1, y1],
            "bbox_norm": [x0 / 1000.0, y0 / 1000.0, x1 / 1000.0, y1 / 1000.0],
            "bbox_px": [round(x0 / 1000 * w, 1), round(y0 / 1000 * h, 1),
                        round(x1 / 1000 * w, 1), round(y1 / 1000 * h, 1)],
            "text": text,
        })
    return lines


def ocr_page_file(page_img: Path, cache_json: Path):
    if cache_json.exists():
        d = json.loads(cache_json.read_text(encoding="utf8"))
        if d.get("lines") is not None and not d.get("error"):
            return d
    with Image.open(page_img) as im:
        w, h = im.size
    t0 = time.perf_counter()
    last_err = None
    for attempt in range(2):
        try:
            r = chat_images(OCR_MODEL, [page_img], Q35_LOC_PROMPT, max_tokens=12000, timeout=300)
            if r.get("status") != 200:
                raise RuntimeError(f"HTTP {r.get('status')}: {str(r.get('raw'))[:300]}")
            txt = extract_chat_text(r)
            lines = parse_q35_loc(txt, w, h)
            doc = {
                "engine": OCR_MODEL,
                "mode": "loc",
                "image": page_img.name,
                "width": w, "height": h,
                "lines": lines,
                "seconds": r.get("seconds"),
                "usage": (r.get("data") or {}).get("usage"),
                "finish": (r.get("data") or {}).get("choices", [{}])[0].get("finish_reason"),
                "raw_text": txt,
                "wall_seconds": round(time.perf_counter() - t0, 2),
                "error": None,
            }
            cache_json.parent.mkdir(parents=True, exist_ok=True)
            cache_json.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf8")
            return doc
        except Exception as e:
            last_err = e
            time.sleep(2 * (attempt + 1))
    doc = {"engine": OCR_MODEL, "mode": "loc", "image": page_img.name, "width": w, "height": h,
           "lines": [], "seconds": None, "usage": None, "finish": None, "raw_text": "",
           "wall_seconds": round(time.perf_counter() - t0, 2), "error": f"{type(last_err).__name__}: {last_err}"}
    cache_json.parent.mkdir(parents=True, exist_ok=True)
    cache_json.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf8")
    return doc


def stage_prepare(meta):
    """Create PDFs + 180dpi page JPGs; run cached Qwen OCR for 16 pages in parallel."""
    pages = []
    for tag, ti, cases in TASKS:
        images = meta[(tag, ti)]["images"]
        base = BASE[tag]
        img_paths = [base / "input" / fn for fn in images]
        work = OUT / "work" / f"{tag}_t{ti}"
        work.mkdir(parents=True, exist_ok=True)
        pdf_path = work / f"{tag}_t{ti}.pdf"
        if not pdf_path.exists():
            make_pdf(img_paths, pdf_path)
        doc = fitz.open(str(pdf_path))
        for p_idx in range(len(doc)):
            page = doc[p_idx]
            page_img = work / "pages" / f"page_{p_idx+1}.jpg"
            page_img.parent.mkdir(parents=True, exist_ok=True)
            if not page_img.exists():
                pix = page.get_pixmap(matrix=fitz.Matrix(180 / 72.0, 180 / 72.0), alpha=False)
                pix.save(str(page_img), jpg_quality=95)
            cache_json = work / "ocr" / f"page_{p_idx+1}.json"
            pages.append({"tag": tag, "task": ti, "page_index": p_idx, "page_img": page_img,
                          "cache_json": cache_json, "pdf_path": pdf_path, "images": images})
        doc.close()

    print(f"[ocr] pages to process: {len(pages)}", flush=True)
    t0 = time.perf_counter()
    results = {}
    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = {ex.submit(ocr_page_file, p["page_img"], p["cache_json"]): p for p in pages}
        for fu in as_completed(futs):
            p = futs[fu]
            d = fu.result()
            results[(p["tag"], p["task"], p["page_index"])] = d
            print(f"[ocr] {p['tag']} T{p['task']} p{p['page_index']+1}: lines={len(d.get('lines') or [])} "
                  f"sec={d.get('seconds')} err={d.get('error')}", flush=True)
    print(f"[ocr] done in {time.perf_counter()-t0:.1f}s", flush=True)
    return results


class QwenOCRProvider(LocalOCRProvider):
    """OCR provider backed by precomputed Qwen3.5-OCR cache (or live call fallback)."""

    def __init__(self, cache_by_pdf_page):
        self.cache = cache_by_pdf_page  # (pdf_stem, page_index) -> doc

    def is_available(self) -> bool:
        return True

    def extract_text_blocks(self, page_image_path, page_index, pdf_page=None):
        key = None
        if pdf_page is not None:
            try:
                key = (Path(pdf_page.parent.name).stem, page_index)
            except Exception:
                key = None
        doc = self.cache.get(key) if key else None
        if doc is None:
            # fallback: render + live OCR
            tmp = OUT / "work" / f"_live_p{page_index}_{int(time.time()*1000)}.jpg"
            tmp.parent.mkdir(parents=True, exist_ok=True)
            pix = pdf_page.get_pixmap(matrix=fitz.Matrix(180 / 72.0, 180 / 72.0), alpha=False)
            pix.save(str(tmp), jpg_quality=95)
            doc = ocr_page_file(tmp, tmp.with_suffix(".json"))
            try:
                tmp.unlink()
            except Exception:
                pass
        if not doc or doc.get("error"):
            print(f"[ocr] WARN missing/error OCR for {key}: {doc.get('error') if doc else None}", flush=True)
            return []
        blocks = []
        for ln in doc.get("lines") or []:
            b = tuple(ln["bbox_norm"])
            blocks.append(OCRBlock(text=ln["text"], bbox=b, confidence=0.95,
                                   page_index=page_index, source="qwen3.5-ocr"))
        return blocks


class LoggingVLMProvider:
    """Thin wrapper around OpenAILocalVLMProvider to log every VLM verification call."""

    def __init__(self, inner, log_list, lock):
        self.inner = inner
        self.log_list = log_list
        self.lock = lock

    def verify_question_region(self, crop_image_b64, candidate, context=None):
        t0 = time.perf_counter()
        res = self.inner.verify_question_region(crop_image_b64, candidate, context)
        rec = {
            "question_number": candidate.question_number,
            "candidate_bbox": list(candidate.segments[0].bbox) if candidate.segments else None,
            "seconds": round(time.perf_counter() - t0, 3),
            "verification": res.model_dump(),
        }
        with self.lock:
            self.log_list.append(rec)
        return res


def run_task_pipeline(tag, ti, cases, meta, ocr_cache):
    work = OUT / "work" / f"{tag}_t{ti}"
    pdf_path = work / f"{tag}_t{ti}.pdf"
    deekey = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if not deekey:
        raise RuntimeError("DEEPSEEK_API_KEY not set")
    prompts_dir = SRC / "prompts" / "local"
    config = LocalModelConfig(
        endpoint_url="https://api.deepseek.com",
        vlm_model=VLM_MODEL,
        api_key=deekey,
        timeout_seconds=180.0,
        max_retries=2,
        mode="normal",
        layout_backend="native",
        ocr_backend="qwen3.5-ocr",
        confidence_threshold=0.85,
        pad_ratio_x=0.015,
        pad_ratio_y=0.010,
        prompts_dir=prompts_dir,
    )
    vlm_log = []
    lock = threading.Lock()
    inner_vlm = OpenAILocalVLMProvider(config)
    vlm = LoggingVLMProvider(inner_vlm, vlm_log, lock)
    layout = NativeDocLayoutProvider()
    ocr = QwenOCRProvider(ocr_cache)
    service = LocalAnalysisService(config=config, layout_provider=layout, ocr_provider=ocr, vlm_provider=vlm)
    t0 = time.perf_counter()
    questions, page_analyses = service.process_pdf(str(pdf_path))
    elapsed = round(time.perf_counter() - t0, 3)

    # Convert to JSON-friendly records; normalized bbox -> pixel bbox in original image size.
    base = BASE[tag]
    images = meta[(tag, ti)]["images"]
    sizes = []
    for fn in images:
        with Image.open(base / "input" / fn) as im:
            sizes.append(list(im.size))
    out_qs = []
    for q in questions:
        segs = []
        for seg in q.segments:
            p = int(seg.page_index)
            W, H = sizes[p]
            nb = list(seg.normalized_bbox)
            px = [max(0, min(W, int(round(nb[0] * W)))), max(0, min(H, int(round(nb[1] * H)))),
                  max(0, min(W, int(round(nb[2] * W)))), max(0, min(H, int(round(nb[3] * H))))]
            segs.append({"page": p + 1, "page_index": p, "normalized_bbox": nb, "pixel_bbox": px,
                         "size": [W, H]})
        out_qs.append({
            "id": str(q.id),
            "number": str(q.display_number),
            "question_type": str(q.question_type.value if hasattr(q.question_type, "value") else q.question_type),
            "continuation": bool(q.continuation),
            "confidence": q.confidence,
            "review_required": bool(q.review_required),
            "reason_codes": list(q.reason_codes),
            "segments": segs,
        })

    page_stats = []
    for p_idx in sorted(page_analyses.keys()):
        pa = page_analyses[p_idx]
        page_stats.append({
            "page": p_idx + 1,
            "ocr_lines": len(pa.text_blocks),
            "layout_elements": len(pa.layout_elements),
            "markers": len(pa.markers),
            "is_two_column": bool(pa.is_two_column),
            "column_split_x": pa.column_split_x,
            "marker_numbers": [m.number for m in pa.markers],
        })

    res = {
        "tag": tag, "task": ti,
        "images": images,
        "pdf": str(pdf_path),
        "page_count": len(images),
        "sizes": sizes,
        "case_nums": [c[0] for c in cases],
        "questions": out_qs,
        "page_stats": page_stats,
        "vlm_calls": vlm_log,
        "elapsed_seconds": elapsed,
        "components": {
            "ocr": OCR_MODEL + " (replaces PaddleOCR)",
            "vlm": VLM_MODEL + " via OpenAI-compatible /chat/completions (replaces local qwen2.5vl:3b)",
            "layout": type(layout).__name__ + " (PaddleOCR/PP-DocLayout unavailable -> native fallback)",
            "mode": config.mode,
            "confidence_threshold": config.confidence_threshold,
            "ocr_backend_config": config.ocr_backend,
            "layout_backend_config": config.layout_backend,
            "service": "app.experimental.local_recognition.service.LocalAnalysisService (unchanged)",
            "rules": "local_detection modules unchanged",
        },
    }
    (work / "result.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf8")
    print(f"[pipeline] {tag} T{ti}: qs={len(out_qs)} vlm_calls={len(vlm_log)} elapsed={elapsed}s", flush=True)
    return res


def main():
    logging.basicConfig(level=logging.WARNING)
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["ocr", "pipeline", "all"], default="all")
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    meta = load_meta()
    t_all = time.perf_counter()
    if args.stage in ("ocr", "all"):
        stage_prepare(meta)

    if args.stage in ("pipeline", "all"):
        # build cache map from saved OCR docs
        ocr_cache = {}
        for tag, ti, _ in TASKS:
            work = OUT / "work" / f"{tag}_t{ti}"
            pdf_stem = f"{tag}_t{ti}"
            for p_idx in range(len(meta[(tag, ti)]["images"])):
                fp = work / "ocr" / f"page_{p_idx+1}.json"
                if fp.exists():
                    ocr_cache[(pdf_stem, p_idx)] = json.loads(fp.read_text(encoding="utf8"))
        docs = {}
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = {ex.submit(run_task_pipeline, tag, ti, cases, meta, ocr_cache): (tag, ti) for tag, ti, cases in TASKS}
            for fu in as_completed(futs):
                tag, ti = futs[fu]
                try:
                    docs[(tag, ti)] = fu.result()
                except Exception:
                    print(f"[pipeline] ERROR {tag} T{ti}", flush=True)
                    traceback.print_exc()
                    raise

        summary = {
            "experiment": "A1-65_local_qwen_enhanced",
            "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "tasks": [
                {"tag": tag, "task": ti, "pages": docs[(tag, ti)]["page_count"],
                 "questions": len(docs[(tag, ti)]["questions"]),
                 "vlm_calls": len(docs[(tag, ti)]["vlm_calls"]),
                 "elapsed_seconds": docs[(tag, ti)]["elapsed_seconds"]}
                for tag, ti, _ in TASKS
            ],
            "total_elapsed_seconds": round(time.perf_counter() - t_all, 2),
        }
        (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf8")
        print("SUMMARY", json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()