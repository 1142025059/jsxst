"""A1-65 strict reproduction of ExamSplit 1:1 pipeline for the 6 Tasks / 7 historical bad cases.

Strict path:
  - Build image-only PDFs from each Task's original page JPGs (page rect at 180 dpi scale).
  - Use ExamSplit's real PDFReader + PDFRenderer (via AIMarkerDetector) at dpi=180.
  - Use ExamSplit's real OpenAICompatProvider with default payload (NO thinking override).
  - Use ExamSplit's real HybridMarkerDetector -> BoundaryResolver -> CrossPageResolver -> ConsistencyChecker.
Only GUI/KeyStorage/DB are bypassed; API profile is deepseek-flash with our key.
"""
import argparse
import io
import json
import os
import sys
import threading
import time
import types
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import pymupdf
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
PROJ = HERE.parents[1]
SRC = HERE / "examsplit_src"
sys.path.insert(0, str(SRC))

# Stub PySide6 Qt modules: ExamSplit's PDF/crop rendering core does not need Qt at runtime
# for image export, but app.pdf.__init__ imports renderer which imports QtGui for type defs.
_qt = types.ModuleType("PySide6"); _qt.__path__ = []
_qtgui = types.ModuleType("PySide6.QtGui")
class _QImage: pass
class _QPixmap: pass
_qtgui.QImage = _QImage; _qtgui.QPixmap = _QPixmap
_qtcore = types.ModuleType("PySide6.QtCore")
class _QThread: pass
def _Signal(*args, **kwargs):
    return None
_qtcore.QThread = _QThread; _qtcore.Signal = _Signal
sys.modules["PySide6"] = _qt
sys.modules["PySide6.QtGui"] = _qtgui
sys.modules["PySide6.QtCore"] = _qtcore

from app.ai.openai_compat_provider import OpenAICompatProvider  # noqa: E402
from app.detection.marker_detector import AIMarkerDetector, HybridMarkerDetector  # noqa: E402
from app.detection.boundary_resolver import BoundaryResolver  # noqa: E402
from app.detection.cross_page_resolver import CrossPageResolver  # noqa: E402
from app.detection.consistency import ConsistencyChecker  # noqa: E402
from app.pdf.reader import PDFReader  # noqa: E402
from app.pdf.coordinate import normalized_to_pdf_rect  # noqa: E402
from app.models.ai_result import VisionAnalysisRequest  # noqa: E402
from app.pdf.renderer import PDFRenderer  # noqa: E402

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
OUT = PROJ / "data/A1-65/strict_7cases"


def make_pdf(images, out_pdf: Path):
    """Build image-only PDF with page rect chosen so 180-dpi render equals source pixels."""
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open()
    for fp in images:
        with Image.open(fp) as im:
            W, H = im.size
        wpt = W * 72.0 / 180.0
        hpt = H * 72.0 / 180.0
        page = doc.new_page(width=wpt, height=hpt)
        page.insert_image(pymupdf.Rect(0, 0, wpt, hpt), filename=str(fp), keep_proportion=False)
    doc.save(str(out_pdf))
    doc.close()
    return out_pdf


def run_one_task(tag, ti, case_nums, pred_task_meta, workers_lock=None):
    base = BASE[tag]
    images = pred_task_meta["images"]
    img_paths = [base / "input" / fn for fn in images]
    orig_sizes = []
    for fp in img_paths:
        with Image.open(fp) as im:
            orig_sizes.append(im.size)
    work = OUT / "work" / f"{tag}_t{ti}"
    work.mkdir(parents=True, exist_ok=True)
    pdf_path = make_pdf(img_paths, work / f"{tag}_t{ti}.pdf")

    key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if not key:
        raise RuntimeError("DEEPSEEK_API_KEY not set")
    provider = OpenAICompatProvider(
        provider_id="deepseek",
        base_url="https://api.deepseek.com",
        api_key=key,
        model_name="deepseek-flash",
        timeout=180.0,
        proxy="",
    )
    # Record raw provider responses through a thin wrapper (does not change payload/result).
    raw_dir = work / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    orig_analyze = provider.analyze_pages
    def logged_analyze(req):
        t0 = time.perf_counter()
        res = orig_analyze(req)
        sec = round(time.perf_counter() - t0, 3)
        rec = {
            "page_indices": req.page_indices,
            "image_paths": req.image_paths,
            "seconds": sec,
            "n_questions": len(res.questions),
            "raw_response": res.raw_response,
            "document": res.document.model_dump(),
        }
        (raw_dir / f"page_{req.page_indices[0]}.json").write_text(
            json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf8"
        )
        return res
    provider.analyze_pages = logged_analyze

    reader = PDFReader(pdf_path)
    ai_detector = AIMarkerDetector(provider, cache_dir=work / "cache")
    hybrid_detector = HybridMarkerDetector(reader, ai_detector=ai_detector)
    boundary = BoundaryResolver()
    cross = CrossPageResolver()
    checker = ConsistencyChecker()

    page_questions_map = {}
    page_sizes = {}
    page_infos = []
    page_count = reader.page_count
    for p_idx in range(page_count):
        page_info = reader.get_page_info(p_idx)
        page_infos.append({
            "page": p_idx + 1,
            "width": page_info.width,
            "height": page_info.height,
            "page_type": str(page_info.page_type),
        })
        markers = hybrid_detector.detect_page(p_idx, context_hints=None)
        # Render at 180 dpi reproduces the source image pixel grid exactly; use that pixel size.
        cache_img = work / "cache" / f"page_{p_idx}_{reader.file_hash[:8]}.png"
        if cache_img.exists():
            with Image.open(cache_img) as im:
                page_sizes[p_idx] = im.size
        else:
            page_sizes[p_idx] = orig_sizes[p_idx]
        text_blocks = None
        if page_info.page_type.name != "IMAGE_PDF":
            try:
                page = reader.get_page(p_idx)
                text_blocks = page.get_text("blocks")
            except Exception:
                text_blocks = None
        page_qs = boundary.resolve_page_questions(
            markers,
            page_index=p_idx,
            page_width=page_info.width,
            page_height=page_info.height,
            text_blocks=text_blocks,
        )
        for q in page_qs:
            q.project_id = reader.file_hash[:16]
            q.source_pdf_path = str(pdf_path)
            q.source_paper_title = pdf_path.stem
            q.original_display_number = q.display_number
            for seg in q.segments:
                p_rect = normalized_to_pdf_rect(
                    (0.0, 0.0, page_info.width, page_info.height),
                    seg.normalized_bbox,
                )
                seg.pdf_bbox = (p_rect.x0, p_rect.y0, p_rect.x1, p_rect.y1)
        page_questions_map[p_idx] = page_qs

    all_qs = cross.resolve(page_questions_map, page_count)
    all_qs = checker.check(all_qs)

    out_qs = []
    for qi, q in enumerate(all_qs, 1):
        segs = []
        for seg in q.segments:
            p_idx = int(seg.page_index)
            if p_idx not in page_sizes:
                continue
            W, H = page_sizes[p_idx]
            nb = list(seg.normalized_bbox)
            px = [
                max(0, min(W, int(round(nb[0] * W)))),
                max(0, min(H, int(round(nb[1] * H)))),
                max(0, min(W, int(round(nb[2] * W)))),
                max(0, min(H, int(round(nb[3] * H)))),
            ]
            segs.append({
                "page": p_idx + 1,
                "page_index": p_idx,
                "normalized_bbox": nb,
                "pixel_bbox": px,
                "size": [W, H],
            })
        out_qs.append({
            "id": qi,
            "number": str(q.display_number),
            "question_type": str(q.question_type.value if hasattr(q.question_type, "value") else q.question_type or ""),
            "continuation": bool(q.continuation),
            "confidence": q.confidence,
            "review_required": bool(q.review_required),
            "reason_codes": list(q.reason_codes),
            "segments": segs,
        })

    res_doc = {
        "tag": tag,
        "task": ti,
        "images": images,
        "pdf": str(pdf_path),
        "page_count": page_count,
        "page_infos": page_infos,
        "page_sizes": {str(k + 1): list(v) for k, v in page_sizes.items()},
        "questions": out_qs,
        "provider": {
            "provider_id": "deepseek",
            "model": "deepseek-flash",
            "base_url": "https://api.deepseek.com",
            "thinking": "not set (ExamSplit default provider payload)",
            "pdf_render_dpi": 180,
        },
        "case_nums": [c[0] for c in case_nums],
    }
    (work / "result.json").write_text(json.dumps(res_doc, ensure_ascii=False, indent=2), encoding="utf8")
    print(f"[strict] {tag} T{ti}: pages={page_count} questions={len(out_qs)} cases={[c[1] for c in case_nums]}", flush=True)
    return res_doc


def crop_case(res_doc, num, label, out_dir: Path):
    base = BASE[res_doc["tag"]]
    matches = [q for q in res_doc["questions"] if str(q["number"]) == str(num)]
    if not matches:
        return {"label": label, "number": num, "found": False}
    # Use the first occurrence; in case of duplicate continuation, select the one with primary (non-continuation) flag.
    q = next((x for x in matches if not x.get("continuation")), matches[0])
    segs = q.get("segments") or []
    crops = []
    for seg in segs:
        page = int(seg["page"])
        bbox = seg.get("pixel_bbox") or [int(round(v * dim)) for v, dim in zip(seg["normalized_bbox"], [seg["size"][0], seg["size"][1], seg["size"][0], seg["size"][1]])]
        src = base / "input" / res_doc["images"][page - 1]
        im = Image.open(src).convert("RGB")
        W, H = im.size
        b = [max(0, min(W, bbox[0])), max(0, min(H, bbox[1])), max(0, min(W, bbox[2])), max(0, min(H, bbox[3]))]
        crops.append(im.crop(tuple(b)))
    # compose multi-segment vertically with 8px gap
    if len(crops) == 1:
        body = crops[0]
    else:
        gap = 8
        maxw = max(c.width for c in crops)
        totalh = sum(c.height for c in crops) + gap * (len(crops) - 1)
        body = Image.new("RGB", (maxw, totalh), (255, 255, 255))
        y = 0
        for c in crops:
            body.paste(c, (0, y)); y += c.height + gap
    try:
        font = ImageFont.truetype("C:/Windows/Fonts/msyhbd.ttc", 26)
    except Exception:
        font = ImageFont.load_default()
    hdr = 54
    canvas = Image.new("RGB", (body.width, body.height + hdr), (250, 251, 253))
    dr = ImageDraw.Draw(canvas)
    dr.line([0, hdr - 1, body.width - 1, hdr - 1], fill=(210, 216, 226), width=2)
    dr.text((14, 11), f"{label}  ·  ExamSplit 严格复现裁图", fill=(20, 33, 55), font=font)
    canvas.paste(body, (0, hdr))
    fp = out_dir / f"{label}.png"
    canvas.save(fp)
    return {
        "label": label,
        "number": str(num),
        "found": True,
        "matches": len(matches),
        "chosen_id": q["id"],
        "segments": segs,
        "crop_file": str(fp),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()
    out = OUT
    out.mkdir(parents=True, exist_ok=True)

    # Load image lists from the same A1-64 task manifest.
    meta = {}
    for tag, ti, cases in TASKS:
        pred = json.loads((PROJ / "data/A1-64" / tag / "clean/predictions.json").read_text(encoding="utf8"))
        t = next(x for x in pred["tasks"] if int(x["task"]) == ti)
        meta[(tag, ti)] = t

    t_all = time.perf_counter()
    docs = {}
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(run_one_task, tag, ti, cases, meta[(tag, ti)]): (tag, ti) for tag, ti, cases in TASKS}
        for fu in as_completed(futs):
            tag, ti = futs[fu]
            docs[(tag, ti)] = fu.result()
            print(f"[strict] done {tag} T{ti} elapsed={time.perf_counter()-t_all:.0f}s", flush=True)

    crop_dir = out / "crops"
    crop_dir.mkdir(parents=True, exist_ok=True)
    case_report = []
    for tag, ti, cases in TASKS:
        doc = docs[(tag, ti)]
        for num, label in cases:
            rec = crop_case(doc, num, label, crop_dir)
            rec.update({"tag": tag, "task": ti})
            case_report.append(rec)
            print("[strict] crop", json.dumps(rec, ensure_ascii=False)[:500], flush=True)

    summary = {
        "experiment": "A1-65_strict",
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "description": "ExamSplit 1:1 core path: image PDF -> PDFReader/180dpi PDFRenderer -> real OpenAICompatProvider (no thinking override) -> HybridMarkerDetector -> BoundaryResolver -> CrossPageResolver -> ConsistencyChecker",
        "tasks": [
            {"tag": tag, "task": ti, "images": docs[(tag, ti)]["images"],
             "pages": docs[(tag, ti)]["page_count"], "questions": len(docs[(tag, ti)]["questions"])}
            for tag, ti, _ in TASKS
        ],
        "cases": case_report,
        "elapsed_seconds": round(time.perf_counter() - t_all, 2),
    }
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf8")
    print("SUMMARY", json.dumps(summary, ensure_ascii=False, indent=2)[:3000], flush=True)


if __name__ == "__main__":
    main()