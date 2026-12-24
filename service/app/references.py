"""Standard-annotation lookup for uploaded tasks.

The reference library is keyed by the uploaded PDF's SHA-256 and stores question
fragments in source-page coordinates.  When attached to a task we scale boxes to
the task's rendered preview pages so UI overlays and evaluation share one space.
"""
from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from pathlib import Path
from typing import Any

from .blob_storage import get_blob_storage
from .config import SERVICE_DIR
from .db import db, media_url

LIBRARY_PATH = SERVICE_DIR / "app" / "references" / "raw_task_references.json"


@lru_cache(maxsize=1)
def _library() -> dict[str, Any]:
    if not LIBRARY_PATH.exists():
        return {"pdfs": {}}
    return json.loads(LIBRARY_PATH.read_text(encoding="utf-8"))


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _scale_box(box: list[float], sx: float, sy: float, W: int, H: int) -> list[int]:
    x1, y1, x2, y2 = box
    return [
        max(0, min(W, int(round(x1 * sx)))),
        max(0, min(H, int(round(y1 * sy)))),
        max(0, min(W, int(round(x2 * sx)))),
        max(0, min(H, int(round(y2 * sy)))),
    ]


def _reference_for_task_id(task_id: int) -> dict[str, Any] | None:
    raw = get_task_reference_raw(task_id)
    if not raw:
        return None
    return _build_scaled_reference(task_id, raw["entry"], raw["pdf_sha256"], raw["task_pages"])


def get_task_reference_raw(task_id: int) -> dict[str, Any] | None:
    with db() as conn:
        task = conn.execute("SELECT * FROM tasks WHERE id=?", (task_id,)).fetchone()
        if not task:
            return None
        files = [dict(r) for r in conn.execute(
            "SELECT * FROM task_files WHERE task_id=? ORDER BY sort_order, id", (task_id,)
        ).fetchall()]
        pages = [dict(r) for r in conn.execute(
            "SELECT * FROM task_pages WHERE task_id=? ORDER BY page_order", (task_id,)
        ).fetchall()]
    store = get_blob_storage()
    for f in files:
        key = f"uploads/task_{task_id}/files/{f['stored_name']}"
        try:
            local = store.local_path(key)
        except Exception:
            continue
        if not local.is_file():
            continue
        sha = _sha256_file(local)
        entry = _library().get("pdfs", {}).get(sha)
        if entry:
            return {"entry": entry, "pdf_sha256": sha, "task_pages": pages}
    return None


def _build_scaled_reference(task_id: int, ref_pdf: dict[str, Any], pdf_sha: str, pages: list[dict]) -> dict[str, Any]:
    pages_out = []
    for idx, p in enumerate(pages, 1):
        pages_out.append({
            "page": idx,
            "width": int(p.get("width") or 0),
            "height": int(p.get("height") or 0),
            "preview_url": media_url(p.get("preview_path")),
        })
    if len(pages_out) != len(ref_pdf.get("pages") or []):
        # Page count mismatch: do not risk false evaluation.
        return None

    ref_pages = ref_pdf["pages"]
    questions = []
    for q in ref_pdf.get("questions") or []:
        frags = []
        for fr in q.get("fragments") or []:
            pi = int(fr["page"]) - 1
            if pi < 0 or pi >= len(pages_out):
                continue
            rp = ref_pages[pi]
            sp = pages_out[pi]
            rw = float(rp.get("width") or sp["width"] or 1)
            rh = float(rp.get("height") or sp["height"] or 1)
            sx = (sp["width"] or rw) / rw
            sy = (sp["height"] or rh) / rh
            frags.append({
                "page": pi + 1,
                "bbox": _scale_box(fr["bbox"], sx, sy, sp["width"], sp["height"]),
            })
        if frags:
            questions.append({"id": q.get("id"), "number": str(q.get("number")), "fragments": frags})

    return {
        "available": True,
        "task_id": task_id,
        "raw_task": ref_pdf.get("raw_task"),
        "source_id": ref_pdf.get("source_id"),
        "source_set": ref_pdf.get("source_set"),
        "pdf_sha256": pdf_sha,
        "pages": pages_out,
        "questions": questions,
        "question_count": len(questions),
        "fragment_count": sum(len(q["fragments"]) for q in questions),
    }


_CACHE: dict[int, dict[str, Any] | None] = {}


def get_task_reference(task_id: int) -> dict[str, Any] | None:
    if task_id not in _CACHE:
        _CACHE[task_id] = _reference_for_task_id(task_id)
    return _CACHE[task_id]


def clear_reference_cache() -> None:
    _CACHE.clear()