"""File upload, PDF/image page rendering, ordering, and crop helpers."""
from __future__ import annotations

import re
import shutil
from pathlib import Path

import fitz  # PyMuPDF
from PIL import Image, ImageOps

from .blob_storage import get_blob_storage
from .config import DATA_DIR, UPLOAD_DIR
from .db import dumps, loads, now_iso

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
PDF_EXTENSIONS = {".pdf"}
ALLOWED_EXTENSIONS = IMAGE_EXTENSIONS | PDF_EXTENSIONS
MAX_PREVIEW_WIDTH = 1600


def safe_filename(name: str) -> str:
    name = Path(name or "file").name
    name = re.sub(r"[^0-9A-Za-z\u4e00-\u9fff._-]+", "_", name)
    return name[:120] or "file"


def media_url(relative_path: str | None) -> str | None:
    if not relative_path:
        return None
    return get_blob_storage().public_url(relative_path)


def _rgb_image(im: Image.Image) -> Image.Image:
    if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
        rgba = im.convert("RGBA")
        bg = Image.new("RGB", rgba.size, (255, 255, 255))
        bg.paste(rgba, mask=rgba.split()[-1])
        return bg
    return im.convert("RGB")


def _shrink_preview(im: Image.Image, max_width: int = MAX_PREVIEW_WIDTH) -> Image.Image:
    if im.width > max_width:
        h = max(1, round(im.height * max_width / im.width))
        return im.resize((max_width, h), Image.Resampling.LANCZOS)
    return im


def _image_to_preview(src: Path, dst: Path) -> tuple[int, int]:
    with Image.open(src) as raw:
        im = _rgb_image(ImageOps.exif_transpose(raw))
        im = _shrink_preview(im)
        dst.parent.mkdir(parents=True, exist_ok=True)
        im.save(dst, "JPEG", quality=88, optimize=True)
        return im.width, im.height


def _pdf_to_previews(src: Path, page_dest_dir: Path, start_index: int) -> list[dict]:
    page_dest_dir.mkdir(parents=True, exist_ok=True)
    out: list[dict] = []
    doc = fitz.open(str(src))
    try:
        for local_idx, page in enumerate(doc, 1):
            # render to approximately 1600 px wide (but cap zoom to avoid huge memory)
            zoom = min(2.0, MAX_PREVIEW_WIDTH / max(1.0, page.rect.width))
            pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False)
            im = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
            im = _shrink_preview(im)
            dst = page_dest_dir / f"file{start_index:03d}_p{local_idx:03d}.jpg"
            im.save(dst, "JPEG", quality=88, optimize=True)
            out.append({
                "file_page_index": local_idx,
                "preview_name": dst.name,
                "width": im.width,
                "height": im.height,
            })
    finally:
        doc.close()
    return out


def ingest_uploaded_file(task_id: int, filename: str, content: bytes, mime_type: str | None, sort_order: int) -> dict:
    """Save one uploaded file and create page previews (images or PDF)."""
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise ValueError(f"不支持的文件类型: {filename}（仅支持图片和 PDF）")
    if len(content) == 0:
        raise ValueError(f"空文件: {filename}")

    storage = get_blob_storage()
    task_key_prefix = f"uploads/task_{task_id}"
    files_key_prefix = f"{task_key_prefix}/files"
    pages_key_prefix = f"{task_key_prefix}/pages"
    files_dir = storage.local_path(files_key_prefix)
    pages_dir = storage.local_path(pages_key_prefix)
    files_dir.mkdir(parents=True, exist_ok=True)
    pages_dir.mkdir(parents=True, exist_ok=True)

    safe = safe_filename(filename)
    stored_name = f"f{sort_order:03d}_{safe}"
    stored_key = f"{files_key_prefix}/{stored_name}"
    storage.save_bytes(stored_key, content)
    stored_path = storage.local_path(stored_key)

    kind = "pdf" if ext in PDF_EXTENSIONS else "image"
    pages: list[dict] = []
    if kind == "pdf":
        pages = _pdf_to_previews(stored_path, pages_dir, sort_order)
    else:
        dst = pages_dir / f"file{sort_order:03d}_p001.jpg"
        w, h = _image_to_preview(stored_path, dst)
        pages.append({
            "file_page_index": 1,
            "preview_name": dst.name,
            "width": w,
            "height": h,
        })
    for p in pages:
        p["preview_path"] = f"{pages_key_prefix}/{p.pop('preview_name')}"

    return {
        "filename": safe,
        "stored_name": stored_name,
        "stored_path": stored_key,
        "mime_type": mime_type or "",
        "size_bytes": len(content),
        "sort_order": sort_order,
        "kind": kind,
        "page_count": len(pages),
        "pages": pages,
    }


def refresh_page_order(conn, task_id: int) -> None:
    """Re-number global page_order and file page_start/page_end from current file sort_order."""
    files = conn.execute(
        "SELECT id FROM task_files WHERE task_id=? ORDER BY sort_order, id", (task_id,)
    ).fetchall()
    global_order = 0
    for f in files:
        fid = f["id"]
        pages = conn.execute(
            "SELECT id FROM task_pages WHERE task_id=? AND file_id=? ORDER BY file_page_index, id",
            (task_id, fid),
        ).fetchall()
        start = global_order + 1
        for p in pages:
            global_order += 1
            conn.execute("UPDATE task_pages SET page_order=? WHERE id=?", (global_order, p["id"]))
        end = global_order if pages else start - 1
        conn.execute(
            "UPDATE task_files SET page_count=?, page_start=?, page_end=? WHERE id=?",
            (len(pages), start if pages else None, end if pages else None, fid),
        )


def crop_image_from_pages(page_previews: dict[int, Path], fragments: list[dict], out_path: Path, pad: int = 6) -> None:
    """Crop one question: stack its fragments vertically with a small white gap (no box modification)."""
    parts: list[Image.Image] = []
    for frag in fragments:
        page = int(frag.get("page") or 1)
        src = page_previews.get(page)
        if not src or not src.exists():
            continue
        box_norm = frag.get("bbox_norm")
        if not box_norm or len(box_norm) != 4:
            continue
        im = Image.open(src).convert("RGB")
        W, H = im.size
        x0, y0, x1, y1 = box_norm
        x0 = max(0, min(1, float(x0)))
        y0 = max(0, min(1, float(y0)))
        x1 = max(0, min(1, float(x1)))
        y1 = max(0, min(1, float(y1)))
        px0 = max(0, int(round(x0 * W)) - pad)
        py0 = max(0, int(round(y0 * H)) - pad)
        px1 = min(W, int(round(x1 * W)) + pad)
        py1 = min(H, int(round(y1 * H)) + pad)
        if px1 <= px0 or py1 <= py0:
            continue
        part = im.crop((px0, py0, px1, py1))
        # Strict block masking: if this fragment was built from several selected
        # blocks, keep only pixels inside those selected block rects; everything
        # else inside the expanded/merged bbox stays white.
        mask_rects = frag.get("mask_rects") or []
        if not mask_rects and frag.get("mask_rects_norm"):
            mask_rects = [
                [r[0] * W, r[1] * H, r[2] * W, r[3] * H]
                for r in frag.get("mask_rects_norm") or []
                if isinstance(r, (list, tuple)) and len(r) == 4
            ]
        if mask_rects:
            masked = Image.new("RGB", part.size, "white")
            for r in mask_rects:
                try:
                    rx0, ry0, rx1, ry1 = [int(round(float(v))) for v in r]
                except Exception:
                    continue
                ix0, iy0 = max(px0, rx0), max(py0, ry0)
                ix1, iy1 = min(px1, rx1), min(py1, ry1)
                if ix1 <= ix0 or iy1 <= iy0:
                    continue
                masked.paste(im.crop((ix0, iy0, ix1, iy1)), (ix0 - px0, iy0 - py0))
            part = masked
        parts.append(part)
    if not parts:
        return
    width = max(p.width for p in parts) + 20
    height = sum(p.height + 12 for p in parts) + 8
    canvas = Image.new("RGB", (width, height), "white")
    y = 10
    for part in parts:
        canvas.paste(part, (10, y))
        y += part.height + 12
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.suffix.lower() in (".jpg", ".jpeg"):
        # High quality + 4:4:4 chroma avoids shifting anti-aliased ink edges,
        # keeping delivered crops pixel-aligned for strict evaluation.
        canvas.save(out_path, "JPEG", quality=100, subsampling=0)
    else:
        canvas.save(out_path)


def get_page_previews(conn, task_id: int) -> list[dict]:
    rows = conn.execute(
        "SELECT * FROM task_pages WHERE task_id=? ORDER BY page_order", (task_id,)
    ).fetchall()
    return [dict(r) for r in rows]