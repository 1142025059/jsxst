"""A1-55: generic filter for page-level pseudo-figure candidate blocks.

Rule candidate generation can merge page-margin strips, long rules and sparse
residual ink into one oversized figure bbox (e.g. T26 B2 covering most of the
page while containing all OCR text lines).  Such a block is not a real figure:
it spans most of the page AND contains many OCR text lines/characters.

Filter criterion (generic, no task/block hardcoding):
  kind == 'figure'
  and bbox_area / page_area >= AREA_RATIO
  and (#text blocks with center inside bbox >= MIN_TEXT_BLOCKS
       or total characters of those text blocks >= MIN_TEXT_CHARS)
"""
import copy
from pathlib import Path

from PIL import Image

AREA_RATIO = 0.35
MIN_TEXT_BLOCKS = 5
MIN_TEXT_CHARS = 200


def filter_blocks_doc(doc, input_dir, images):
    """Return a copy of candidate doc with page-level pseudo-figure blocks removed."""
    blocks = doc.get("blocks", [])
    page_sizes = {}
    for pi, name in enumerate(images, 1):
        with Image.open(Path(input_dir) / name) as im:
            page_sizes[pi] = im.size

    by_page_texts = {}
    for b in blocks:
        if b.get("kind") == "text":
            by_page_texts.setdefault(b.get("page"), []).append(b)

    kept = []
    dropped = []
    for b in blocks:
        drop = False
        if b.get("kind") == "figure":
            W, H = page_sizes.get(b["page"], (1, 1))
            area_ratio = (max(0, b["x1"] - b["x0"]) * max(0, b["y1"] - b["y0"])) / float(max(1, W * H))
            if area_ratio >= AREA_RATIO:
                inside = []
                for t in by_page_texts.get(b["page"], []):
                    cx = (t["x0"] + t["x1"]) / 2.0
                    cy = (t["y0"] + t["y1"]) / 2.0
                    if b["x0"] <= cx <= b["x1"] and b["y0"] <= cy <= b["y1"]:
                        inside.append(t)
                chars = sum(len(t.get("text", "")) for t in inside)
                if len(inside) >= MIN_TEXT_BLOCKS or chars >= MIN_TEXT_CHARS:
                    drop = True
                    dropped.append(dict(id=b["id"], page=b["page"], bbox=[b["x0"], b["y0"], b["x1"], b["y1"]],
                                        area_ratio=round(area_ratio, 3), text_blocks=len(inside), text_chars=chars))
        if drop:
            continue
        kept.append(b)

    out = copy.deepcopy(doc)
    out["blocks"] = kept
    if dropped:
        out.setdefault("filtered_pseudo_figures", []).extend(dropped)
    return out, dropped


def load_filtered_blocks(cands_dir, ti, input_dir, images):
    import json
    path = Path(cands_dir) / f"t{ti}" / "blocks.json"
    doc = json.loads(path.read_text(encoding="utf8"))
    return filter_blocks_doc(doc, input_dir, images)