"""A1-25: compose multi-fragment crops by stacking pieces directly below each other.

Change vs A1-23 crop_compose:
  A1-23 pasted all fragments of the same page at their true absolute offsets on one union
  layer, so a question split across columns (stem at bottom of col 1, options at top of
  col 2) produced a canvas with a huge blank gap in between (；user report 2026-12-20).
  A1-25 crops each fragment to its own bbox and pastes it right below the previous piece:
      y_next = height_so_far (pads included) + local y of the piece   ("height_y + y")
  Fragments keep the order given (reading order: page asc, column asc, top-down).
"""
from PIL import Image


def compose_fragments(page_images, fragments, pad=12):
    """page_images: list of PIL RGB images for pages 1..N; fragments: [{'page','bbox'}]."""
    if not fragments:
        return Image.new("RGB", (10, 10), "white")
    pieces = []
    for f in fragments:
        fx0, fy0, fx1, fy1 = [int(round(v)) for v in f["bbox"]]
        pieces.append(page_images[f["page"] - 1].crop((fx0, fy0, fx1, fy1)))
    W = max(p.width for p in pieces) + 2 * pad
    H = sum(p.height for p in pieces) + pad * (len(pieces) + 1)
    canvas = Image.new("RGB", (W, H), "white")
    yy = pad
    for p in pieces:
        canvas.paste(p, (pad, yy))
        yy += p.height + pad
    return canvas


def fragments_from_boxes(frags):
    return [dict(page=f["page"], bbox=[int(round(v)) for v in f["bbox"]]) for f in frags]