"""A1-58: compose fragments by absolute page coordinates (user-specified layout).

Rules:
  * Same-page fragments are placed at their original absolute (x, y) positions.
  * Cross-page fragments are shifted vertically: a later page's absolute y is
    previous page's max fragment y + local absolute y.
  * Finally the whole canvas is cropped to the content bbox (so absolute
    relative positions are preserved without huge page margins).
"""
from PIL import Image


def compose_fragments(page_images, fragments, pad=12):
    """page_images: list of PIL RGB images for pages 1..N; fragments: [{'page','bbox'}]."""
    if not fragments:
        return Image.new("RGB", (10, 10), "white")
    by_page = {}
    for f in fragments:
        by_page.setdefault(int(f["page"]), []).append(f)

    placements = []
    offset_y = 0
    for page in sorted(by_page):
        pfs = by_page[page]
        page_max_y = max(int(round(f["bbox"][3])) for f in pfs)
        for f in pfs:
            x0, y0, x1, y1 = [int(round(v)) for v in f["bbox"]]
            gy0 = y0 + offset_y
            gy1 = y1 + offset_y
            placements.append((page, x0, y0, x1, y1, x0, gy0, x1, gy1))
        offset_y += page_max_y

    min_x = min(p[5] for p in placements)
    min_y = min(p[6] for p in placements)
    max_x = max(p[7] for p in placements)
    max_y = max(p[8] for p in placements)
    W = max_x - min_x + 2 * pad
    H = max_y - min_y + 2 * pad
    canvas = Image.new("RGB", (W, H), "white")

    for page, x0, y0, x1, y1, gx0, gy0, gx1, gy1 in placements:
        piece = page_images[page - 1].crop((x0, y0, x1, y1))
        canvas.paste(piece, (gx0 - min_x + pad, gy0 - min_y + pad))
    return canvas


def fragments_from_boxes(frags):
    return [dict(page=f["page"], bbox=[int(round(v)) for v in f["bbox"]]) for f in frags]