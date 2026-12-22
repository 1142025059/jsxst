"""A1-64: compose fragments as independent panels stacked in reading order.

Rules:
  * Fragments that overlap horizontally or vertically belong to the same
    visual panel and keep their original absolute relative positions
    (e.g. multi-column fragments that actually form one continuous line,
    text+figure side by side, L-shaped pieces).
  * Fragments on the same page that are disjoint on BOTH axes are independent
    images (e.g. bottom of left column + top of right column); they are ordered
    left-to-right, then top-to-bottom and stacked vertically as separate panels.
  * Panels are stacked vertically with a small gap, left-aligned; outer margin pad.
"""
from PIL import Image


def _overlap(a0, a1, b0, b1):
    return min(a1, b1) - max(a0, b0) > 0


def _merge_panels(frags):
    n = len(frags)
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i, j):
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[rj] = ri

    for i in range(n):
        xi0, yi0, xi1, yi1 = frags[i]["bbox"]
        for j in range(i + 1, n):
            xj0, yj0, xj1, yj1 = frags[j]["bbox"]
            if _overlap(xi0, xi1, xj0, xj1) or _overlap(yi0, yi1, yj0, yj1):
                union(i, j)
    groups = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(frags[i])
    return list(groups.values())


def compose_fragments(page_images, fragments, pad=12, gap=12):
    """page_images: list of PIL RGB images for pages 1..N; fragments: [{'page','bbox'}]."""
    if not fragments:
        return Image.new("RGB", (10, 10), "white")

    frags = [dict(page=int(f["page"]), bbox=[int(round(v)) for v in f["bbox"]]) for f in fragments]
    by_page = {}
    for f in frags:
        by_page.setdefault(f["page"], []).append(f)

    panels = []
    for page in sorted(by_page):
        for group in _merge_panels(by_page[page]):
            px0 = min(f["bbox"][0] for f in group)
            py0 = min(f["bbox"][1] for f in group)
            px1 = max(f["bbox"][2] for f in group)
            py1 = max(f["bbox"][3] for f in group)
            panels.append(dict(page=page, frags=group, x0=px0, y0=py0, x1=px1, y1=py1))
    panels.sort(key=lambda p: (p["page"], p["x0"], p["y0"]))

    placements = []
    cursor_y = 0
    max_x = 0
    for i, p in enumerate(panels):
        if i > 0:
            cursor_y += gap
        w = p["x1"] - p["x0"]
        h = p["y1"] - p["y0"]
        max_x = max(max_x, w)
        for f in p["frags"]:
            x0, y0, x1, y1 = f["bbox"]
            placements.append((p["page"], x0, y0, x1, y1,
                               x0 - p["x0"], cursor_y + (y0 - p["y0"])))
        cursor_y += h

    canvas = Image.new("RGB", (max_x + 2 * pad, cursor_y + 2 * pad), "white")
    for page, x0, y0, x1, y1, px, py in placements:
        piece = page_images[page - 1].crop((x0, y0, x1, y1))
        canvas.paste(piece, (pad + px, pad + py))
    return canvas


def fragments_from_boxes(frags):
    return [dict(page=f["page"], bbox=[int(round(v)) for v in f["bbox"]]) for f in frags]