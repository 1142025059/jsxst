"""Compose multi-fragment crops using absolute page coordinates.

Fragments on the same page are pasted at their true relative offsets on a white canvas
(gaps between fragments stay blank, so page furniture / other content in the gaps is
never pulled in). Different pages are stacked vertically in order.
"""
from PIL import Image


def compose_fragments(page_images, fragments, pad=12):
    """page_images: list of PIL RGB images for pages 1..N; fragments: [{'page','bbox'}]"""
    if not fragments:
        return Image.new("RGB", (10, 10), "white")
    layers = []
    for pi in sorted({f["page"] for f in fragments}):
        fs = [f for f in fragments if f["page"] == pi]
        x0 = min(f["bbox"][0] for f in fs)
        y0 = min(f["bbox"][1] for f in fs)
        x1 = max(f["bbox"][2] for f in fs)
        y1 = max(f["bbox"][3] for f in fs)
        layer = Image.new("RGB", (x1 - x0, y1 - y0), "white")
        for f in fs:
            fx0, fy0, fx1, fy1 = [int(round(v)) for v in f["bbox"]]
            piece = page_images[pi - 1].crop((fx0, fy0, fx1, fy1))
            layer.paste(piece, (fx0 - x0, fy0 - y0))
        layers.append(layer)
    W = max(l.width for l in layers) + 2 * pad
    H = sum(l.height for l in layers) + pad * (len(layers) + 1)
    canvas = Image.new("RGB", (W, H), "white")
    yy = pad
    for l in layers:
        canvas.paste(l, (pad, yy))
        yy += l.height + pad
    return canvas


def fragments_from_boxes(frags):
    return [dict(page=f["page"], bbox=[int(round(v)) for v in f["bbox"]]) for f in frags]
