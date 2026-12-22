"""A1-17: build candidate blocks using qwen3.5-ocr lines (9 Task V1, 27 pages) instead of RapidOCR rows.

Same A1-11 candidate logic (line merge + residual figure regions + annotation),
swapping only the OCR line source. Candidate generation uses image + Qwen OCR
outputs only; no reference labels.
"""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
PROJ = HERE.parents[1]
INPUT = PROJ / "data/A1-17/input"
OUTBASE = PROJ / "data/A1-17"
TASKS = {
    1: ["t1-page1.jpg", "t1-page2.jpg", "t1-page3.jpg", "t1-page4.jpg"],
    2: ["t2-page1.jpg", "t2-page2.jpg", "t2-page3.jpg", "t2-page4.jpg"],
    3: ["t3-page1.jpg", "t3-page2.jpg", "t3-page3.jpg"],
    4: ["t4-page1.jpg", "t4-page2.jpg"],
    5: ["t5-page1.jpg", "t5-page2.jpg"],
    6: ["t6-page1.jpg", "t6-page2.jpg", "t6-page3.jpg", "t6-page4.jpg"],
    7: ["t7-page1.jpg", "t7-page2.jpg", "t7-page3.jpg", "t7-page4.jpg"],
    8: ["t8-page1.jpg", "t8-page2.jpg"],
    9: ["t9-page1.jpg", "t9-page2.jpg"],
}


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", default="qwen3.5-ocr")
    ap.add_argument("--tag", default="candidates")
    args = ap.parse_args()
    bc = load_module(PROJ / "scripts/A1-11/build_candidates.py", "bc_a11")
    v6 = load_module(PROJ / "scripts/A1-06/split_images_v6.py", "v6_a13")
    v6.CACHE = PROJ / "data/A1-05/ocr_cache"
    ocr_dir = OUTBASE / "ocr_qwen35"
    out_root = OUTBASE / args.tag
    out_root.mkdir(parents=True, exist_ok=True)
    overview = []
    for ti, imgs in TASKS.items():
        tdir = out_root / f"t{ti}"; tdir.mkdir(parents=True, exist_ok=True)
        blocks = []
        for pi, name in enumerate(imgs, 1):
            im = Image.open(INPUT / name).convert("RGB")
            ocr_doc = json.loads((ocr_dir / f"t{ti}_p{pi}_loc.json").read_text(encoding="utf8"))
            qlines = []
            for ln in ocr_doc["lines"]:
                x0, y0, x1, y1 = ln["bbox_px"]
                if x1 - x0 < 2 or y1 - y0 < 2:
                    continue
                qlines.append(dict(x0=x0, y0=y0, x1=x1, y1=y1, text=ln["text"]))
            layout_cols = [(l, r, mask, rows) for l, r, mask, rows in v6.layout(im, page=pi)]
            col_bounds = [(l, r) for l, r, _, _ in layout_cols]
            page_blocks = []
            for ci, (l, r, mask, _rows) in enumerate(layout_cols, 1):
                cw = max(1, r - l)
                rows = []
                for q in qlines:
                    # assign by maximum horizontal overlap with the column
                    ov = max(0.0, min(q["x1"], r) - max(q["x0"], l))
                    if ov < 0.5 * max(1.0, min(q["x0"] - l + q["x1"] - l, 2 * cw) / 2.0 if False else (q["x1"] - q["x0"])):
                        continue
                    if ov < 0.5 * (q["x1"] - q["x0"]):
                        continue
                    bx0, bx1 = max(l, q["x0"]), min(r, q["x1"])
                    by0, by1 = max(0, q["y0"]), min(im.height, q["y1"])
                    if bx1 - bx0 < 2 or by1 - by0 < 2:
                        continue
                    box = [[bx0 - l, by0], [bx1 - l, by0], [bx1 - l, by1], [bx0 - l, by1]]
                    rows.append((box, q["text"], 1.0))
                font = v6.font_size(rows) or 28
                page_blocks += bc.build_page(im, l, r, mask, rows, font, pi, ci)
            page_blocks.sort(key=lambda b: (b["column"], b["y0"], b["x0"]))
            for b in page_blocks:
                b["id"] = f"B{len(blocks) + 1}"
                blocks.append(b)
        for pi, name in enumerate(imgs, 1):
            im = Image.open(INPUT / name).convert("RGB")
            bc.annotate(im, [b for b in blocks if b["page"] == pi], tdir / f"page{pi}_annot.jpg")
        doc = dict(task=ti, images=list(imgs), blocks=blocks, source_engine=args.engine)
        (tdir / "blocks.json").write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf8")
        n_text = sum(b["kind"] == "text" for b in blocks)
        n_fig = len(blocks) - n_text
        print(f"T{ti}: blocks={len(blocks)} (text={n_text}, figure={n_fig})", flush=True)
        overview.append(dict(task=ti, pages=len(imgs), blocks=len(blocks), text=n_text, figure=n_fig))
    (out_root / "overview.json").write_text(json.dumps(overview, ensure_ascii=False, indent=2), encoding="utf8")
    print("saved", out_root)


if __name__ == "__main__":
    main()
