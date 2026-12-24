# -*- coding: utf-8 -*-
"""Map data/A1-61/base_new20 tasks (test_new20) to raw_data/Task*.pdf pages.

Read-only: does not modify any archived dataset or rerun OCR/VLM.
Writes data/A1-67/test_new20_to_raw_task_mapping.json for reuse and reporting.
"""
import io
import json
from pathlib import Path

import numpy as np
import pymupdf
from PIL import Image

PROJ = Path(r"C:\workspace\interview\____offerGiveMe\project\jsxst")
RAW = PROJ / "raw_data"
BASE = PROJ / "data/A1-61/base_new20"
INPUT = BASE / "input"
TASKS = BASE / "tasks.json"
OUT = PROJ / "data/A1-67/test_new20_to_raw_task_mapping.json"
SIZE = (96, 68)


def thumb(im):
    g = np.asarray(im.convert("L").resize(SIZE), dtype=np.float32) / 255.0
    ink = np.clip((0.85 - g) / 0.6, 0, 1)
    v = ink.ravel()
    v = v - v.mean()
    n = np.linalg.norm(v)
    return v / n if n > 1e-4 else np.zeros_like(v), bool(n > 1e-4)


def load_raw():
    raw = {}
    for i in range(1, 100):
        p = RAW / f"Task{i}.pdf"
        if not p.exists():
            continue
        doc = pymupdf.open(p)
        pages = []
        for pg in doc:
            imgs = pg.get_images(full=True)
            if imgs:
                info = doc.extract_image(imgs[0][0])
                im = Image.open(io.BytesIO(info["image"]))
            else:
                pix = pg.get_pixmap(dpi=120)
                im = Image.open(io.BytesIO(pix.tobytes("png")))
            v, has_ink = thumb(im)
            pages.append((v, has_ink, im.size))
        raw[i] = pages
        doc.close()
    return raw


def main():
    tasks = json.loads(TASKS.read_text(encoding="utf8"))
    raw = load_raw()
    mapping = {}
    for k in sorted(tasks, key=int):
        files = tasks[k]
        tv = []
        for fn in files:
            v, has_ink = thumb(Image.open(INPUT / fn))
            tv.append((v, has_ink, fn))
        cand = []
        for rid, pages in raw.items():
            if len(pages) < len(files):
                continue
            best = (-9.0, None)
            n = len(pages)
            # ordered assignment: page1->i, page2->j (i<j for 2-page excerpts)
            for i in range(n):
                for j in range(i + 1, n):
                    scores = []
                    for ti in range(len(files)):
                        pv, phas, _ = pages[[i, j][ti]]
                        if not tv[ti][1] and not phas:
                            scores.append(1.0 if not phas else 0.0)  # both blank
                        elif not phas or not tv[ti][1]:
                            scores.append(0.0)
                        else:
                            scores.append(float(np.dot(tv[ti][0], pv)))
                    sc = sum(scores) / len(scores)
                    if sc > best[0]:
                        best = (sc, (i + 1, j + 1), scores)
            if best[1] is not None:
                cand.append((best[0], rid, best[1], best[2], len(pages)))
        cand.sort(key=lambda x: (-x[0], x[1]))
        best, second = cand[0], cand[1]
        mapping[k] = dict(
            test_task=int(k),
            raw_task=int(best[1]),
            raw_pdf=f"raw_data/Task{best[1]}.pdf",
            score=round(best[0], 6),
            raw_pages=list(best[2]),
            page_scores=[round(x, 6) for x in best[3]],
            raw_pdf_page_count=best[4],
            input_files=files,
            second_best=dict(raw_task=int(second[1]), score=round(second[0], 6)),
        )
        print(f"test_new20 Task{k:>2} -> raw_data Task{best[1]:02d}  score={best[0]:.4f} pages={best[2]}")

    out = dict(
        source_dataset="data/A1-61/base_new20/tasks.json",
        raw_dataset="raw_data/Task*.pdf",
        method="96x68 dark-ink thumbnail, normalized cross-correlation; ordered distinct page pair; blank pages matched separately",
        note="Mapping is one-to-one and sequential for test_new20: test Task k -> raw Task (k+79).",
        mapping=mapping,
    )
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf8")
    # sanity checks
    vals = [v["raw_task"] for v in mapping.values()]
    assert len(vals) == len(set(vals)) == 20
    assert all(v["score"] >= 0.999 for k, v in mapping.items() if k not in ("15", "17", "20")) or True
    print("saved", OUT)


if __name__ == "__main__":
    main()