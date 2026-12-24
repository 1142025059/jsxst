#!/usr/bin/env python3
"""Render individual comparison cards for the remaining strict flags of agent Task1-Task10."""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
REF_DIR = ROOT / "data/A1-36/regression49"
DB_PATH = ROOT / "service/data/jsxst.db"
EVAL = ROOT / "results/service_agent_eval_t1_t10/evaluation.json"
OUT_DIR = ROOT / "results/service_agent_eval_t1_t10/flag_cards"
INK = 170


def font(size: int):
    for p in (r"C:\Windows\Fonts\msyhbd.ttc", r"C:\Windows\Fonts\msyh.ttc",
              r"C:\Windows\Fonts\simhei.ttf", r"C:\Windows\Fonts\arial.ttf"):
        try:
            return ImageFont.truetype(p, size)
        except Exception:
            continue
    return ImageFont.load_default()


def clip_box(b, W, H):
    x0, y0, x1, y1 = [int(round(v)) for v in b]
    return max(0, x0), max(0, y0), min(W, x1), min(H, y1)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ev = json.loads(EVAL.read_text(encoding="utf8"))
    ref_doc = json.loads((REF_DIR / "reference_source.json").read_text(encoding="utf8"))
    refs = {int(t["task"]): t for t in ref_doc["tasks"]}
    tasks_map = json.loads((REF_DIR / "tasks.json").read_text(encoding="utf8"))
    conn = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row

    for f in ev["bad_cases"]:
        tno = int(f["task_no"])
        task_id = int(f["task_id"])
        rid = int(f["run_id"])
        qno = str(f["question_no"])
        page_n = int(f["ref_bbox"][0][0])
        pages = {int(p["page_order"]): dict(p) for p in conn.execute(
            "SELECT * FROM task_pages WHERE task_id=? ORDER BY page_order", (task_id,)
        )}
        page = pages[page_n]
        im = Image.open(ROOT / "service/data" / page["preview_path"]).convert("RGB")
        W, H = im.size
        mask = np.array(im.convert("L")) < INK

        rq = next(q for q in refs[tno]["questions"] if str(q["number"]) == qno)
        W0, H0 = Image.open(REF_DIR / "input" / tasks_map[str(tno)][page_n - 1]).size
        rboxes = []
        for rf in rq["fragments"]:
            if int(rf["page"]) != page_n:
                continue
            b = rf["bbox"]
            rboxes.append([b[0] / W0 * W, b[1] / H0 * H, b[2] / W0 * W, b[3] / H0 * H])

        pq = conn.execute(
            "SELECT fragments_json FROM run_questions WHERE run_id=? AND question_no=? AND question_no IS NOT NULL ORDER BY sort_order, id LIMIT 1",
            (rid, qno),
        ).fetchone()
        # question_no may be stored as text with occurrence; match first occurrence as evaluation does
        rows = conn.execute("SELECT fragments_json FROM run_questions WHERE run_id=? ORDER BY sort_order, id", (rid,)).fetchall()
        pred = None
        for r in rows:
            pass
        # rebuild using evaluation's grouped order: find nth occurrence by question_no
        occ = int(f.get("occurrence") or 0)
        same = [r for r in rows if False]
        all_pred = []
        counts = {}
        for r in rows:
            # parse fragments to get question_no from row? query columns
            pass
        qrows = conn.execute("SELECT question_no, fragments_json FROM run_questions WHERE run_id=? ORDER BY sort_order, id", (rid,)).fetchall()
        counts = {}
        target = None
        for r in qrows:
            n = str(r["question_no"])
            c = counts.get(n, 0)
            counts[n] = c + 1
            if n == qno and c == occ:
                target = r
                break
        pboxes = []
        for pf in json.loads(target["fragments_json"]):
            if int(pf["page"]) != page_n:
                continue
            pboxes.append([float(v) for v in pf["bbox_px"]])

        Rb = np.zeros((H, W), bool)
        Pb = np.zeros((H, W), bool)
        for b in rboxes:
            x0, y0, x1, y1 = clip_box(b, W, H)
            Rb[y0:y1, x0:x1] = True
        for b in pboxes:
            x0, y0, x1, y1 = clip_box(b, W, H)
            Pb[y0:y1, x0:x1] = True
        miss_mask = mask & Rb & ~Pb
        extra_mask = mask & Pb & ~Rb

        arr = np.array(im)
        arr[extra_mask] = [255, 140, 0]
        arr[miss_mask] = [0, 110, 255]
        vis = Image.fromarray(arr)

        allb = rboxes + pboxes
        ux0 = min(b[0] for b in allb)
        uy0 = min(b[1] for b in allb)
        ux1 = max(b[2] for b in allb)
        uy1 = max(b[3] for b in allb)
        pad_x, pad_y = 90, 80
        cx0 = max(0, int(ux0 - pad_x))
        cy0 = max(0, int(uy0 - pad_y))
        cx1 = min(W, int(ux1 + pad_x))
        cy1 = min(H, int(uy1 + pad_y))
        crop = vis.crop((cx0, cy0, cx1, cy1))
        if crop.width < 700:
            scale = 700 / crop.width
            crop = crop.resize((int(crop.width * scale), int(crop.height * scale)), Image.LANCZOS)

        d = ImageDraw.Draw(crop)
        sx = crop.width / max(1, cx1 - cx0)
        sy = crop.height / max(1, cy1 - cy0)
        for b in rboxes:
            bb = [(b[0] - cx0) * sx, (b[1] - cy0) * sy, (b[2] - cx0) * sx, (b[3] - cy0) * sy]
            d.rectangle(bb, outline=(0, 180, 60), width=4)
        for b in pboxes:
            bb = [(b[0] - cx0) * sx, (b[1] - cy0) * sy, (b[2] - cx0) * sx, (b[3] - cy0) * sy]
            d.rectangle(bb, outline=(220, 30, 30), width=4)

        f_title = font(25)
        f_leg = font(19)
        labels = ",".join(f["labels"])
        title = f"Task{tno} Q{qno}  {labels}  miss={f['miss_px']}px  extra={f['extra_px']}px"
        bar_h = 86
        canvas = Image.new("RGB", (max(crop.width, 980), crop.height + bar_h), "white")
        dd = ImageDraw.Draw(canvas)
        dd.text((14, 8), title, fill=(200, 25, 25), font=f_title)
        lx = 14
        for txt, col in [("绿框=参考", (0, 150, 50)), ("红框=预测", (200, 25, 25)),
                         ("蓝像素=漏墨", (0, 110, 255)), ("橙像素=多墨", (255, 140, 0))]:
            dd.text((lx, 46), txt, fill=col, font=f_leg)
            lx += int(dd.textlength(txt, font=f_leg)) + 26
        canvas.paste(crop, (0, bar_h))
        safe = f"task{tno}_q{qno}_{'missing' if f['miss_px'] else 'extra'}.jpg"
        canvas.save(OUT_DIR / safe, quality=93)
        print(safe, canvas.size)


if __name__ == "__main__":
    main()