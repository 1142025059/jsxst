#!/usr/bin/env python3
"""Evaluate existing service agent_vision runs for Task1-Task10 against regression49 references.

Read-only on service/data/jsxst.db. Selects the latest successful agent_vision run
per task, scales reference bboxes to the service page preview coordinate space,
and computes strict ink misses/extras plus crop/multi-fragment checks.
Also renders evidence images under results/service_agent_eval_t1_t10/.
"""
from __future__ import annotations

import json
import sqlite3
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
REF_DIR = ROOT / "data/A1-36/regression49"
DB_PATH = ROOT / "service/data/jsxst.db"
OUT_DIR = ROOT / "results/service_agent_eval_t1_t10"
INK = 170
TOL = 30


def font(size: int):
    for p in (r"C:\Windows\Fonts\msyhbd.ttc", r"C:\Windows\Fonts\msyh.ttc",
              r"C:\Windows\Fonts\simhei.ttf", r"C:\Windows\Fonts\arial.ttf"):
        try:
            return ImageFont.truetype(p, size)
        except Exception:
            continue
    return ImageFont.load_default()


def grouped(items, key):
    out, counts = {}, defaultdict(int)
    for q in items:
        n = str(q[key])
        out[(n, counts[n])] = q
        counts[n] += 1
    return out


def clip_box(b, W, H):
    x0, y0, x1, y1 = [int(round(v)) for v in b]
    return max(0, x0), max(0, y0), min(W, x1), min(H, y1)


def draw_label(draw, xy, text, fill=(210, 25, 25), bg=(255, 255, 255)):
    f = font(22)
    x, y = xy
    tw = int(draw.textlength(text, font=f))
    draw.rectangle([x, y, x + tw + 14, y + 30], fill=bg, outline=fill, width=2)
    draw.text((x + 7, y + 2), text, fill=fill, font=f)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ref_doc = json.loads((REF_DIR / "reference_source.json").read_text(encoding="utf8"))
    refs = {int(t["task"]): t for t in ref_doc["tasks"]}
    tasks_map = json.loads((REF_DIR / "tasks.json").read_text(encoding="utf8"))
    conn = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row

    tasks_out, bad_cases = [], []
    ref_total = pred_total = ok_total = 0

    for t in range(1, 11):
        task_name = f"Task{t}"
        task_row = conn.execute(
            "SELECT id, name FROM tasks WHERE name=? ORDER BY id DESC LIMIT 1", (task_name,)
        ).fetchone()
        if task_row is None:
            raise RuntimeError(f"missing task {task_name}")
        task_id = int(task_row["id"])
        run = conn.execute(
            """SELECT * FROM parsing_runs
               WHERE task_id=? AND strategy='agent_vision' AND status='success'
               ORDER BY id DESC LIMIT 1""", (task_id,),
        ).fetchone()
        if run is None:
            raise RuntimeError(f"missing agent_vision run for {task_name}")
        run_id = int(run["id"])
        pred_qs = [dict(r) for r in conn.execute(
            "SELECT * FROM run_questions WHERE run_id=? ORDER BY sort_order, id", (run_id,)
        )]
        for q in pred_qs:
            q["number"] = q["question_no"]
            q["fragments"] = [
                {**f, "bbox": [float(v) for v in f["bbox_px"]]}
                for f in json.loads(q["fragments_json"])
            ]
        pages = {
            int(p["page_order"]): dict(p) for p in conn.execute(
                "SELECT * FROM task_pages WHERE task_id=? ORDER BY page_order", (task_id,)
            )
        }
        masks = {
            pn: np.array(Image.open(ROOT / "service/data" / p["preview_path"]).convert("L")) < INK
            for pn, p in pages.items()
        }
        R = grouped(refs[t]["questions"], "number")
        P = grouped(pred_qs, "number")
        keys = list(dict.fromkeys(list(R) + list(P)))
        task_flags = []
        ok = 0
        for key in keys:
            rq, pq = R.get(key), P.get(key)
            if rq is None or pq is None:
                label = "missing" if pq is None else "extra"
                task_flags.append(dict(question=key[0], occurrence=key[1], labels=[label]))
                bad_cases.append(dict(task_no=t, task_name=task_name, task_id=task_id, run_id=run_id,
                                      question_no=key[0], occurrence=key[1], labels=[label]))
                continue
            rfn = []
            for f in rq["fragments"]:
                pn = int(f["page"])
                orig_path = REF_DIR / "input" / tasks_map[str(t)][pn - 1]
                W0, H0 = Image.open(orig_path).size
                H, W = masks[pn].shape
                b = f["bbox"]
                rfn.append(dict(page=pn, bbox=[b[0] / W0 * W, b[1] / H0 * H,
                                               b[2] / W0 * W, b[3] / H0 * H]))
            pfn = pq["fragments"]
            labels = []
            if len(rfn) != len(pfn):
                labels.append("fragment_count_mismatch")
            if [f["page"] for f in rfn] != [f["page"] for f in pfn]:
                labels.append("page_sequence_mismatch")
            miss = extra = 0
            for pn in sorted({int(f["page"]) for f in rfn} | {int(f["page"]) for f in pfn}):
                m = masks[pn]
                H, W = m.shape
                Rb = np.zeros((H, W), bool)
                Pb = np.zeros((H, W), bool)
                for f in rfn:
                    if int(f["page"]) != pn:
                        continue
                    x0, y0, x1, y1 = clip_box(f["bbox"], W, H)
                    Rb[y0:y1, x0:x1] = True
                for f in pfn:
                    if int(f["page"]) != pn:
                        continue
                    x0, y0, x1, y1 = clip_box(f["bbox"], W, H)
                    Pb[y0:y1, x0:x1] = True
                miss += int((m & Rb & ~Pb).sum())
                extra += int((m & Pb & ~Rb).sum())
            if miss > TOL:
                labels.append("missing_ink")
            if extra > TOL:
                labels.append("extra_ink")
            if not labels:
                ok += 1
            else:
                fc = dict(task_no=t, task_name=task_name, task_id=task_id, run_id=run_id,
                          question_no=key[0], occurrence=key[1], labels=labels,
                          miss_px=miss, extra_px=extra,
                          ref_fragments=len(rfn), pred_fragments=len(pfn),
                          ref_bbox=[[f["page"], [round(v, 1) for v in f["bbox"]]] for f in rfn],
                          pred_bbox=[[int(f["page"]), [int(v) for v in f["bbox"]]] for f in pfn])
                task_flags.append(fc)
                bad_cases.append(fc)
        ref_total += len(R)
        pred_total += len(P)
        ok_total += ok
        tasks_out.append(dict(
            task_no=t, task_name=task_name, task_id=task_id, agent_run_id=run_id,
            pages=len(pages), reference_questions=len(R), predicted_questions=len(P),
            strict_ok=ok, flags=task_flags,
        ))
        print(f"T{t} {task_name} task_id={task_id} run={run_id} ref={len(R)} pred={len(P)} ok={ok} flags={len(task_flags)}")

    summary = dict(
        tasks=10, reference_questions=ref_total, predicted_questions=pred_total,
        strict_ok=ok_total, flagged_questions=len(bad_cases),
        strict_pass_rate=round(ok_total / max(1, ref_total), 4),
        fully_clean_tasks=[x["task_no"] for x in tasks_out if not x["flags"]],
        tasks_with_flags=[x["task_no"] for x in tasks_out if x["flags"]],
    )
    out = dict(
        strategy="agent_vision", selection="latest successful agent_vision run per task",
        criteria=dict(ink_threshold=INK, ink_px_tolerance=TOL,
                      reference_bbox_scaling="normalized to service preview page dimensions"),
        summary=summary, tasks=tasks_out, bad_cases=bad_cases,
    )
    (OUT_DIR / "evaluation.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf8")
    print("SUMMARY", json.dumps(summary, ensure_ascii=False))

    # ---------- evidence images ----------
    # 1) T3 page3: reference boxes on page 3; agent produced zero questions there.
    p = next(x for x in tasks_out if x["task_no"] == 3)
    task_id = p["task_id"]
    page_row = conn.execute("SELECT preview_path FROM task_pages WHERE task_id=? AND page_order=3", (task_id,)).fetchone()
    im = Image.open(ROOT / "service/data" / page_row["preview_path"]).convert("RGB")
    W, H = im.size
    W0, H0 = Image.open(REF_DIR / "input" / tasks_map["3"][2]).size
    d = ImageDraw.Draw(im)
    for q in refs[3]["questions"]:
        if int(q["fragments"][0]["page"]) != 3:
            continue
        b = q["fragments"][0]["bbox"]
        bs = [b[0] / W0 * W, b[1] / H0 * H, b[2] / W0 * W, b[3] / H0 * H]
        d.rectangle(bs, outline=(0, 190, 70), width=4)
        draw_label(d, (bs[0] + 4, max(4, bs[1] - 34)), f"参考 {q['number']}", fill=(0, 150, 50))
    draw_label(d, (20, 10), "Task3 第3页：参考 4 道加试题，Agent 输出 0 题", fill=(210, 25, 25))
    im.save(OUT_DIR / "t3_page3_missing.jpg", quality=92)

    # 2) T6 Q13/Q14 boundary
    def overlay_questions(t, page, qnos, out_name, crop_y=None, pred_only_all=False):
        row = next(x for x in tasks_out if x["task_no"] == t)
        tid, rid = row["task_id"], row["agent_run_id"]
        pr = conn.execute("SELECT preview_path FROM task_pages WHERE task_id=? AND page_order=?", (tid, page)).fetchone()
        im = Image.open(ROOT / "service/data" / pr["preview_path"]).convert("RGB")
        W, H = im.size
        W0, H0 = Image.open(REF_DIR / "input" / tasks_map[str(t)][page - 1]).size
        d = ImageDraw.Draw(im)
        for q in refs[t]["questions"]:
            if str(q["number"]) not in qnos:
                continue
            for f in q["fragments"]:
                if int(f["page"]) != page:
                    continue
                b = f["bbox"]
                bs = [b[0] / W0 * W, b[1] / H0 * H, b[2] / W0 * W, b[3] / H0 * H]
                d.rectangle(bs, outline=(0, 190, 70), width=4)
                draw_label(d, (bs[0] + 4, max(4, bs[1] - 34)), f"参考 {q['number']}", fill=(0, 150, 50))
        for qno in qnos:
            q = conn.execute("SELECT fragments_json FROM run_questions WHERE run_id=? AND question_no=?", (rid, qno)).fetchone()
            for f in json.loads(q["fragments_json"]):
                if f["page"] != page:
                    continue
                b = f["bbox_px"]
                d.rectangle(b, outline=(220, 35, 35), width=4)
                draw_label(d, (b[0] + 4, min(H - 36, b[1] + 4)), f"预测 {qno}", fill=(200, 25, 25))
        if crop_y:
            im = im.crop((0, crop_y[0], W, min(H, crop_y[1])))
        im.save(OUT_DIR / out_name, quality=92)

    overlay_questions(6, 3, {"12", "13", "14"}, "t6_q13_q14_boundary.jpg", crop_y=(300, 850))
    overlay_questions(7, 2, {"8", "9", "10", "11", "12", "13", "14"}, "t7_page2_wholepage.jpg")
    overlay_questions(7, 3, {"15", "16"}, "t7_page3_wholepage.jpg")

    # 3) T7 Q4 delivered crop duplication
    q4 = Image.open(ROOT / "service/data/runs/run_22/crops/q_004.jpg").convert("RGB")
    canvas = Image.new("RGB", (max(1180, q4.width + 20), q4.height + 54), "white")
    d = ImageDraw.Draw(canvas)
    draw_label(d, (10, 8), "Task7 Q4 交付裁图：参考 1 个片段，Agent 2 个片段纵向拼接，选项 D 重复", fill=(210, 25, 25))
    canvas.paste(q4, (10, 44))
    canvas.save(OUT_DIR / "t7_q4_duplicate_figure.jpg", quality=92)

    # 4) T5/T9 Q1 minor extra header
    c5 = Image.open(ROOT / "service/data/runs/run_24/crops/q_001.jpg").convert("RGB")
    c9 = Image.open(ROOT / "service/data/runs/run_20/crops/q_001.jpg").convert("RGB")
    Wt = 780
    canvas = Image.new("RGB", (Wt, c5.height + c9.height + 120), "white")
    d = ImageDraw.Draw(canvas)
    d.text((12, 8), "Task5 Q1：多出「一、选择题」标题（extra 283px）", fill=(200, 25, 25), font=font(26))
    canvas.paste(c5, (12, 48))
    y2 = c5.height + 68
    d.text((12, y2), "Task9 Q1：多出「一、选择题」标题（extra 302px）", fill=(200, 25, 25), font=font(26))
    canvas.paste(c9, (12, y2 + 40))
    canvas.save(OUT_DIR / "t5_t9_q1_extra_header.jpg", quality=92)


if __name__ == "__main__":
    main()