# -*- coding: utf-8 -*-
"""A1-67: rerun Task 8 with direct full-page blocks (NO column split).

Stages:
  group  : thinking VLM grouping on whole-page annotated blocks (no column labels)
  post   : build fragments by spatial clustering (no column key) + VLM clean + crops
  flags  : strict0 flags using A1-64 bfv2_stage
  judge  : judge v2 only on strict flags
"""
import argparse
import base64
import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
PROJ = HERE.parents[1]
BASE = PROJ / "data/A1-61/base_new20"
INPUT = BASE / "input"
OUT = PROJ / "data/A1-67/t8_direct"
GROUP_DIR = OUT / "group_think"
CLEAN_DIR = OUT / "clean"
RULE_DIR = OUT / "rule_post"
FLAGS_DIR = OUT / "flags"
JUDGE_DIR = OUT / "judge"
A64 = PROJ / "scripts/A1-64"


def load(p, n):
    import importlib.util
    s = importlib.util.spec_from_file_location(n, p)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


rg = load(A64 / "run_grouping_v32.py", "rg67")
rg.PROMPT_FILE = A64 / "prompt_v3_2.txt"
rg.SCHEMA_FILE = A64 / "schema.json"
rg.PARAMS = {"thinking": {"type": "enabled"}}
rg.MAX_TOKENS = 8192
rg.MODEL = "deepseek-flash"

pe = load(A64 / "postprocess_expand.py", "pe67")
pe.SRC = BASE
pe.INPUT = INPUT
pe.CANDS = PROJ / "data/A1-67/candidates"
pe.GROUP = GROUP_DIR / "predictions.json"
pe.OUT = RULE_DIR
cf = load(A64 / "candidate_filter.py", "cf67")
cc = load(A64 / "crop_compose.py", "cc67")
rc = load(A64 / "run_clean.py", "rc67")


def build_prompt_direct(task_id, blocks, images):
    schema_text = json.dumps(json.loads(rg.SCHEMA_FILE.read_text(encoding="utf8")),
                             ensure_ascii=False, separators=(",", ":"))
    text = rg.PROMPT_FILE.read_text(encoding="utf8")
    text = text.replace("ID、页码与栏序号、像素坐标、类型、OCR 文本",
                        "ID、页码、像素坐标、类型、OCR 文本")
    lines = []
    for b in blocks:
        txt = re.sub(r"\s+", " ", b["text"]).strip()
        if len(txt) > 90:
            txt = txt[:88] + "…"
        kind = "图(请查看图中内容)" if b["kind"] == "figure" else "文"
        lines.append(f"{b['id']} | p{b['page']} | {kind} | [{b['x0']},{b['y0']},{b['x1']},{b['y1']}] | {txt}")
    return (text.replace("{{N}}", str(len(images)))
                .replace("{{SCHEMA}}", schema_text)
                .replace("{{TABLE}}", "\n".join(lines)))


def stage_group(task_id=8):
    GROUP_DIR.mkdir(parents=True, exist_ok=True)
    out_pred = GROUP_DIR / "predictions.json"
    if out_pred.exists():
        return json.loads(out_pred.read_text(encoding="utf8"))
    tasks_map = json.loads((BASE / "tasks.json").read_text(encoding="utf8"))
    images = tasks_map[str(task_id)]
    doc = json.loads((PROJ / f"data/A1-67/candidates/t{task_id}/blocks.json").read_text(encoding="utf8"))
    doc, dropped = cf.filter_blocks_doc(doc, INPUT, images)
    if dropped:
        print("[filter] dropped", dropped, flush=True)
    blocks = doc["blocks"]
    bids = {b["id"] for b in blocks}
    annotated = [PROJ / f"data/A1-67/candidates/t{task_id}/page{pi}_annot.jpg"
                 for pi in range(1, len(images) + 1)]
    prompt = build_prompt_direct(task_id, blocks, images)
    key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    last = None
    for attempt in range(2):
        res, text = rg.call_api(prompt, annotated, key)
        if res.get("status") == 200 and text:
            parsed, errs, missing = rg.parse_grouping(text, bids)
            if parsed and not errs:
                rec = dict(task=task_id, images=images, grouping=parsed, response=res,
                           prompt=prompt, seconds=res.get("seconds"))
                (GROUP_DIR / f"t{task_id}.json").write_text(
                    json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf8")
                pdoc = dict(experiment="A1-67", variant="direct_blocks_no_columns",
                            method="whole-page OCR lines + full-page residual ink blocks; no column split",
                            source_group=str(GROUP_DIR / f"t{task_id}.json"),
                            tasks=[dict(task=task_id, images=images, grouping=parsed)])
                out_pred.write_text(json.dumps(pdoc, ensure_ascii=False, indent=2), encoding="utf8")
                print(f"[group] ok qs={len(parsed['questions'])} missing={len(missing or [])}", flush=True)
                return pdoc
            last = f"parse errs={errs[:3]} missing={len(missing or [])}"
        else:
            last = f"status={res.get('status')} err={res.get('error')}"
        time.sleep(1.5)
    raise RuntimeError(f"group failed: {last}")


def cluster_blocks(bs, font, W):
    """Cluster selected blocks on one page into spatial fragments without column priors."""
    n = len(bs)
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for i in range(n):
        a = bs[i]
        for j in range(i + 1, n):
            b = bs[j]
            xgap = max(0, max(a["x0"] - b["x1"], b["x0"] - a["x1"]))
            ygap = max(0, max(a["y0"] - b["y1"], b["y0"] - a["y1"]))
            xov = min(a["x1"], b["x1"]) - max(a["x0"], b["x0"])
            yov = min(a["y1"], b["y1"]) - max(a["y0"], b["y0"])
            ha, hb = a["y1"] - a["y0"], b["y1"] - b["y0"]
            # same visual row: merge options / same-line pieces even with large x gap
            same_row = yov >= 0.35 * min(ha, hb) and xgap <= 0.45 * W
            # consecutive lines in one reading block
            near_lines = xov > 0 and ygap <= max(60, 2.2 * font)
            # vertically adjacent blocks in the same local region (e.g. stem -> figure below it)
            near_vert = ygap <= max(60, 2.2 * font) and xgap <= 0.25 * W
            # adjacent formula/figure fragment beside the line
            near_side = ygap <= max(40, 1.5 * font) and xgap <= max(120, 4.0 * font)
            if same_row or near_lines or near_vert or near_side:
                union(i, j)
    groups = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(bs[i])
    return list(groups.values())


def make_fragments(selected_blocks, pages, page_number_ids):
    frags = []
    for pi in sorted({b["page"] for b in selected_blocks}):
        bs = [b for b in selected_blocks if b["page"] == pi]
        ctx = pages[pi]
        comps = cluster_blocks(bs, ctx.font, ctx.W)
        comps.sort(key=lambda c: (min(b["x0"] for b in c), min(b["y0"] for b in c)))
        for comp in comps:
            U = [min(b["x0"] for b in comp), min(b["y0"] for b in comp),
                 max(b["x1"] for b in comp), max(b["y1"] for b in comp)]
            orig = [max(0, U[0] - pe.PAD[0]), max(0, U[1] - pe.PAD[1]),
                    min(ctx.W, U[2] + pe.PAD[2]), min(ctx.H, U[3] + pe.PAD[3])]
            ex = max(pe.EXP_X_MIN, int(round(pe.EXP_X_RATIO * ctx.font)))
            ey = max(pe.EXP_Y_MIN, int(round(pe.EXP_Y_RATIO * ctx.font)))
            frag = [int(v) for v in pe.expand_bbox(orig, ex, ey, ctx.W, ctx.H)]
            frags.append(dict(page=pi, column=1, bbox=frag,
                              members=[b["id"] for b in comp]))
    return frags


def stage_clean(task_id=8, workers=6):
    pred_doc = json.loads((GROUP_DIR / "predictions.json").read_text(encoding="utf8"))
    task = next(t for t in pred_doc["tasks"] if t["task"] == task_id)
    images = task["images"]
    raw_blocks = json.loads((PROJ / f"data/A1-67/candidates/t{task_id}/blocks.json").read_text(encoding="utf8"))
    doc, dropped = cf.filter_blocks_doc(raw_blocks, INPUT, images)
    if dropped:
        print("[filter] dropped", dropped, flush=True)
    blocks = doc["blocks"]
    by_id = {b["id"]: b for b in blocks}
    furniture = doc.get("furniture", [])
    pages, page_number_ids, base_imgs = pe.prepare_task_pages(images, blocks, furniture, INPUT)
    grouping = task["grouping"]
    block_qowner = {}
    for _qi, _g in enumerate(grouping["questions"], 1):
        for _bid in _g["block_ids"]:
            block_qowner.setdefault(_bid, _qi)

    CLEAN_DIR.mkdir(parents=True, exist_ok=True)
    (CLEAN_DIR / "crops/predicted").mkdir(parents=True, exist_ok=True)
    (CLEAN_DIR / "vlm").mkdir(parents=True, exist_ok=True)
    RULE_DIR.mkdir(parents=True, exist_ok=True)
    (RULE_DIR / "crops/predicted").mkdir(parents=True, exist_ok=True)

    key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    jobs = []
    states = []
    qs_out = []
    for qi, g in enumerate(grouping["questions"], 1):
        num = g["number"]
        ids = [bid for bid in g["block_ids"] if bid in by_id and bid not in page_number_ids]
        kept = set(ids)
        selected = [by_id[bid] for bid in ids if bid in by_id]
        frags_meta = make_fragments(selected, pages, page_number_ids)
        frags = [dict(page=f["page"], column=f["column"], bbox=f["bbox"]) for f in frags_meta]
        used_pages = sorted({f["page"] for f in frags})
        # Rule image: untouched page (A1-62 rule cleaning removed) cropped on fragments
        q_pages = {}
        for pi in used_pages:
            q_pages[pi] = pages[pi].img.copy()
        pages_im = [Image.fromarray(q_pages.get(pi, base_imgs[pi])).convert("RGB")
                    for pi in range(1, len(images) + 1)]
        rule_canvas = cc.compose_fragments(pages_im, frags)
        rule_rel = f"crops/predicted/t{task_id}-multi-{qi:02d}.png"
        rule_canvas.save(RULE_DIR / rule_rel)
        # visible candidate blocks inside fragment boxes
        cands = []
        for b in blocks:
            if b["id"] in page_number_ids:
                continue
            for f in frags:
                fb = f["bbox"]
                if b["page"] == f["page"] and not (b["x1"] <= fb[0] or b["x0"] >= fb[2] or b["y1"] <= fb[1] or b["y0"] >= fb[3]):
                    cands.append(b); break
        cands.sort(key=lambda z: (z["page"], z["y0"], z["x0"]))
        extras = [b for b in cands if b["id"] not in kept]
        survivors = [b["id"] for b in extras if rc.has_ink_in_block(q_pages[b["page"]], b, frags, b["page"])]
        owned_visible = [b["id"] for b in cands if b["id"] in kept and rc.has_ink_in_block(q_pages[b["page"]], b, frags, b["page"])]
        vis_ids = list(dict.fromkeys(owned_visible + survivors))
        oi = 0
        for prev in grouping["questions"][:qi - 1]:
            if prev["number"] == num:
                oi += 1
        cid = f"T{task_id}-Q{num}-{oi}"
        rec = dict(case_id=cid, task=task_id, number=num, occurrence=oi, id=qi,
                   fragments=frags, frag_members=[f["members"] for f in frags_meta],
                   owned=sorted(kept), owned_visible=owned_visible,
                   extras=[b["id"] for b in extras], extras_surviving=survivors,
                   called=False, removed=[], checks=None, rule_image=rule_rel)
        lines = []
        for bid in vis_ids:
            b = by_id[bid]
            txt = re.sub(r"\s+", " ", b.get("text", "")).strip()
            kind = "图/公式残片(figure)" if b["kind"] == "figure" else "文字"
            lines.append(f"- {b['id']} | p{b['page']} | {kind} | bbox(原页)=[{b['x0']},{b['y0']},{b['x1']},{b['y1']}] | 内容: {txt or '（无OCR文字，需从图中读取实际像素内容）'}")
        prompt = rc.PROMPT.format(num=num, lines="\n".join(lines)) if lines else ""
        if vis_ids:
            rec["called"] = True
            jobs.append(dict(rec=rec, prompt=prompt, image=RULE_DIR / rule_rel))
        states.append(dict(q=dict(id=qi, number=num, fragments=frags), rec=rec,
                           frags=frags, kept=kept, used_pages=used_pages,
                           rule_pages={pi: q_pages[pi] for pi in used_pages},
                           frag_members=[f["members"] for f in frags_meta]))

    def run_job(job):
        rec = job["rec"]
        obj, cont, res, err, attempts = rc.clean_call_with_retries(rg, job["prompt"], job["image"], key)
        if obj is None:
            removed = set()
        else:
            removed = set(x for x in obj.get("remove_block_ids", []) if isinstance(x, str) and x in by_id)
        rec.update(removed=sorted(removed), checks=(obj or {}).get("checks"),
                   summary=(obj or {}).get("summary"), prompt=job["prompt"],
                   response=res, content=cont, error=err, retry_log=attempts)
        print(f"[clean] {rec['case_id']} frags={len(rec['fragments'])} survivors={rec['extras_surviving']} removed={sorted(removed)} err={err}", flush=True)
        return rec

    if jobs:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(run_job, j) for j in jobs]
            for f in as_completed(futs):
                f.result()

    for st in states:
        q = st["q"]; rec = st["rec"]; frags = st["frags"]
        removed = set(rec.get("removed", []))
        cleaned_pages = {pi: arr.copy() for pi, arr in st["rule_pages"].items()}
        if removed:
            kept_eff = st["kept"] - removed
            for f in frags:
                pi = f["page"]; ctx = pages[pi]
                lab, stats, owners = ctx.owners()
                kept_boxes = [[by_id[k]["x0"], by_id[k]["y0"], by_id[k]["x1"], by_id[k]["y1"]]
                              for k in kept_eff if k in by_id and by_id[k]["page"] == pi]
                rem_comps = []
                for comp_id, ow in owners.items():
                    if ow in removed:
                        x, y, w, h, _a = [int(v) for v in stats[comp_id]]
                        cb = [x, y, x + w, y + h]
                        if not pe._intersects_frag(cb, [f["bbox"]]):
                            continue
                        if pe._tiny_component_near_kept(ctx, cb, kept_boxes):
                            continue
                        rem_comps.append(comp_id)
                if rem_comps:
                    raw_bad = np.isin(lab, rem_comps)
                    bad_mask = cv2.dilate(raw_bad.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))).astype(bool)
                    bad_mask &= ~((ctx.ink > 0) & ~raw_bad)
                    bad_mask &= pe.frag_range_mask([f["bbox"]], ctx.H, ctx.W)
                    cleaned_pages[pi][bad_mask] = 255
        pages_im = [Image.fromarray(cleaned_pages[pi]).convert("RGB") if pi in cleaned_pages
                    else Image.fromarray(base_imgs[pi]).convert("RGB")
                    for pi in range(1, len(images) + 1)]
        final = cc.compose_fragments(pages_im, frags)
        out_rel = f"crops/predicted/t{task_id}-multi-{q['id']:02d}.png"
        final.save(CLEAN_DIR / out_rel)
        q2 = dict(id=q["id"], number=q["number"], fragments=frags, full_image=out_rel,
                  vlm_clean_called=rec["called"], removed=rec["removed"],
                  rule_image=rec["rule_image"])
        qs_out.append(q2)
        rec["fragments_meta"] = [dict(f, members=m) for f, m in zip(frags, st["frag_members"])]
        (CLEAN_DIR / "vlm" / f"{rec['case_id']}.json").write_text(
            json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf8")
    out = dict(experiment="A1-67", variant="direct_blocks_no_columns_spatial_fragments",
               method="whole-page OCR blocks (no column split) -> VLM grouping -> spatial fragment clustering -> VLM clean -> absolute compose",
               source_group=str(GROUP_DIR / "predictions.json"),
               tasks=[dict(task=task_id, images=images, questions=qs_out, grouping=grouping)])
    (CLEAN_DIR / "predictions.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf8")
    print("CLEAN DONE", len(qs_out), flush=True)
    return out


def stage_flags(task_id=8):
    FLAGS_DIR.mkdir(parents=True, exist_ok=True)
    bf = load(A64 / "bfv2_stage.py", "bf67")
    bf.TASKS_FILE = BASE / "tasks.json"
    bf.INPUT_DIR = INPUT
    bf.CANDS_DIR = PROJ / "data/A1-67/candidates"
    bf.POST_DIR = CLEAN_DIR
    bf.GROUP_FILE = GROUP_DIR / "predictions.json"
    bf.REF_FILE = BASE / "reference_source.json"
    bf.OUT_DIR = FLAGS_DIR
    bf.EVID_DIR = FLAGS_DIR / "judge/evidence"
    bf.main()


def stage_judge(task_id=8, workers=4):
    rj = load(A64 / "run_judge_v2.py", "rj67")
    prompt = (A64 / "prompt_judge_v2.txt").read_text(encoding="utf8")
    key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    JUDGE_DIR.mkdir(parents=True, exist_ok=True)
    flags = json.loads((FLAGS_DIR / "flags.json").read_text(encoding="utf8"))["flags"]

    def one(fl):
        cid = f"T{fl['task']}-Q{fl['key'][0]}-{fl['key'][1]}"
        ed = FLAGS_DIR / fl.get("evidence_dir", f"judge/evidence/{cid}")
        imgs = [ed / n for n in ("1_ref.jpg", "2_pred.jpg", "3_overview.jpg", "4_zoom.jpg")]
        if not all(p.exists() for p in imgs):
            return dict(case_id=cid, task=fl["task"], number=str(fl["key"][0]),
                        occurrence=fl["key"][1], verdict="fail", category="evidence_missing",
                        reason="evidence missing")
        obj = None; err = None; res = None
        for attempt in range(2):
            try:
                res, cont = rj.call_api(prompt, imgs, key)
                obj, err = rj.parse_verdict(cont) if cont else (None, res.get("error") or "empty")
                if obj:
                    break
            except Exception as e:
                err = repr(e)
            time.sleep(1.5)
        obj = obj or {}
        rec = dict(case_id=cid, task=fl["task"], number=str(fl["key"][0]),
                   occurrence=fl["key"][1], flag=fl, verdict=obj.get("verdict") or "fail",
                   category=obj.get("category") or "parse_error",
                   confidence=obj.get("confidence"), reason=obj.get("reason") or err,
                   seconds=(res or {}).get("seconds"))
        (JUDGE_DIR / f"{cid}.json").write_text(json.dumps(dict(rec=rec, response=res, raw=obj, prompt=prompt),
                                                          ensure_ascii=False, indent=2), encoding="utf8")
        print(f"JUDGE {cid}: {rec['verdict']} / {rec['category']} / {rec['reason']}", flush=True)
        return rec

    rows = []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(one, fl) for fl in flags]
        for f in as_completed(futs):
            rows.append(f.result())
    # keep order by question ordinal
    order = {f"T{fl['task']}-Q{fl['key'][0]}-{fl['key'][1]}": i for i, fl in enumerate(flags)}
    rows.sort(key=lambda r: order.get(r["case_id"], 999))
    ref_doc = json.loads((BASE / "reference_source.json").read_text(encoding="utf8"))
    pred_doc = json.loads((CLEAN_DIR / "predictions.json").read_text(encoding="utf8"))
    tids = {t["task"] for t in pred_doc["tasks"]}
    n_ref = sum(len(t["questions"]) for t in ref_doc["tasks"] if t["task"] in tids)
    fails = [r for r in rows if r["verdict"] != "pass"]
    summary = dict(experiment="A1-67", task=task_id, n_ref=n_ref, flags=len(flags),
                   judged=len(rows), n_judge_pass=n_ref - len(fails), fails=fails, rows=rows)
    (JUDGE_DIR / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf8")
    print("JUDGE SUMMARY", {k: v for k, v in summary.items() if k not in ("rows", "fails")},
          "fails", [f["case_id"] for f in fails], flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["group", "clean", "flags", "judge", "all"], default="all")
    ap.add_argument("--task", type=int, default=8)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    if args.stage in ("group", "all"):
        stage_group(args.task)
    if args.stage in ("clean", "all"):
        stage_clean(args.task, args.workers)
    if args.stage in ("flags", "all"):
        stage_flags(args.task)
    if args.stage in ("judge", "all"):
        stage_judge(args.task, args.workers)


if __name__ == "__main__":
    main()