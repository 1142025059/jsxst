"""A1-44 staged regression: generic second-pass VLM per-block question
assignment on flagged questions only, then bounded blanking honors excluded ids.

For a batch of tasks:
  1. take A1-41 strict0-flagged single-fragment cases;
  2. local annotated crop + per-block question-number assignment by VLM;
  3. excluded_block_ids -> postprocess (A1-44) -> compare crop against A1-41;
  4. changed crops re-evaluated with strict0 flags and judge v2 if still flagged;
     unchanged cases reuse A1-41 judge verdict.
"""
import argparse
import hashlib
import importlib.util
import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
PROJ = HERE.parents[1]
D36 = PROJ / "data/A1-36"
D41 = PROJ / "data/A1-41"
D44 = PROJ / "data/A1-44"
TAG = "group_prompt_v3_2_boundedblank_expand"
# Local context crop margin around the current predicted bbox for second-pass VLM.
CROP_MARGIN = 320


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def font(sz):
    for p in ("C:/Windows/Fonts/msyhbd.ttc", "C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/arialbd.ttf"):
        try:
            return ImageFont.truetype(p, sz)
        except Exception:
            try:
                return ImageFont.load_default(sz)
            except Exception:
                return ImageFont.load_default()


def parse_json_obj(text):
    if not text:
        return None
    m = re.search(r"\{[\s\S]*\}", text)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except Exception:
        return None


def digits(s):
    m = re.search(r"\d+", str(s))
    return m.group(0) if m else None


def build_case_crop(base_dir, task, page, pred_bbox, blocks, qnum, out_dir, cid):
    tasks_map = json.loads((base_dir / "tasks.json").read_text(encoding="utf8"))
    img_path = base_dir / "input" / tasks_map[str(task)][page - 1]
    im = Image.open(img_path).convert("RGB")
    W, H = im.size
    x0, y0, x1, y1 = [int(round(v)) for v in pred_bbox]
    cands = [b for b in blocks if b["page"] == page and
             not (b["x1"] <= x0 or b["x0"] >= x1 or b["y1"] <= y0 or b["y0"] >= y1)]
    mc = CROP_MARGIN
    crop = (max(0, x0 - mc), max(0, y0 - mc), min(W, x1 + mc), min(H, y1 + mc))
    arr = im.copy()
    d = ImageDraw.Draw(arr)
    f = font(28)
    for b in blocks:
        if b["page"] != page:
            continue
        if b["x1"] <= crop[0] or b["x0"] >= crop[2] or b["y1"] <= crop[1] or b["y0"] >= crop[3]:
            continue
        inside = not (b["x1"] <= x0 or b["x0"] >= x1 or b["y1"] <= y0 or b["y0"] >= y1)
        col = (30, 80, 240) if b["kind"] == "text" else (240, 140, 20)
        if not inside:
            col = (170, 170, 170)
        d.rectangle([b["x0"], b["y0"], b["x1"], b["y1"]], outline=col, width=3)
        tw = d.textlength(b["id"], font=f)
        d.rectangle([b["x0"], max(0, b["y0"] - 32), b["x0"] + tw + 10, b["y0"]], fill=(255, 255, 255))
        d.text((b["x0"] + 4, max(0, b["y0"] - 31)), b["id"], fill=col, font=f)
    d.rectangle([x0, y0, x1, y1], outline=(235, 30, 30), width=6)
    ann = arr.crop(crop)
    out_dir.mkdir(parents=True, exist_ok=True)
    img_out = out_dir / f"{cid}_crop_annot.jpg"
    ann.save(img_out, quality=95)
    lines = []
    for b in sorted(cands, key=lambda z: (z["y0"], z["x0"])):
        txt = re.sub(r"\s+", " ", b.get("text", "")).strip()
        if len(txt) > 100:
            txt = txt[:98] + "…"
        kind = "图" if b["kind"] == "figure" else "文"
        lines.append(f"{b['id']} | {kind} | y={b['y0']}-{b['y1']} | {txt}")
    prompt = f"""下面是一道试卷题目的局部高清标注图。红框是当前第 {qnum} 题的裁图区域；红框内候选块用蓝框（文字）或橙框（图/公式残余块）标出，框上有 ID 标签；红框外的灰色框只是上下文，不属于本题输出范围。

红框内候选块清单（按 y 从上到下）：
""" + "\n".join(lines) + f"""

请根据图中实际排版和内容，把每个候选块归到它真正所属的题号：第 {qnum} 题、上一题、下一题或其他（如大题标题）。判断依据是它与哪一题题干、约束条件大括号、公式组连续，不要因为块在红框内就默认归第 {qnum} 题；属于上一题答案末尾或下一题题号之后的公式/文字，应归上一题或下一题。每个候选块必须给出归属。只输出 JSON：
{{"block_question": {{"B..": "题号或上一题/下一题/其他"}}, "reason": "逐块简述依据"}}"""
    return img_out, prompt, [b["id"] for b in cands]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", choices=["reg", "test"], required=True)
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    t0 = time.perf_counter()
    tasks_req = [int(x) for x in args.tasks.split(",") if x.strip()]
    if args.base == "reg":
        base_dir = D36 / "regression49"
        base_name = "regression49"
    else:
        base_dir = D36
        base_name = "electronic_v5"
    ref_out = D41 / base_name
    out = D44 / f"stage_{args.tag}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "second").mkdir(exist_ok=True)

    tasks_map = json.loads((base_dir / "tasks.json").read_text(encoding="utf8"))
    group_doc = json.loads((base_dir / "group_prompt_v3_2/predictions.json").read_text(encoding="utf8"))
    base_post = json.loads((ref_out / TAG / "predictions.json").read_text(encoding="utf8"))
    base_flags = json.loads((ref_out / "flags.json").read_text(encoding="utf8"))["flags"]
    base_judge = json.loads((ref_out / "judge/predictions.json").read_text(encoding="utf8"))["rows"]
    base_verdict = {r["case_id"]: r for r in base_judge}
    ref_doc = json.loads((base_dir / "reference_source.json").read_text(encoding="utf8"))
    n_ref_batch = sum(len(t["questions"]) for t in ref_doc["tasks"] if t["task"] in set(tasks_req))

    # baseline crops map task -> number/occ -> full_image
    def qmap(qs):
        o, c = {}, {}
        for q in qs:
            n = str(q["number"]); i = c.get(n, 0); c[n] = i + 1; o[(n, i)] = q
        return o

    base_post_tasks = {t["task"]: t for t in base_post["tasks"]}
    batch_flags = [r for r in base_flags if r["task"] in set(tasks_req)]
    cases = []
    skipped = []
    for r in batch_flags:
        task = r["task"]
        num, occ = str(r["key"][0]), int(r["key"][1])
        if not num.isdigit():
            skipped.append(dict(case=f"T{task}-Q{num}-{occ}", reason="non_numeric_number"))
            continue
        frs = r.get("fragments", [])
        if len(frs) != 1 or "pred_bbox" not in frs[0] or "page" not in frs[0]:
            skipped.append(dict(case=f"T{task}-Q{num}-{occ}", reason="multi_or_empty_fragment"))
            continue
        cid = Path(r.get("evidence_dir", f"T{task}-Q{num}-{occ}")).name
        blocks = json.loads((base_dir / f"candidates/t{task}/blocks.json").read_text(encoding="utf8"))["blocks"]
        page = frs[0]["page"]
        pred_bbox = frs[0]["pred_bbox"]
        cases.append(dict(cid=cid, task=task, number=num, occurrence=occ, page=page,
                          pred_bbox=pred_bbox, blocks=blocks, flag=r))

    print(f"[{args.tag}] tasks={tasks_req} flags={len(batch_flags)} cases={len(cases)} skipped={len(skipped)}", flush=True)
    key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    rg = load(HERE / "run_grouping_v32.py", f"rg44st_{args.tag}")

    def run_one(c):
        cache = out / "second" / f"{c['cid']}.json"
        if cache.exists():
            old = json.loads(cache.read_text(encoding="utf8"))
            if old.get("block_question") and (old.get("response") or {}).get("status") == 200:
                return old
        img_out, prompt, cands = build_case_crop(base_dir, c["task"], c["page"], c["pred_bbox"],
                                                 c["blocks"], c["number"], out / "second", c["cid"])
        last = None
        for attempt in range(3):
            try:
                res, cont = rg.call_api(prompt, [img_out], key)
                obj = parse_json_obj(cont)
                if res.get("status") == 200 and obj and isinstance(obj.get("block_question"), dict):
                    qmap_out = obj["block_question"]
                    qn = c["number"]
                    excluded = []
                    for bid, val in qmap_out.items():
                        if bid not in cands:
                            continue
                        sval = str(val).strip()
                        keep = (sval == qn) or (digits(sval) is not None and digits(sval) == digits(qn) and "上一题" not in sval and "下一题" not in sval)
                        if not keep:
                            excluded.append(bid)
                    rec = dict(cid=c["cid"], task=c["task"], number=c["number"], occurrence=c["occurrence"],
                               page=c["page"], pred_bbox=c["pred_bbox"], candidates=cands,
                               block_question=qmap_out, excluded_block_ids=sorted(set(excluded)),
                               reason=obj.get("reason"), prompt=prompt, image=str(img_out),
                               response=res, content=cont, attempts=attempt + 1)
                    (out / "second" / f"{c['cid']}.json").write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf8")
                    return rec
                last = f"attempt {attempt+1} status={res.get('status')} obj={bool(obj)}"
            except Exception as e:
                last = f"attempt {attempt+1} exc={e!r}"
            time.sleep(1.5 * (attempt + 1))
        rec = dict(cid=c["cid"], task=c["task"], number=c["number"], occurrence=c["occurrence"],
                   error=last, excluded_block_ids=[], candidates=cands)
        (out / "second" / f"{c['cid']}.json").write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf8")
        return rec

    recs = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(run_one, c): c for c in cases}
        for fut in as_completed(futs):
            rec = fut.result()
            recs.append(rec)
            print(f"  VLM {rec['cid']}: excl={rec.get('excluded_block_ids')} err={rec.get('error','')}", flush=True)
    recs.sort(key=lambda r: r["cid"])

    # build modified grouping subset for batch
    excl_by_case = {r["cid"]: r.get("excluded_block_ids", []) for r in recs if r.get("excluded_block_ids")}
    batch_tasks = [t for t in group_doc["tasks"] if t["task"] in set(tasks_req)]
    for t in batch_tasks:
        cnt = {}
        for q in t["grouping"]["questions"]:
            n = str(q["number"]); i = cnt.get(n, 0); cnt[n] = i + 1
            cid = f"T{t['task']}-Q{n}-{i}"
            if cid in excl_by_case:
                q["excluded_block_ids"] = excl_by_case[cid]
    modified_group = dict(group_doc)
    modified_group["tasks"] = batch_tasks
    group_in = out / "post_input.json"
    group_in.write_text(json.dumps(modified_group, ensure_ascii=False, indent=2), encoding="utf8")

    # run A1-44 postprocess on subset
    pe = load(HERE / "postprocess_expand.py", f"pe44st_{args.tag}")
    pe.SRC = base_dir; pe.INPUT = base_dir / "input"; pe.CANDS = base_dir / "candidates"
    pe.GROUP = group_in; pe.OUT = out / "post"
    pe.main()
    new_post = json.loads((out / "post/predictions.json").read_text(encoding="utf8"))
    new_post_tasks = {t["task"]: t for t in new_post["tasks"]}

    # compare crops for excluded cases; changed = pixel-different vs A1-41 baseline
    changed = []
    for rec in recs:
        if not rec.get("excluded_block_ids"):
            continue
        ti = rec["task"]; k = (rec["number"], rec["occurrence"])
        bq = qmap(base_post_tasks[ti]["questions"]).get(k)
        pq = qmap(new_post_tasks[ti]["questions"]).get(k)
        same = False
        if bq and pq:
            bim = Image.open(ref_out / TAG / bq["full_image"]).convert("RGB")
            pim = Image.open(out / "post" / pq["full_image"]).convert("RGB")
            same = (bim.size == pim.size and np.array_equal(np.array(bim), np.array(pim)))
        rec["crop_changed"] = (not same)
        if not same:
            changed.append(rec)

    print(f"[{args.tag}] excluded_cases={len(excl_by_case)} changed_crops={len(changed)} "
          f"({[c['cid'] for c in changed]})", flush=True)

    changed_results = {}
    new_flags_map = {}
    # strict0 + judge for changed cases only
    if changed:
        (out / "flags").mkdir(parents=True, exist_ok=True)
        bf = load(HERE / "bfv2_stage.py", f"bf44st_{args.tag}")
        bf.TASKS_FILE = base_dir / "tasks.json"; bf.INPUT_DIR = base_dir / "input"
        bf.CANDS_DIR = base_dir / "candidates"; bf.POST_DIR = out / "post"
        bf.GROUP_FILE = group_in; bf.REF_FILE = base_dir / "reference_source.json"
        bf.OUT_DIR = out / "flags"; bf.EVID_DIR = out / "flags/judge/evidence"
        bf.main()
        nf = json.loads((out / "flags/flags.json").read_text(encoding="utf8"))["flags"]
        for fl in nf:
            cid = f"T{fl['task']}-Q{fl['key'][0]}-{fl['key'][1]}"
            new_flags_map[cid] = fl
        rj = load(HERE / "run_judge_v2.py", f"rj44st_{args.tag}")
        prompt_j = (HERE / "prompt_judge_v2.txt").read_text(encoding="utf8")
        for rec in changed:
            cid = rec["cid"]
            fl = new_flags_map.get(cid)
            if fl is None:
                changed_results[cid] = dict(verdict="pass", category="strict0_clean", reason="strict0 flags cleared", changed=True)
                continue
            ed = out / "flags/judge/evidence" / cid
            imgs = [ed / n for n in ("1_ref.jpg", "2_pred.jpg", "3_overview.jpg", "4_zoom.jpg")]
            if not all(p.exists() for p in imgs):
                changed_results[cid] = dict(verdict="fail", category="evidence_missing", reason="evidence missing", changed=True)
                continue
            obj = None; err = None; res = None; cont = None
            for attempt in range(2):
                try:
                    res, cont = rj.call_api(prompt_j, imgs, key)
                    obj, err = rj.parse_verdict(cont) if cont else (None, res.get("error") or "empty")
                    if obj:
                        break
                except Exception as e:
                    err = repr(e)
                time.sleep(1.5)
            obj = obj or {}
            changed_results[cid] = dict(
                verdict=obj.get("verdict") or "fail", category=obj.get("category") or "parse_error",
                confidence=obj.get("confidence"), reason=obj.get("reason") or err,
                changed=True, new_flag=fl, seconds=(res or {}).get("seconds"))
            (out / "judge").mkdir(exist_ok=True)
            (out / "judge" / f"{cid}.json").write_text(json.dumps(dict(
                case_id=cid, prompt=prompt_j, images=[str(p) for p in imgs],
                response=res, parsed=obj, parse_error=err), ensure_ascii=False, indent=2), encoding="utf8")
            print(f"  JUDGE {cid}: {changed_results[cid]['verdict']} / {changed_results[cid]['category']} / {changed_results[cid]['reason']}", flush=True)

    # unchanged baseline fail rows in batch
    unchanged_base_fail = []
    changed_ids = {c["cid"] for c in changed}
    for r in base_judge:
        if r.get("task") in set(tasks_req) and r.get("verdict") != "pass" and r["case_id"] not in changed_ids:
            unchanged_base_fail.append(r["case_id"])
    changed_fail = [cid for cid, r in changed_results.items() if r.get("verdict") != "pass"]
    fail_cases = sorted(set(unchanged_base_fail + changed_fail))
    summary = dict(
        stage=args.tag, base=base_name, tasks=tasks_req, n_ref_questions_batch=n_ref_batch,
        flagged_cases=len(batch_flags), vlm_cases=len(cases), skipped=skipped,
        vlm_errors=[r["cid"] for r in recs if r.get("error")],
        excluded_cases=len(excl_by_case), changed_cases=[c["cid"] for c in changed],
        changed_results=changed_results, unchanged_baseline_fails=unchanged_base_fail,
        fail_cases=fail_cases, passed=(len(fail_cases) == 0),
        totals=dict(vlm_calls=len(cases), changed=len(changed),
                    changed_pass=sum(1 for r in changed_results.values() if r.get("verdict") == "pass"),
                    changed_fail=len(changed_fail)),
        seconds=round(time.perf_counter() - t0, 2))
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf8")
    print("SUMMARY", json.dumps({k: v for k, v in summary.items() if k not in ("changed_results", "skipped")}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()