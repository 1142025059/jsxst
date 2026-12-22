"""A1-54 judge v2 on flags + T3 alias pairs."""
import argparse
import importlib.util
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
PROJ = HERE.parents[1]
D36 = PROJ / "data/A1-36"
D57 = PROJ / "data/A1-57" / "base"
D61 = PROJ / "data/A1-61" / "base"
D61B = PROJ / "data/A1-61" / "base_new20"


def load(p, n):
    s = importlib.util.spec_from_file_location(n, p)
    m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", choices=["reg", "test", "v6", "new10", "new20"], required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    base = D36 / "regression49" if args.base == "reg" else (D36 if args.base == "test" else (D57 if args.base == "v6" else (D61B if args.base == "new20" else D61)))
    stage = PROJ / "data/A1-64" / args.tag
    out_stage = PROJ / "data/A1-64" / args.tag
    flags = json.loads((out_stage / "flags/flags.json").read_text(encoding="utf8"))["flags"]
    rj = load(HERE / "run_judge_v2.py", f"rj49_{args.tag}")
    prompt = (HERE / "prompt_judge_v2.txt").read_text(encoding="utf8")
    key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    out_dir = out_stage / "judge"; out_dir.mkdir(parents=True, exist_ok=True)

    alias_rows = [r for r in flags if r["task"] == 3 and str(r["key"][0]).startswith("加试") or (r["task"] == 3 and int(r["key"][1]) == 1)]
    alias_ids = {f"T3-Q{r['key'][0]}-{r['key'][1]}" for r in alias_rows}
    regular = [r for r in flags if f"T{r['task']}-Q{r['key'][0]}-{r['key'][1]}" not in alias_ids]

    def judge_one(fl):
        cid = f"T{fl['task']}-Q{fl['key'][0]}-{fl['key'][1]}"
        ed = out_stage / "flags" / fl.get("evidence_dir", f"judge/evidence/{cid}")
        imgs = [ed / n for n in ("1_ref.jpg", "2_pred.jpg", "3_overview.jpg", "4_zoom.jpg")]
        if not all(p.exists() for p in imgs):
            return dict(case_id=cid, task=fl["task"], number=fl["key"][0], occurrence=fl["key"][1],
                        verdict="fail", category="evidence_missing", reason="evidence missing")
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
        rec = dict(case_id=cid, task=fl["task"], number=str(fl["key"][0]), occurrence=fl["key"][1],
                   flag=fl, verdict=obj.get("verdict") or "fail", category=obj.get("category") or "parse_error",
                   confidence=obj.get("confidence"), reason=obj.get("reason") or err,
                   seconds=(res or {}).get("seconds"))
        (out_dir / f"{cid}.json").write_text(json.dumps(dict(rec=rec, response=res, raw=obj, prompt=prompt), ensure_ascii=False, indent=2), encoding="utf8")
        print(f"JUDGE {cid}: {rec['verdict']} / {rec['category']} / {rec['reason']}", flush=True)
        return rec

    rows = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(judge_one, fl) for fl in regular]
        for f in as_completed(futs):
            rows.append(f.result())

    # T3 alias: ref 加试1..4 occ0 <-> pred Q1..4 occ1
    alias_res = []
    if args.base == "reg" and any(r["task"] == 3 for r in flags):
        group_doc = json.loads((stage / "group_think/predictions.json").read_text(encoding="utf8"))
        clean_doc = json.loads((stage / "clean/predictions.json").read_text(encoding="utf8"))
        ref_doc = json.loads((base / "reference_source.json").read_text(encoding="utf8"))
        tasks_map = json.loads((base / "tasks.json").read_text(encoding="utf8"))
        pred_t = next(t for t in clean_doc["tasks"] if t["task"] == 3)
        ref_t = next(t for t in ref_doc["tasks"] if t["task"] == 3)
        bf = load(HERE / "bfv2_stage.py", f"bfalias49_{args.tag}")
        cc = load(HERE / "crop_compose.py", f"ccalias49_{args.tag}")

        def occ(qs):
            o, c = {}, {}
            for q in qs:
                n = str(q["number"]); i = c.get(n, 0); c[n] = i + 1; o[(n, i)] = q
            return o
        pqm = occ(pred_t["questions"]); rqm = occ(ref_t["questions"])
        pages = [Image.open(base / "input" / fn).convert("RGB") for fn in tasks_map["3"]]
        alias_ev = out_dir / "alias_evidence"; alias_ev.mkdir(exist_ok=True)
        for k in range(1, 5):
            num = f"加试{k}"; cid = f"T3-Q{num}-0"
            rq = rqm.get((num, 0)); pq = pqm.get((str(k), 1))
            if not rq or not pq:
                rec = dict(case_id=cid, task=3, verdict="fail", category="alias_missing", reason=f"rq={bool(rq)} pq={bool(pq)}")
                alias_res.append(rec); continue
            d = alias_ev / cid; d.mkdir(exist_ok=True)
            rimg = cc.compose_fragments(pages, [dict(page=f["page"], bbox=[int(round(v)) for v in f["bbox"]]) for f in rq["fragments"]])
            rimg.save(d / "1_ref.jpg", quality=92)
            Image.open(stage / "clean" / pq["full_image"]).convert("RGB").save(d / "2_pred.jpg", quality=92)
            # pick page of first ref fragment
            pno = rq["fragments"][0]["page"]
            rgb = pages[pno - 1]; gray = np.array(rgb.convert("L")); m = gray < 170; H, W = m.shape
            def clip(b): return max(0, b[0]), max(0, b[1]), min(W, b[2]), min(H, b[3])
            rb = [clip([int(round(v)) for v in f["bbox"]]) for f in rq["fragments"] if f["page"] == pno]
            pb = [clip([int(round(v)) for v in f["bbox"]]) for f in pq["fragments"] if f["page"] == pno]
            R = np.zeros_like(m); P = np.zeros_like(m)
            for b in rb: R[b[1]:b[3], b[0]:b[2]] = 1
            for b in pb: P[b[1]:b[3], b[0]:b[2]] = 1
            miss = m & R & ~P; extra = m & P & ~R
            allb = [min([b[0] for b in rb + pb]), min([b[1] for b in rb + pb]), max([b[2] for b in rb + pb]), max([b[3] for b in rb + pb])]
            bf.overlay_multi(rgb, tuple(allb), rb, pb, miss, extra, target_w=1000, max_scale=2.0).save(d / "3_overview.jpg", quality=89, optimize=True)
            dm = miss | extra; ys, xs = np.where(dm)
            db = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1] if len(xs) else allb
            zc = (max(allb[0], db[0] - 90), max(allb[1], db[1] - 90), min(allb[2], db[2] + 90), min(allb[3], db[3] + 90))
            bf.overlay_multi(rgb, zc, rb, pb, miss, extra, target_w=1000, max_scale=6.0).save(d / "4_zoom.jpg", quality=90)
            imgs = [d / n for n in ("1_ref.jpg", "2_pred.jpg", "3_overview.jpg", "4_zoom.jpg")]
            obj = None; err = None; res = None
            for attempt in range(2):
                try:
                    res, cont = rj.call_api(prompt, imgs, key)
                    obj, err = rj.parse_verdict(cont) if cont else (None, res.get("error") or "empty")
                    if obj: break
                except Exception as e:
                    err = repr(e)
                time.sleep(1.5)
            obj = obj or {}
            rec = dict(case_id=cid, task=3, alias_pred=f"T3-Q{k}-1", verdict=obj.get("verdict") or "fail",
                       category=obj.get("category") or "parse_error", confidence=obj.get("confidence"),
                       reason=obj.get("reason") or err, seconds=(res or {}).get("seconds"))
            alias_res.append(rec)
            (out_dir / f"{cid}.json").write_text(json.dumps(dict(rec=rec, response=res, raw=obj), ensure_ascii=False, indent=2), encoding="utf8")
            print(f"ALIAS {cid}<->T3-Q{k}-1: {rec['verdict']} / {rec['category']} / {rec['reason']}", flush=True)

    all_rows = rows + alias_res
    ref_doc = json.loads((base / "reference_source.json").read_text(encoding="utf8"))
    pred_doc = json.loads((stage / "clean/predictions.json").read_text(encoding="utf8"))
    batch_ids = {t["task"] for t in pred_doc["tasks"]}
    n_ref = sum(len(t["questions"]) for t in ref_doc["tasks"] if t["task"] in batch_ids)
    fails = [r for r in all_rows if r["verdict"] != "pass"]
    summary = dict(tag=args.tag, base=args.base, tasks=sorted(batch_ids), n_ref=n_ref,
                   flags=len(flags), judged=len(rows), alias=len(alias_res),
                   passed=len(fails) == 0, fails=fails, n_pass=n_ref - len(fails),
                   rows=all_rows)
    (out_stage / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf8")
    print("SUMMARY", json.dumps({k: v for k, v in summary.items() if k not in ("fails", "rows")}, ensure_ascii=False), "fails", [f["case_id"] for f in fails], flush=True)


if __name__ == "__main__":
    main()








