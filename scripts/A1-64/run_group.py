"""A1-55: first-pass thinking VLM grouping on a batch of tasks (with pseudo-figure filter)."""
import argparse
import importlib.util
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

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
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()
    base = D36 / "regression49" if args.base == "reg" else (D36 if args.base == "test" else (D57 if args.base == "v6" else (D61B if args.base == "new20" else D61)))
    tasks_req = [int(x) for x in args.tasks.split(",") if x.strip()]
    out = PROJ / "data/A1-62" / args.tag / "group_think"
    out.mkdir(parents=True, exist_ok=True)
    tasks_map = json.loads((base / "tasks.json").read_text(encoding="utf8"))
    cf = load(HERE / "candidate_filter.py", f"cf55_{args.tag}")
    rg = load(HERE / "run_grouping_v32.py", f"rg49_{args.tag}")
    rg.PROMPT_FILE = HERE / "prompt_v3_2.txt"
    rg.SCHEMA_FILE = HERE / "schema.json"
    rg.PARAMS = {"thinking": {"type": "enabled"}}
    rg.MAX_TOKENS = 8192
    key = os.environ.get("DEEPSEEK_API_KEY", "").strip()

    def run_task(ti):
        images = tasks_map[str(ti)]
        doc, dropped = cf.load_filtered_blocks(base / "candidates", ti, base / "input", images)
        blocks = doc["blocks"]
        if dropped:
            print(f"[filter] T{ti} dropped {[(d['id'], d['area_ratio'], d['text_blocks'], d['text_chars']) for d in dropped]}", flush=True)
        bids = {b["id"] for b in blocks}
        annotated = [base / f"candidates/t{ti}/page{pi}_annot.jpg" for pi in range(1, len(images) + 1)]
        prompt = rg.build_prompt(ti, blocks, images)
        t0 = time.perf_counter(); last = None
        for attempt in range(2):
            res, text = rg.call_api(prompt, annotated, key)
            if res.get("status") == 200 and text:
                parsed, errs, missing = rg.parse_grouping(text, bids)
                if parsed and not errs:
                    rec = dict(task=ti, images=images, grouping=parsed, response=res, prompt=prompt,
                               seconds=round(time.perf_counter() - t0, 3))
                    (out / f"t{ti}.json").write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf8")
                    print(f"[group] T{ti} ok qs={len(parsed['questions'])} sec={res.get('seconds')}", flush=True)
                    return rec
                last = f"parse errs={errs[:3]} missing={len(missing or [])}"
            else:
                last = f"status={res.get('status')} err={res.get('error')}"
            time.sleep(1.5)
        raise RuntimeError(f"T{ti} group failed: {last}")

    recs = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(run_task, ti): ti for ti in tasks_req}
        for fut in as_completed(futs):
            recs.append(fut.result())
    recs.sort(key=lambda r: r["task"])
    doc = dict(experiment="A1-55", variant="group_think", created_at=datetime.now().astimezone().isoformat(timespec="seconds"),
               model="deepseek-flash", params={"thinking": {"type": "enabled"}},
               tasks=[dict(task=r["task"], images=r["images"], grouping=r["grouping"]) for r in recs])
    (out / "predictions.json").write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf8")
    print("GROUP DONE", [r["task"] for r in recs], flush=True)


if __name__ == "__main__":
    main()






