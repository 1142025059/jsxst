"""A1-48: first-pass VLM grouping with thinking enabled on T3/T9."""
import importlib.util
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJ = HERE.parents[1]
DATA = PROJ / "data/A1-36"
CANDS = DATA / "candidates"
TASKS = [3, 9]
OUT = PROJ / "data/A1-48/group_think"


def load(p, n):
    s = importlib.util.spec_from_file_location(n, p)
    m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rg = load(HERE / "run_grouping_v32.py", "rg48")
    rg.PROMPT_FILE = HERE / "prompt_v3_2.txt"
    rg.SCHEMA_FILE = HERE / "schema.json"
    rg.PARAMS = {"thinking": {"type": "enabled"}}
    rg.MAX_TOKENS = 8192
    key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    tasks_map = json.loads((PROJ / "data/A1-36/tasks.json").read_text(encoding="utf8"))
    tasks = []
    for ti in TASKS:
        images = tasks_map[str(ti)]
        blocks = json.loads((CANDS / f"t{ti}/blocks.json").read_text(encoding="utf8"))["blocks"]
        bids = {b["id"] for b in blocks}
        annotated = [CANDS / f"t{ti}/page{pi}_annot.jpg" for pi in range(1, len(images) + 1)]
        prompt = rg.build_prompt(ti, blocks, images)
        print("GROUP thinking", ti, "images", len(annotated), flush=True)
        t0 = time.perf_counter()
        res, text = rg.call_api(prompt, annotated, key)
        print(" status", res.get("status"), "finish", res.get("finish"), "sec", res.get("seconds"), flush=True)
        if res.get("status") != 200 or not text:
            print(" ERROR", json.dumps(res, ensure_ascii=False)[:500], flush=True)
            raise SystemExit(1)
        parsed, errs, missing = rg.parse_grouping(text, bids)
        print(" parse errs", errs, "missing", len(missing or []), "questions", len((parsed or {}).get("questions", [])), flush=True)
        if errs or not parsed:
            print(" RAW", text[:500], flush=True)
            raise SystemExit(2)
        rec = dict(task=ti, images=images, grouping=parsed,
                   response=res, prompt=prompt, seconds=round(time.perf_counter() - t0, 3))
        (OUT / f"t{ti}.json").write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf8")
        tasks.append(dict(task=ti, images=images, grouping=parsed))
        print(" q1/q13", [(q["number"], q["block_ids"]) for q in parsed["questions"] if str(q["number"]) in ("1", "13", "14")], flush=True)
    doc = dict(experiment="A1-48", variant="group_think", created_at=datetime.now().astimezone().isoformat(timespec="seconds"),
               model="deepseek-flash", params={"thinking": {"type": "enabled"}}, tasks=tasks)
    (OUT / "predictions.json").write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()