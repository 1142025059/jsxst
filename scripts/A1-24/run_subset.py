"""Run A1-23 pipeline on a subset of electronic_v3 tasks (default T01-T05)."""
import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJ = HERE.parents[1]
D24 = PROJ / "data/A1-24"


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


def tasks_for(rng):
    raw = json.loads((D24 / "tasks.json").read_text(encoding="utf8"))
    out = {}
    for k, v in raw.items():
        i = int(k)
        if rng[0] <= i <= rng[1]:
            out[i] = list(v)
    return out


def stage_ocr(tasks):
    m = load(PROJ / "scripts/A1-23/extract_qwen35_ocr.py", "ocr24")
    m.INPUT = D24 / "input"; m.OUT = D24 / "ocr_qwen35"; m.TASKS = tasks
    sys.argv = ["extract", "all"]
    print("=== OCR", sorted(tasks), flush=True); m.main()


def stage_candidates(tasks):
    m = load(PROJ / "scripts/A1-23/build_candidates_snap.py", "bcs24")
    m.INPUT = D24 / "input"; m.OUTBASE = D24; m.TASKS = tasks
    sys.argv = ["bcs", "--tag", "candidates"]
    print("=== candidates", sorted(tasks), flush=True); m.main()


def stage_group(tasks):
    m = load(PROJ / "scripts/A1-23/run_grouping.py", "rg24")
    m.DATA = D24; m.INPUT = D24 / "input"; m.CANDS = D24 / "candidates"; m.TASKS = tasks
    m.OUT_DIR = D24 / "group_prompt_v3"
    sys.argv = ["rg", "--live"]
    print("=== grouping", sorted(tasks), flush=True); m.main()


def stage_post(tasks):
    m = load(PROJ / "scripts/A1-23/postprocess_multi.py", "pm24")
    m.SRC = D24; m.INPUT = D24 / "input"; m.CANDS = D24 / "candidates"
    m.GROUP = D24 / "group_prompt_v3/predictions.json"; m.OUT = D24 / "group_prompt_v3_post_multi"
    print("=== postprocess", flush=True); m.main()


def subset_ref(tasks):
    ref = json.loads((D24 / "reference_source.json").read_text(encoding="utf8"))
    sub = dict(tasks=[t for t in ref["tasks"] if t["task"] in tasks])
    p = D24 / "_subset_ref.json"
    p.write_text(json.dumps(sub, ensure_ascii=False, indent=2), encoding="utf8")
    return p


def stage_eval(tasks):
    m = load(PROJ / "scripts/A1-23/evaluate.py", "ev24")
    m.BASE = D24; m.INPUT = D24 / "input"; m.REF_SRC = subset_ref(tasks)
    m.TASK_IMAGES = tasks
    sys.argv = ["ev", "--tag", "group_prompt_v3_post_multi"]
    print("=== evaluate", flush=True); m.main()


def stage_flags(tasks):
    m = load(HERE / "build_flags_evidence_v2.py", "bf24v2")
    m.REF_FILE = subset_ref(tasks)
    print("=== flags/evidence (full-question)", flush=True); m.main()


def stage_judge(tasks):
    m = load(PROJ / "scripts/A1-22/run_judge.py", "rj24")
    m.OUT = D24 / "judge"; m.EVID = D24 / "judge/evidence"; m.FLAGS = D24 / "flags.json"
    sys.argv = ["rj", "--live"]
    print("=== judge", flush=True); m.main()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default="1-5")
    ap.add_argument("--stage", default="all")
    args = ap.parse_args()
    a, b = [int(x) for x in args.tasks.split("-")] if "-" in args.tasks else (int(args.tasks), int(args.tasks))
    tasks = tasks_for((a, b))
    stages = ["ocr", "candidates", "group", "post", "eval", "flags", "judge"] if args.stage == "all" else [args.stage]
    fns = dict(ocr=stage_ocr, candidates=stage_candidates, group=stage_group, post=stage_post,
               eval=stage_eval, flags=stage_flags, judge=stage_judge)
    for s in stages:
        fns[s](tasks)


if __name__ == "__main__":
    main()
