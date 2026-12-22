"""A1-24: run the frozen A1-23/A1-24 pipeline on the remaining electronic_v3 test tasks (T06-T20).

Work is isolated under data/A1-24/test_t06_t20 so that the earlier T01-T05 artifacts
(kept directly under data/A1-24/) are untouched. Inference stages (OCR / candidates /
grouping / postprocess) read only original images + the task->image mapping; reference
labels are opened only in the evaluation / flags stages.
"""
import argparse
import importlib.util
import json
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJ = HERE.parents[1]
D24 = PROJ / "data/A1-24"
WORK = D24 / "test_t06_t20"
INPUT = D24 / "input"
TASK_RANGE = (6, 20)


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def prepare():
    WORK.mkdir(parents=True, exist_ok=True)
    raw = json.loads((D24 / "tasks.json").read_text(encoding="utf8"))
    tasks = {int(k): list(v) for k, v in raw.items() if TASK_RANGE[0] <= int(k) <= TASK_RANGE[1]}
    (WORK / "tasks.json").write_text(json.dumps({str(k): v for k, v in tasks.items()}, ensure_ascii=False, indent=2), encoding="utf8")
    ref = json.loads((D24 / "reference_source.json").read_text(encoding="utf8"))
    sub = dict(tasks=[t for t in ref["tasks"] if t["task"] in tasks])
    (WORK / "reference_source.json").write_text(json.dumps(sub, ensure_ascii=False, indent=2), encoding="utf8")
    return tasks


def stage_ocr(tasks):
    m = load(PROJ / "scripts/A1-23/extract_qwen35_ocr.py", "ocr24r")
    m.INPUT = INPUT
    m.OUT = WORK / "ocr_qwen35"
    m.TASKS = tasks
    sys.argv = ["extract", "all"]
    print("=== OCR", sorted(tasks), flush=True)
    m.main()


def stage_candidates(tasks):
    m = load(PROJ / "scripts/A1-23/build_candidates_snap.py", "bcs24r")
    m.INPUT = INPUT
    m.OUTBASE = WORK
    m.TASKS = tasks
    sys.argv = ["bcs", "--tag", "candidates"]
    print("=== candidates", sorted(tasks), flush=True)
    m.main()


def stage_group(tasks):
    m = load(PROJ / "scripts/A1-23/run_grouping.py", "rg24r")
    m.DATA = WORK
    m.INPUT = INPUT
    m.CANDS = WORK / "candidates"
    m.TASKS = tasks
    m.OUT_DIR = WORK / "group_prompt_v3"
    sys.argv = ["rg", "--live"]
    print("=== grouping", sorted(tasks), flush=True)
    m.main()


def stage_post(tasks):
    m = load(PROJ / "scripts/A1-23/postprocess_multi.py", "pm24r")
    m.SRC = WORK
    m.INPUT = INPUT
    m.CANDS = WORK / "candidates"
    m.GROUP = WORK / "group_prompt_v3/predictions.json"
    m.OUT = WORK / "group_prompt_v3_post_multi"
    print("=== postprocess", flush=True)
    m.main()


def stage_eval(tasks):
    m = load(PROJ / "scripts/A1-23/evaluate.py", "ev24r")
    m.BASE = WORK
    m.INPUT = INPUT
    m.REF_SRC = WORK / "reference_source.json"
    m.TASK_IMAGES = tasks
    sys.argv = ["ev", "--tag", "group_prompt_v3_post_multi"]
    print("=== evaluate", flush=True)
    m.main()


def stage_flags(tasks):
    m = load(HERE / "build_flags_evidence_v2.py", "bf24r")
    m.BASE_DIR = WORK
    m.TASKS_FILE = WORK / "tasks.json"
    m.INPUT_DIR = INPUT
    m.CANDS_DIR = WORK / "candidates"
    m.POST_DIR = WORK / "group_prompt_v3_post_multi"
    m.GROUP_FILE = WORK / "group_prompt_v3/predictions.json"
    m.REF_FILE = WORK / "reference_source.json"
    m.OUT_DIR = WORK
    m.EVID_DIR = WORK / "judge/evidence"
    print("=== flags/evidence (full-question)", flush=True)
    m.main()


def stage_judge(tasks):
    jp = WORK / "judge/predictions.json"
    if jp.exists():
        jp.unlink()
    raw = WORK / "judge/raw"
    if raw.exists():
        shutil.rmtree(raw)
    m = load(PROJ / "scripts/A1-22/run_judge.py", "rj24r")
    m.OUT = WORK / "judge"
    m.EVID = WORK / "judge/evidence"
    m.FLAGS = WORK / "flags.json"
    sys.argv = ["rj", "--live"]
    print("=== judge", flush=True)
    m.main()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all")
    args = ap.parse_args()
    tasks = prepare()
    stages = ["ocr", "candidates", "group", "post", "eval", "flags", "judge"] if args.stage == "all" else args.stage.split(",")
    fns = dict(ocr=stage_ocr, candidates=stage_candidates, group=stage_group, post=stage_post,
               eval=stage_eval, flags=stage_flags, judge=stage_judge)
    for s in stages:
        fns[s](tasks)


if __name__ == "__main__":
    main()