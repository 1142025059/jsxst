"""A1-29 full 39-Task regression stages after grouping:
post (modified expand rule) -> eval -> flags/evidence -> judge v2.
"""
import argparse
import importlib.util
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJ = HERE.parents[1]
WORK = PROJ / "data/A1-29"
INPUT = WORK / "input"
TAG = "group_prompt_v3_1_post_multi_expand"
GROUP_DIR = "group_prompt_v3_1"


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def tasks():
    import json
    return {int(k): v for k, v in json.loads((WORK / "tasks.json").read_text(encoding="utf8")).items()}


def stage_post():
    m = load(HERE / "postprocess_expand.py", "pm29")
    m.SRC = WORK; m.INPUT = INPUT; m.CANDS = WORK / "candidates"
    m.GROUP = WORK / GROUP_DIR / "predictions.json"
    m.OUT = WORK / TAG
    print("=== postprocess expand", flush=True)
    m.main()


def stage_eval():
    m = load(PROJ / "scripts/A1-23/evaluate.py", "ev29")
    m.BASE = WORK; m.INPUT = INPUT; m.REF_SRC = WORK / "reference_source.json"
    m.TASK_IMAGES = tasks(); m._masks = {}
    m.__dict__["TAG"] = TAG
    import sys
    sys.argv = ["ev", "--tag", TAG]
    print("=== evaluate", flush=True)
    m.main()


def stage_flags():
    m = load(HERE / "build_flags_evidence.py", "bf29")
    m.BASE_DIR = WORK; m.TASKS_FILE = WORK / "tasks.json"; m.INPUT_DIR = INPUT
    m.CANDS_DIR = WORK / "candidates"
    m.POST_DIR = WORK / TAG
    m.GROUP_FILE = WORK / GROUP_DIR / "predictions.json"
    m.REF_FILE = WORK / "reference_source.json"
    m.OUT_DIR = WORK; m.EVID_DIR = WORK / "judge/evidence"
    print("=== flags/evidence", flush=True)
    m.main()


def stage_judge():
    m = load(HERE / "run_judge_v2.py", "rj29")
    m.OUT = WORK / "judge"; m.EVID = WORK / "judge/evidence"; m.FLAGS = WORK / "flags.json"
    import sys
    sys.argv = ["rj29", "--live"]
    print("=== judge v2", flush=True)
    m.main()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True)
    args = ap.parse_args()
    {"post": stage_post, "eval": stage_eval, "flags": stage_flags, "judge": stage_judge}[args.stage]()