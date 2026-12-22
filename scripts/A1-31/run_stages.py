import argparse, importlib.util, json, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJ = HERE.parents[1]
WORK = PROJ / "data/A1-31"
GROUP_DIR = WORK / "group_prompt_v3_2"
TAG = "group_prompt_v3_2_post_multi_expand"
POST = WORK / TAG


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def stage_post():
    m = load(HERE / "postprocess_expand.py", "a131_post")
    m.SRC = WORK
    m.INPUT = WORK / "input"
    m.CANDS = WORK / "candidates"
    m.GROUP = GROUP_DIR / "predictions.json"
    m.OUT = POST
    m.main()


def stage_eval():
    m = load(PROJ / "scripts/A1-23/evaluate.py", "a131_eval")
    m.BASE = WORK
    m.INPUT = WORK / "input"
    m.REF_SRC = WORK / "reference_source.json"
    m.TASK_IMAGES = {int(k): v for k, v in json.loads((WORK / "tasks.json").read_text(encoding="utf8")).items()}
    sys.argv = ["ev", "--tag", TAG]
    m.main()


def stage_flags():
    m = load(HERE / "bfv2.py", "a131_bfv2")
    m.BASE_DIR = WORK
    m.TASKS_FILE = WORK / "tasks.json"
    m.INPUT_DIR = WORK / "input"
    m.CANDS_DIR = WORK / "candidates"
    m.POST_DIR = POST
    m.GROUP_FILE = GROUP_DIR / "predictions.json"
    m.REF_FILE = WORK / "reference_source.json"
    m.OUT_DIR = WORK
    m.EVID_DIR = WORK / "judge/evidence"
    m.main()


def stage_judge():
    m = load(PROJ / "scripts/A1-29/run_judge_v2.py", "a131_judge")
    m.OUT = WORK / "judge"
    m.EVID = WORK / "judge/evidence"
    m.FLAGS = WORK / "flags.json"
    sys.argv = ["rj31", "--live"]
    m.main()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stages", nargs="+")
    a = ap.parse_args()
    for s in a.stages:
        print("=== STAGE", s, flush=True)
        globals()["stage_" + s]()