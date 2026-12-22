import argparse, importlib.util, json, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJ = HERE.parents[1]
WORK = PROJ / "data/A1-35"
GROUP_DIR = WORK / "group_prompt_v3_2"
TAG = "group_prompt_v3_2_boundedblank_expand"
POST = WORK / TAG


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def stage_ocr():
    m = load(HERE / "extract_qwen35_ocr.py", "a132_ocr")
    m.INPUT = WORK / "input"
    m.OUT = WORK / "ocr_qwen35"
    m.TASKS = {int(k): v for k, v in json.loads((WORK / "tasks.json").read_text(encoding="utf8")).items()}
    sys.argv = ["extract_ocr", "all"]
    m.main()


def stage_candidates():
    m = load(HERE / "build_candidates_nomerge.py", "a132_cand")
    m.INPUT = WORK / "input"
    m.OUTBASE = WORK
    m.TASKS = {int(k): v for k, v in json.loads((WORK / "tasks.json").read_text(encoding="utf8")).items()}
    sys.argv = ["build_candidates", "--engine", "qwen3.5-ocr", "--tag", "candidates"]
    m.main()


def stage_group():
    m = load(HERE / "run_grouping_v32.py", "a132_group")
    m.DATA = WORK
    m.INPUT = WORK / "input"
    m.CANDS = WORK / "candidates"
    m.OUT_DIR = GROUP_DIR
    m.PROMPT_FILE = HERE / "frozen/prompt_v3_2.txt"
    m.SCHEMA_FILE = HERE / "frozen/schema.json"
    m.TASKS = {int(k): v for k, v in json.loads((WORK / "tasks.json").read_text(encoding="utf8")).items()}
    sys.argv = ["group", "--live"]
    m.main()


def stage_post():
    m = load(HERE / "postprocess_expand.py", "a132_post")
    m.SRC = WORK
    m.INPUT = WORK / "input"
    m.CANDS = WORK / "candidates"
    m.GROUP = GROUP_DIR / "predictions.json"
    m.OUT = POST
    m.main()


def stage_eval():
    m = load(HERE / "evaluate.py", "a132_eval")
    m.BASE = WORK
    m.INPUT = WORK / "input"
    m.REF_SRC = WORK / "reference_source.json"
    m.TASK_IMAGES = {int(k): v for k, v in json.loads((WORK / "tasks.json").read_text(encoding="utf8")).items()}
    sys.argv = ["ev", "--tag", TAG]
    m.main()


def stage_flags():
    m = load(HERE / "bfv2.py", "a132_bfv2")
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
    m = load(HERE / "run_judge_v2.py", "a132_judge")
    m.OUT = WORK / "judge"
    m.EVID = WORK / "judge/evidence"
    m.FLAGS = WORK / "flags.json"
    m.PROMPT_FILE = HERE / "prompt_judge_v2.txt"
    m.SCHEMA_FILE = PROJ / "scripts/A1-22/schema_judge.json"
    sys.argv = ["rj32", "--live"]
    m.main()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stages", nargs="+")
    a = ap.parse_args()
    for s in a.stages:
        print("=== STAGE", s, flush=True)
        globals()["stage_" + s]()
