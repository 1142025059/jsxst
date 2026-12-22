import importlib.util, json, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJ = HERE.parents[1]
BASE = PROJ / "data/A1-36/regression49"
TAG = "group_prompt_v3_2_boundedblank_expand"
POST = BASE / TAG


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def post():
    m = load(HERE / "postprocess_expand.py", "post49")
    m.SRC = BASE
    m.INPUT = BASE / "input"
    m.CANDS = BASE / "candidates"
    m.GROUP = BASE / "group_prompt_v3_2/predictions.json"
    m.OUT = POST
    m.main()


def evaluate():
    m = load(HERE / "evaluate.py", "eval49")
    m.BASE = BASE
    m.INPUT = BASE / "input"
    m.REF_SRC = BASE / "reference_source.json"
    m.TASK_IMAGES = {int(k): v for k, v in json.loads((BASE / "tasks.json").read_text(encoding="utf8")).items()}
    sys.argv = ["ev", "--tag", TAG]
    m.main()


def flags():
    m = load(HERE / "bfv2.py", "bfv49")
    m.BASE_DIR = BASE
    m.TASKS_FILE = BASE / "tasks.json"
    m.INPUT_DIR = BASE / "input"
    m.CANDS_DIR = BASE / "candidates"
    m.POST_DIR = POST
    m.GROUP_FILE = BASE / "group_prompt_v3_2/predictions.json"
    m.REF_FILE = BASE / "reference_source.json"
    m.OUT_DIR = BASE
    m.EVID_DIR = BASE / "judge/evidence"
    m.main()


def judge():
    m = load(HERE / "run_judge_v2.py", "judge49")
    m.OUT = BASE / "judge"
    m.EVID = BASE / "judge/evidence"
    m.FLAGS = BASE / "flags.json"
    m.PROMPT_FILE = HERE / "prompt_judge_v2.txt"
    m.SCHEMA_FILE = PROJ / "scripts/A1-22/schema_judge.json"
    sys.argv = ["rj49", "--live"]
    m.main()


if __name__ == "__main__":
    for s in sys.argv[1:]:
        print("=== REG49", s, flush=True)
        globals()[s]()