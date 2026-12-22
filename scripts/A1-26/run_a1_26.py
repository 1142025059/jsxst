"""A1-26: connected-component analysis + rules + VLM grouping (NO OCR) experiment.

Scope: same 5 tasks holding the 13 A1-24 judge-fail cases (T8/T12/T13/T16/T17).
Pipeline:
  1. candidates: build_candidates_cc.py -- ink mask -> connected components -> rule
     classification (noise/hr/vr/big/glyph) -> rectangular dilation clustering ->
     text-line blocks + figure blocks (no OCR text, no OCR bbox).
  2. grouping : deepseek-flash with prompt_v3_cc.txt (image-driven, block list w/o text).
  3. post     : A1-25 compact fragment stacking + blank illegal ink.
  4. eval     : A1-23 strict-0 evaluate + A1-25 flags/evidence (1_ref/2_pred/3_overview/4_zoom).
  5. judge    : deepseek-flash with prompt_judge_v2.txt (business criterion: minor extra
     content / noise allowed if it does not affect solving; fail on truncation / missing
     element / large extraneous content incl. an extra figure or question).
Everything is written under data/A1-26/.
"""
import argparse
import hashlib
import importlib.util
import json
import shutil
import sys
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJ = HERE.parents[1]
D25 = PROJ / "data/A1-25"
INPUT = PROJ / "data/A1-24/input"
WORK = PROJ / "data/A1-26"
TASK_IDS = [8, 12, 13, 16, 17]
BAD13 = ["T8-Q1-0", "T8-Q3-0", "T8-Q4-0", "T8-Q13-0", "T12-Q1-0", "T12-Q3-0",
         "T13-Q1-0", "T13-Q3-0", "T13-Q5-0", "T16-Q13-0", "T16-Q14-0",
         "T17-Q6-0", "T17-Q14-0"]


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def prepare():
    WORK.mkdir(parents=True, exist_ok=True)
    tasks = json.loads((D25 / "tasks.json").read_text(encoding="utf8"))
    (WORK / "tasks.json").write_text(json.dumps(tasks, ensure_ascii=False, indent=2), encoding="utf8")
    shutil.copyfile(D25 / "reference_source.json", WORK / "reference_source.json")
    tasks = {int(k): v for k, v in tasks.items()}
    print(f"prepared tasks={TASK_IDS}", flush=True)
    return tasks


ALGO_FILES = ["build_candidates_cc.py", "prompt_v3_cc.txt", "run_grouping_cc.py", "build_flags_evidence.py", "prompt_judge_v2.txt", "run_judge_v2.py"]


def stage_freeze(tasks):
    fdir = HERE / "frozen"
    fdir.mkdir(exist_ok=True)
    files = {}
    for name in ALGO_FILES:
        src = HERE / name; dst = fdir / name
        dst.write_bytes(src.read_bytes())
        files[name] = sha(src)
        files[f"frozen/{name}"] = sha(dst)
    for p, key in [(PROJ / "scripts/A1-06/split_images_v6.py", "split_images_v6.py"),
                   (PROJ / "scripts/A1-23/run_grouping.py", "run_grouping_a1-23.py"),
                   (PROJ / "scripts/A1-23/schema.json", "schema_a1-23.json"),
                   (PROJ / "scripts/A1-23/postprocess_multi.py", "postprocess_multi_a1-23.py"),
                   (PROJ / "scripts/A1-25/crop_compose.py", "crop_compose_a1-25.py"),
                   (PROJ / "scripts/A1-25/postprocess_multi.py", "postprocess_multi_a1-25.py"),
                   (PROJ / "scripts/A1-23/evaluate.py", "evaluate_a1-23.py"),
                   (PROJ / "scripts/A1-25/build_flags_evidence.py", "build_flags_evidence_a1-25.py"),
                   (PROJ / "scripts/A1-24/build_flags_evidence_v2.py", "build_flags_evidence_v2_a1-24.py"),
                   (PROJ / "scripts/A1-22/schema_judge.json", "schema_judge_a1-22.json")]:
        files[key] = sha(p)
    fz = WORK / "freeze.json"
    fz.write_text(json.dumps(dict(experiment="A1-26", created_at=datetime.now().astimezone().isoformat(timespec="seconds"),
                                  variant="cc_rules_candidates(no OCR) + compact_fragment_stack + judge_business_v2",
                                  scope_tasks=TASK_IDS, bad13=BAD13, files=files),
                             ensure_ascii=False, indent=2), encoding="utf8")
    print("frozen", len(files), "files", flush=True)


def stage_candidates(tasks):
    m = load(HERE / "build_candidates_cc.py", "bccc26")
    m.INPUT = INPUT
    m.OUTBASE = WORK
    m.TASKS = tasks
    sys.argv = ["bccc", "--tag", "candidates"]
    print("=== candidates (CC + rules, no OCR)", sorted(tasks), flush=True)
    m.main()


def table_text_cc(blocks):
    lines = []
    for b in blocks:
        kind = "图" if b["kind"] == "figure" else "文"
        lines.append(f"{b['id']} | p{b['page']} c{b['column']} | {kind} | [{b['x0']},{b['y0']},{b['x1']},{b['y1']}]")
    return "\n".join(lines)


def stage_group(tasks):
    m = load(HERE / "run_grouping_cc.py", "rg26")
    m.INPUT = INPUT
    m.WORK = WORK
    m.OUT_DIR = WORK / "group_prompt_v3"
    m.PROMPT_FILE = HERE / "prompt_v3_cc.txt"
    m.SCHEMA_FILE = PROJ / "scripts/A1-23/schema.json"
    sys.argv = ["rg", "--live"]
    print("=== grouping (image-driven, no OCR text)", sorted(tasks), flush=True)
    m.main()


def stage_post(tasks):
    m = load(PROJ / "scripts/A1-25/postprocess_multi.py", "pm26")
    m.SRC = WORK
    m.INPUT = INPUT
    m.CANDS = WORK / "candidates"
    m.GROUP = WORK / "group_prompt_v3/predictions.json"
    m.OUT = WORK / "group_prompt_v3_post_multi"
    print("=== postprocess (compact stack)", flush=True)
    m.main()


def stage_eval(tasks):
    m = load(PROJ / "scripts/A1-23/evaluate.py", "ev26")
    m.BASE = WORK
    m.INPUT = INPUT
    m.REF_SRC = WORK / "reference_source.json"
    m.TASK_IMAGES = tasks
    m._masks = {}
    sys.argv = ["ev", "--tag", "group_prompt_v3_post_multi"]
    print("=== evaluate", flush=True)
    m.main()


def stage_flags(tasks):
    m = load(HERE / "build_flags_evidence.py", "bf26")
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
    m = load(HERE / "run_judge_v2.py", "rj26")
    m.OUT = WORK / "judge"
    m.EVID = WORK / "judge/evidence"
    m.FLAGS = WORK / "flags.json"
    m.PROMPT_FILE = HERE / "prompt_judge_v2.txt"
    m.SCHEMA_FILE = PROJ / "scripts/A1-22/schema_judge.json"
    sys.argv = ["rj", "--live"]
    print("=== judge (business v2)", flush=True)
    m.main()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all")
    args = ap.parse_args()
    tasks = prepare()
    stages = ["freeze", "candidates", "group", "post", "eval", "flags", "judge"] if args.stage == "all" else args.stage.split(",")
    fns = dict(freeze=stage_freeze, candidates=stage_candidates, group=stage_group, post=stage_post,
               eval=stage_eval, flags=stage_flags, judge=stage_judge)
    for s in stages:
        fns[s](tasks)


if __name__ == "__main__":
    main()