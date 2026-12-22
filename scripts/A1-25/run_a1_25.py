"""A1-25: quick verification of two fixes on the 5 tasks holding the 13 judge-fail cases.

Fix 1: candidate blocks WITHOUT `line_merge` (every OCR line is its own block; VLM groups
       lines directly).
Fix 2: multi-fragment composition stacks pieces directly below each other
       (y_next = height_so_far + local y) instead of same-page absolute offsets.
Scope: T8 / T12 / T13 / T16 / T17 (13 bad cases: T8-Q1/Q3/Q4/Q13, T12-Q1/Q3,
T13-Q1/Q3/Q5, T16-Q13/Q14, T17-Q6/Q14). No regression on other tasks.
OCR outputs are reused (copied) from data/A1-24/test_t06_t20/ocr_qwen35 (same engine,
same images; OCR is not re-run). Everything is written under data/A1-25/.
"""
import argparse
import hashlib
import importlib.util
import json
import shutil
import sys
from datetime import datetime
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
PROJ = HERE.parents[1]
D24 = PROJ / "data/A1-24"
SRC_WORK = D24 / "test_t06_t20"
INPUT = D24 / "input"
WORK = PROJ / "data/A1-25"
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
    raw = json.loads((SRC_WORK / "tasks.json").read_text(encoding="utf8"))
    tasks = {ti: list(raw[str(ti)]) for ti in TASK_IDS}
    (WORK / "tasks.json").write_text(json.dumps({str(k): v for k, v in tasks.items()}, ensure_ascii=False, indent=2), encoding="utf8")
    ref = json.loads((SRC_WORK / "reference_source.json").read_text(encoding="utf8"))
    sub = dict(tasks=[t for t in ref["tasks"] if t["task"] in tasks])
    assert [t["task"] for t in sub["tasks"]] == TASK_IDS, [t["task"] for t in sub["tasks"]]
    (WORK / "reference_source.json").write_text(json.dumps(sub, ensure_ascii=False, indent=2), encoding="utf8")
    ocr_src = SRC_WORK / "ocr_qwen35"
    ocr_dst = WORK / "ocr_qwen35"
    ocr_dst.mkdir(parents=True, exist_ok=True)
    n = 0
    for ti, imgs in tasks.items():
        for pi in range(1, len(imgs) + 1):
            fn = f"t{ti}_p{pi}_loc.json"
            shutil.copyfile(ocr_src / fn, ocr_dst / fn)
            n += 1
    # per-task OCR summary subset (for the report)
    rows_all = json.loads((ocr_src / "summary.json").read_text(encoding="utf8"))["rows"]
    rows = [r for r in rows_all if r.get("task") in tasks]
    if rows:
        (ocr_dst / "summary.json").write_text(json.dumps(dict(rows=rows, reused_from=str(ocr_src)), ensure_ascii=False, indent=2), encoding="utf8")
    print(f"prepared tasks={TASK_IDS} ocr_pages_copied={n}", flush=True)
    return tasks


ALGO_FILES = ["crop_compose.py", "build_candidates_nomerge.py", "postprocess_multi.py", "build_flags_evidence.py"]


def stage_freeze(tasks):
    fdir = HERE / "frozen"
    fdir.mkdir(exist_ok=True)
    files = {}
    for name in ALGO_FILES:
        src = HERE / name; dst = fdir / name
        # rev2 (2026-12-20): residual-ink attach removed -> refresh frozen copies
        dst.write_bytes(src.read_bytes())
        files[name] = sha(src)
        files[f"frozen/{name}"] = sha(dst)
    for p, key in [(PROJ / "scripts/A1-11/build_candidates.py", "build_candidates_a11.py"),
                   (PROJ / "scripts/A1-23/build_candidates_snap.py", "build_candidates_snap_a1-23.py"),
                   (PROJ / "scripts/A1-06/split_images_v6.py", "split_images_v6.py"),
                   (PROJ / "scripts/A1-23/run_grouping.py", "run_grouping_a1-23.py"),
                   (PROJ / "scripts/A1-23/prompt_v3.txt", "prompt_v3.txt"),
                   (PROJ / "scripts/A1-23/schema.json", "schema_a1-23.json"),
                   (PROJ / "scripts/A1-23/postprocess_multi.py", "postprocess_multi_a1-23.py"),
                   (PROJ / "scripts/A1-23/evaluate.py", "evaluate_a1-23.py"),
                   (PROJ / "scripts/A1-24/build_flags_evidence_v2.py", "build_flags_evidence_v2_a1-24.py"),
                   (PROJ / "scripts/A1-22/run_judge.py", "run_judge_a1-22.py"),
                   (PROJ / "scripts/A1-22/prompt_judge.txt", "prompt_judge_a1-22.txt")]:
        files[key] = sha(p)
    fz = WORK / "freeze.json"
    fz.write_text(json.dumps(dict(experiment="A1-25", created_at=datetime.now().astimezone().isoformat(timespec="seconds"),
                                  revision="rev2", variant="no_line_merge + no_residual_attach(vlm resolves small residual blocks) + compact_fragment_stack",
                                  scope_tasks=TASK_IDS, bad13=BAD13, files=files),
                             ensure_ascii=False, indent=2), encoding="utf8")
    print("frozen", len(files), "files", flush=True)


def stage_candidates(tasks):
    m = load(HERE / "build_candidates_nomerge.py", "bcn25")
    m.INPUT = INPUT
    m.OUTBASE = WORK
    m.TASKS = tasks
    sys.argv = ["bcn", "--tag", "candidates"]
    print("=== candidates (no line_merge)", sorted(tasks), flush=True)
    m.main()


def stage_group(tasks):
    m = load(PROJ / "scripts/A1-23/run_grouping.py", "rg25")
    m.DATA = WORK
    m.INPUT = INPUT
    m.CANDS = WORK / "candidates"
    m.TASKS = tasks
    m.OUT_DIR = WORK / "group_prompt_v3"
    sys.argv = ["rg", "--live"]
    print("=== grouping", sorted(tasks), flush=True)
    m.main()


def stage_post(tasks):
    m = load(HERE / "postprocess_multi.py", "pm25")
    m.SRC = WORK
    m.INPUT = INPUT
    m.CANDS = WORK / "candidates"
    m.GROUP = WORK / "group_prompt_v3/predictions.json"
    m.OUT = WORK / "group_prompt_v3_post_multi"
    print("=== postprocess (compact stack)", flush=True)
    m.main()


def stage_eval(tasks):
    m = load(PROJ / "scripts/A1-23/evaluate.py", "ev25")
    m.BASE = WORK
    m.INPUT = INPUT
    m.REF_SRC = WORK / "reference_source.json"
    m.TASK_IMAGES = tasks
    m._masks = {}
    sys.argv = ["ev", "--tag", "group_prompt_v3_post_multi"]
    print("=== evaluate", flush=True)
    m.main()


def stage_flags(tasks):
    m = load(HERE / "build_flags_evidence.py", "bf25")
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
    m = load(PROJ / "scripts/A1-22/run_judge.py", "rj25")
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
    stages = ["freeze", "candidates", "group", "post", "eval", "flags", "judge"] if args.stage == "all" else args.stage.split(",")
    fns = dict(freeze=stage_freeze, candidates=stage_candidates, group=stage_group, post=stage_post,
               eval=stage_eval, flags=stage_flags, judge=stage_judge)
    for s in stages:
        fns[s](tasks)


if __name__ == "__main__":
    main()