"""A1-27: OCR + VLM pipeline (A1-25 rev2) + 扩框策略 + judge v2 (少量冗余允许).

Reuses A1-25 rev2 candidates and VLM grouping predictions (no re-OCR, no re-grouping):
only postprocess changes (fragment bbox expansion + keep residual figure ink fully
inside expanded bbox), then strict0 eval, flags/evidence, and judge v2.
Scope: T8 / T12 / T13 / T16 / T17 (98 questions, contains the 13 bad cases).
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
WORK = PROJ / "data/A1-27"
TASK_IDS = [8, 12, 13, 16, 17]
BAD13 = ["T8-Q1-0", "T8-Q3-0", "T8-Q4-0", "T8-Q13-0", "T12-Q1-0", "T12-Q3-0",
         "T13-Q1-0", "T13-Q3-0", "T13-Q5-0", "T16-Q13-0", "T16-Q14-0",
         "T17-Q6-0", "T17-Q14-0"]
TAG = "group_prompt_v3_post_multi_expand"


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def prepare(tasks_override=None):
    WORK.mkdir(parents=True, exist_ok=True)
    tasks = {ti: list(json.loads((D25 / "tasks.json").read_text(encoding="utf8"))[str(ti)]) for ti in TASK_IDS}
    (WORK / "tasks.json").write_text(json.dumps({str(k): v for k, v in tasks.items()}, ensure_ascii=False, indent=2), encoding="utf8")
    ref = json.loads((D25 / "reference_source.json").read_text(encoding="utf8"))
    sub = dict(tasks=[t for t in ref["tasks"] if t["task"] in TASK_IDS])
    assert [t["task"] for t in sub["tasks"]] == TASK_IDS
    (WORK / "reference_source.json").write_text(json.dumps(sub, ensure_ascii=False, indent=2), encoding="utf8")
    # reuse A1-25 rev2 candidates + grouping (unchanged) and OCR json
    if not (WORK / "candidates").exists():
        shutil.copytree(D25 / "candidates", WORK / "candidates")
    if not (WORK / "ocr_qwen35").exists():
        shutil.copytree(D25 / "ocr_qwen35", WORK / "ocr_qwen35")
    grp_dir = WORK / "group_prompt_v3"
    grp_dir.mkdir(exist_ok=True)
    for fn in ["predictions.json", "timing.json", "schema.json"]:
        src = D25 / "group_prompt_v3" / fn
        if src.exists() and not (grp_dir / fn).exists():
            shutil.copyfile(src, grp_dir / fn)
    print(f"prepared {WORK}", flush=True)
    return tasks


ALGO_FILES = ["crop_compose.py", "postprocess_expand.py", "build_flags_evidence.py", "run_judge_v2.py", "prompt_judge_v2.txt"]


def stage_freeze(tasks):
    fdir = HERE / "frozen"
    fdir.mkdir(exist_ok=True)
    files = {}
    for name in ALGO_FILES:
        src = HERE / name
        dst = fdir / name
        dst.write_bytes(src.read_bytes())
        files[name] = sha(src)
        files[f"frozen/{name}"] = sha(dst)
    for p, key in [(PROJ / "scripts/A1-11/build_candidates.py", "build_candidates_a11.py"),
                   (PROJ / "scripts/A1-23/build_candidates_snap.py", "build_candidates_snap_a1-23.py"),
                   (PROJ / "scripts/A1-06/split_images_v6.py", "split_images_v6.py"),
                   (PROJ / "scripts/A1-23/prompt_v3.txt", "prompt_v3.txt"),
                   (PROJ / "scripts/A1-23/evaluate.py", "evaluate_a1-23.py"),
                   (PROJ / "scripts/A1-24/build_flags_evidence_v2.py", "build_flags_evidence_v2_a1-24.py"),
                   (PROJ / "scripts/A1-25/build_candidates_nomerge.py", "build_candidates_nomerge_a1-25.py")]:
        files[key] = sha(p)
    fz = WORK / "freeze.json"
    fz.write_text(json.dumps(dict(experiment="A1-27", created_at=datetime.now().astimezone().isoformat(timespec="seconds"),
                                  variant="A1-25 rev2 (OCR+VLM, no line_merge, no residual attach) + fragment bbox expansion (EX=max(10,0.45f), EY=max(14,1.5f)) + keep residual figure ink inside expanded bbox + judge business v2",
                                  scope_tasks=TASK_IDS, bad13=BAD13, files=files),
                             ensure_ascii=False, indent=2), encoding="utf8")
    print("frozen", len(files), "files", flush=True)


def stage_post(tasks):
    m = load(HERE / "postprocess_expand.py", "pm27")
    m.SRC = WORK
    m.INPUT = INPUT
    m.CANDS = WORK / "candidates"
    m.GROUP = WORK / "group_prompt_v3/predictions.json"
    m.OUT = WORK / TAG
    print("=== postprocess (expand)", flush=True)
    m.main()


def stage_eval(tasks):
    m = load(PROJ / "scripts/A1-23/evaluate.py", "ev27")
    m.BASE = WORK
    m.INPUT = INPUT
    m.REF_SRC = WORK / "reference_source.json"
    m.TASK_IMAGES = tasks
    m._masks = {}
    sys.argv = ["ev", "--tag", TAG]
    print("=== evaluate", flush=True)
    m.main()


def stage_flags(tasks):
    m = load(HERE / "build_flags_evidence.py", "bf27")
    m.BASE_DIR = WORK
    m.TASKS_FILE = WORK / "tasks.json"
    m.INPUT_DIR = INPUT
    m.CANDS_DIR = WORK / "candidates"
    m.POST_DIR = WORK / TAG
    m.GROUP_FILE = WORK / "group_prompt_v3/predictions.json"
    m.REF_FILE = WORK / "reference_source.json"
    m.OUT_DIR = WORK
    m.EVID_DIR = WORK / "judge/evidence"
    print("=== flags/evidence (full-question)", flush=True)
    m.main()


def stage_judge(tasks):
    for p in [WORK / "judge/predictions.json"]:
        if p.exists():
            p.unlink()
    raw = WORK / "judge/raw"
    if raw.exists():
        shutil.rmtree(raw)
    m = load(HERE / "run_judge_v2.py", "rj27")
    m.OUT = WORK / "judge"
    m.EVID = WORK / "judge/evidence"
    m.FLAGS = WORK / "flags.json"
    sys.argv = ["rj27", "--live"]
    print("=== judge v2", flush=True)
    m.main()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all")
    args = ap.parse_args()
    tasks = prepare()
    stages = ["freeze", "post", "eval", "flags", "judge"] if args.stage == "all" else args.stage.split(",")
    fns = dict(freeze=stage_freeze, post=stage_post, eval=stage_eval, flags=stage_flags, judge=stage_judge)
    for s in stages:
        fns[s](tasks)


if __name__ == "__main__":
    main()