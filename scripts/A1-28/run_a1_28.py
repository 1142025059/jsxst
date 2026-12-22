"""A1-28: full 39-Task regression of the A1-27 pipeline (OCR + VLM + 扩框 + judge v2).

Datasets merged (task ids renumbered to avoid collisions):
  new 1..9   = validation v1 (electronic_v1, 9 tasks, source data/A1-21)
  new 10..19 = validation v2 (electronic_v2, 10 tasks, source data/A1-22)
  new 20..39 = test electronic_v3 (20 tasks, source data/A1-24 root T1-5 + test_t06_t20 T6-20)
Total 39 tasks / 115 pages / 794 questions. OCR outputs are REUSED from the source
folders (not re-run). Stages: prepare, freeze, candidates, group (VLM live), post
(expand), eval, flags, judge (VLM live).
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
DATA = PROJ / "data"
WORK = DATA / "A1-28"
INPUT = WORK / "input"
TASKS: dict = {}


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def prepare():
    if WORK.exists() and (WORK / "tasks.json").exists():
        print("prepare: exists", WORK, flush=True)
        return json.loads((WORK / "tasks.json").read_text(encoding="utf8"))
    WORK.mkdir(parents=True, exist_ok=True)
    (WORK / "input").mkdir(exist_ok=True)
    (WORK / "ocr_qwen35").mkdir(exist_ok=True)
    tasks, refs, tmap = {}, [], []
    # ---- val v1 (A1-21, T1..9)
    v1 = DATA / "A1-21"
    r1 = json.loads((v1 / "reference_source.json").read_text(encoding="utf8"))
    for t in r1["tasks"]:
        oi = t["task"]; nid = oi
        imgs0 = json.loads((v1 / "candidates" / f"t{oi}" / "blocks.json").read_text(encoding="utf8"))["images"]
        imgs = []
        for pi, fn in enumerate(imgs0, 1):
            dst = f"v1__{fn}"
            shutil.copyfile(v1 / "input" / fn, INPUT / dst)
            shutil.copyfile(v1 / "ocr_qwen35" / f"t{oi}_p{pi}_loc.json", WORK / "ocr_qwen35" / f"t{nid}_p{pi}_loc.json")
            imgs.append(dst)
        tasks[str(nid)] = imgs
        refs.append(dict(task=nid, source_id=t.get("source_id"), questions=t["questions"]))
        tmap.append(dict(task=nid, dataset="val_v1", orig_task=oi, name=f"val_v1-T{oi:02d}", pages=len(imgs)))
    # ---- val v2 (A1-22, T1..10)
    v2 = DATA / "A1-22"
    r2 = json.loads((v2 / "reference_source.json").read_text(encoding="utf8"))
    t2 = json.loads((v2 / "tasks.json").read_text(encoding="utf8"))
    for t in r2["tasks"]:
        oi = t["task"]; nid = 9 + oi
        imgs = []
        for pi, fn in enumerate(t2[str(oi)], 1):
            dst = f"v2__{fn}"
            shutil.copyfile(v2 / "input" / fn, INPUT / dst)
            shutil.copyfile(v2 / "ocr_qwen35" / f"t{oi}_p{pi}_loc.json", WORK / "ocr_qwen35" / f"t{nid}_p{pi}_loc.json")
            imgs.append(dst)
        tasks[str(nid)] = imgs
        refs.append(dict(task=nid, source_id=t.get("source_id"), questions=t["questions"]))
        tmap.append(dict(task=nid, dataset="val_v2", orig_task=oi, name=f"val_v2-T{oi:02d}", pages=len(imgs)))
    # ---- test electronic_v3 (A1-24, T1..20)
    te = DATA / "A1-24"
    r3 = json.loads((te / "reference_source.json").read_text(encoding="utf8"))
    t3 = json.loads((te / "tasks.json").read_text(encoding="utf8"))
    for t in r3["tasks"]:
        oi = t["task"]; nid = 19 + oi
        imgs = []
        for pi, fn in enumerate(t3[str(oi)], 1):
            dst = f"test__{fn}"
            shutil.copyfile(te / "input" / fn, INPUT / dst)
            src_ocr = (te / f"ocr_qwen35/t{oi}_p{pi}_loc.json") if oi <= 5 else (te / "test_t06_t20" / f"ocr_qwen35/t{oi}_p{pi}_loc.json")
            shutil.copyfile(src_ocr, WORK / "ocr_qwen35" / f"t{nid}_p{pi}_loc.json")
            imgs.append(dst)
        tasks[str(nid)] = imgs
        refs.append(dict(task=nid, source_id=t.get("source_id"), questions=t["questions"]))
        tmap.append(dict(task=nid, dataset="test_v3", orig_task=oi, name=f"test_v3-T{oi:02d}", pages=len(imgs)))
    (WORK / "tasks.json").write_text(json.dumps(tasks, ensure_ascii=False, indent=2), encoding="utf8")
    (WORK / "reference_source.json").write_text(json.dumps(dict(tasks=refs), ensure_ascii=False, indent=2), encoding="utf8")
    (WORK / "task_map.json").write_text(json.dumps(tmap, ensure_ascii=False, indent=2), encoding="utf8")
    print(f"prepared tasks={len(tasks)} pages={sum(len(v) for v in tasks.values())} questions={sum(len(r['questions']) for r in refs)}", flush=True)
    return tasks


def stage_freeze(tasks):
    fdir = HERE / "frozen"; fdir.mkdir(exist_ok=True)
    files = {}
    for name in ["postprocess_expand.py", "crop_compose.py", "build_flags_evidence.py", "run_judge_v2.py", "prompt_judge_v2.txt"]:
        src = HERE / name; dst = fdir / name
        dst.write_bytes(src.read_bytes()); files[name] = sha(src); files[f"frozen/{name}"] = sha(dst)
    for p, key in [(PROJ / "scripts/A1-25/build_candidates_nomerge.py", "build_candidates_nomerge_a1-25.py"),
                   (PROJ / "scripts/A1-23/build_candidates_snap.py", "build_candidates_snap_a1-23.py"),
                   (PROJ / "scripts/A1-11/build_candidates.py", "build_candidates_a11.py"),
                   (PROJ / "scripts/A1-06/split_images_v6.py", "split_images_v6.py"),
                   (PROJ / "scripts/A1-23/run_grouping.py", "run_grouping_a1-23.py"),
                   (PROJ / "scripts/A1-23/prompt_v3.txt", "prompt_v3.txt"),
                   (PROJ / "scripts/A1-23/schema.json", "schema_a1-23.json"),
                   (PROJ / "scripts/A1-23/evaluate.py", "evaluate_a1-23.py"),
                   (PROJ / "scripts/A1-24/build_flags_evidence_v2.py", "build_flags_evidence_v2_a1-24.py")]:
        files[key] = sha(p)
    (WORK / "freeze.json").write_text(json.dumps(dict(experiment="A1-28", created_at=datetime.now().astimezone().isoformat(timespec="seconds"),
        variant="A1-27 pipeline on 39 tasks (OCR+VLM + expand EX=max(10,0.45f)/EY=max(14,1.5f) + keep figure ink inside expanded bbox + judge v2)",
        scope_tasks=[int(k) for k in tasks], files=files), ensure_ascii=False, indent=2), encoding="utf8")
    print("frozen", len(files), flush=True)


def stage_candidates(tasks):
    m = load(PROJ / "scripts/A1-25/build_candidates_nomerge.py", "bcn28")
    m.INPUT = INPUT; m.OUTBASE = WORK; m.TASKS = {int(k): v for k, v in tasks.items()}
    sys.argv = ["bcn", "--tag", "candidates"]
    print("=== candidates", len(tasks), flush=True)
    m.main()


def stage_group(tasks):
    m = load(PROJ / "scripts/A1-23/run_grouping.py", "rg28")
    m.DATA = WORK; m.INPUT = INPUT; m.CANDS = WORK / "candidates"
    m.TASKS = {int(k): v for k, v in tasks.items()}
    m.OUT_DIR = WORK / "group_prompt_v3"
    sys.argv = ["rg", "--live"]
    print("=== grouping", len(tasks), flush=True)
    m.main()


def stage_post(tasks):
    m = load(HERE / "postprocess_expand.py", "pm28")
    m.SRC = WORK; m.INPUT = INPUT; m.CANDS = WORK / "candidates"
    m.GROUP = WORK / "group_prompt_v3/predictions.json"
    m.OUT = WORK / "group_prompt_v3_post_multi_expand"
    print("=== postprocess expand", flush=True)
    m.main()


def stage_eval(tasks):
    m = load(PROJ / "scripts/A1-23/evaluate.py", "ev28")
    m.BASE = WORK; m.INPUT = INPUT; m.REF_SRC = WORK / "reference_source.json"
    m.TASK_IMAGES = {int(k): v for k, v in tasks.items()}
    m._masks = {}
    sys.argv = ["ev", "--tag", "group_prompt_v3_post_multi_expand"]
    print("=== evaluate", flush=True)
    m.main()


def stage_flags(tasks):
    m = load(HERE / "build_flags_evidence.py", "bf28")
    m.BASE_DIR = WORK; m.TASKS_FILE = WORK / "tasks.json"; m.INPUT_DIR = INPUT
    m.CANDS_DIR = WORK / "candidates"
    m.POST_DIR = WORK / "group_prompt_v3_post_multi_expand"
    m.GROUP_FILE = WORK / "group_prompt_v3/predictions.json"
    m.REF_FILE = WORK / "reference_source.json"
    m.OUT_DIR = WORK; m.EVID_DIR = WORK / "judge/evidence"
    print("=== flags/evidence", flush=True)
    m.main()


def stage_judge(tasks):
    m = load(HERE / "run_judge_v2.py", "rj28")
    m.OUT = WORK / "judge"; m.EVID = WORK / "judge/evidence"; m.FLAGS = WORK / "flags.json"
    sys.argv = ["rj28", "--live"]
    print("=== judge v2", flush=True)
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