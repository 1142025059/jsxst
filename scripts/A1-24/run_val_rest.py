"""Run new clean postprocess + rule/judge evaluation on remaining validation tasks:
- electronic_v1 T06-T09 (4 Task)
- electronic_v2 T01-T10 (10 Task)
(T01-T05 of electronic_v1 already tested with identical code; results reused.)
"""
import importlib.util
import json
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJ = HERE.parents[1]
D21 = PROJ / "data/A1-21"
D23 = PROJ / "data/A1-23"


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


def run(name, tasks_map, input_dir, cands_dir, group_doc, ref_doc, work, stage="all"):
    work.mkdir(parents=True, exist_ok=True)
    (work / "group_prompt_v3").mkdir(exist_ok=True)
    (work / "judge").mkdir(exist_ok=True)
    (work / "tasks.json").write_text(json.dumps(tasks_map, ensure_ascii=False, indent=2), encoding="utf8")
    (work / "reference_source.json").write_text(json.dumps(ref_doc, ensure_ascii=False, indent=2), encoding="utf8")
    (work / "group_prompt_v3/predictions.json").write_text(json.dumps(group_doc, ensure_ascii=False, indent=2), encoding="utf8")

    if stage in ("all", "post"):
        pm = load(PROJ / "scripts/A1-23/postprocess_multi.py", f"pm_{name}")
        pm.SRC = work; pm.INPUT = input_dir; pm.CANDS = cands_dir
        pm.GROUP = work / "group_prompt_v3/predictions.json"; pm.OUT = work / "group_prompt_v3_post_multi"
        print(f"=== postprocess {name}", flush=True); pm.main()
    if stage in ("all", "eval"):
        ev = load(PROJ / "scripts/A1-23/evaluate.py", f"ev_{name}")
        ev.BASE = work; ev.INPUT = input_dir; ev.REF_SRC = work / "reference_source.json"
        ev.TASK_IMAGES = {int(k): v for k, v in tasks_map.items()}
        sys.argv = ["ev", "--tag", "group_prompt_v3_post_multi"]
        print(f"=== evaluate {name}", flush=True); ev.main()
    if stage in ("all", "flags"):
        bf = load(HERE / "build_flags_evidence_v2.py", f"bf_{name}")
        bf.BASE_DIR = work; bf.TASKS_FILE = work / "tasks.json"; bf.INPUT_DIR = input_dir
        bf.CANDS_DIR = cands_dir; bf.POST_DIR = work / "group_prompt_v3_post_multi"
        bf.GROUP_FILE = work / "group_prompt_v3/predictions.json"; bf.REF_FILE = work / "reference_source.json"
        bf.OUT_DIR = work; bf.EVID_DIR = work / "judge/evidence"
        print(f"=== flags/evidence {name}", flush=True); bf.main()
    if stage in ("all", "judge"):
        jp = work / "judge/predictions.json"
        if jp.exists():
            jp.unlink()
        raw = work / "judge/raw"
        if raw.exists():
            shutil.rmtree(raw)
        rj = load(PROJ / "scripts/A1-22/run_judge.py", f"rj_{name}")
        rj.OUT = work / "judge"; rj.EVID = work / "judge/evidence"; rj.FLAGS = work / "flags.json"
        sys.argv = ["rj", "--live"]
        print(f"=== judge {name}", flush=True); rj.main()


def main():
    stage = sys.argv[1] if len(sys.argv) > 1 else "all"
    only = sys.argv[2] if len(sys.argv) > 2 else "both"
    old_g = json.loads((D21 / "group_prompt_v3/predictions.json").read_text(encoding="utf8"))
    v1_imgs = {int(t["task"]): list(t["images"]) for t in old_g["tasks"]}
    v9_g = json.loads((D23 / "regression/v9/group_prompt_v3/predictions.json").read_text(encoding="utf8"))
    v1_ref = json.loads((D21 / "reference_source.json").read_text(encoding="utf8"))

    if only in ("both", "v1"):
        ts = [6, 7, 8, 9]
        run("v1_t06_t09", {ti: v1_imgs[ti] for ti in ts}, D21 / "input", D21 / "candidates_a123",
            dict(tasks=[t for t in v9_g["tasks"] if t["task"] in ts]),
            dict(tasks=[t for t in v1_ref["tasks"] if t["task"] in ts]),
            D23 / "regression/val_t06_t09", stage)
    if only in ("both", "e10"):
        ts = list(range(1, 11))
        e10_g = json.loads((D23 / "regression/e10/group_prompt_v3/predictions.json").read_text(encoding="utf8"))
        e10_ref = json.loads((D23 / "reference_source.json").read_text(encoding="utf8"))
        e10_tasks = {int(k): list(v) for k, v in json.loads((D23 / "tasks.json").read_text(encoding="utf8")).items()}
        run("e10_v2", e10_tasks, D23 / "input", D23 / "candidates",
            dict(tasks=[t for t in e10_g["tasks"] if t["task"] in ts]),
            dict(tasks=[t for t in e10_ref["tasks"] if t["task"] in ts]),
            D23 / "regression/e10_v2", stage)


if __name__ == "__main__":
    main()
