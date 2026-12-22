"""Run new clean postprocess + evaluation on validation set electronic_v1 T01-T05."""
import importlib.util, json, shutil, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJ = HERE.parents[1]
D21 = PROJ / "data/A1-21"
V9 = PROJ / "data/A1-23/regression/v9"
WORK = PROJ / "data/A1-23/regression/val_t01_t05"
TASKS = [1, 2, 3, 4, 5]


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


def main():
    stage = sys.argv[1] if len(sys.argv) > 1 else "all"
    WORK.mkdir(parents=True, exist_ok=True)
    (WORK / "group_prompt_v3").mkdir(exist_ok=True)
    (WORK / "judge").mkdir(exist_ok=True)
    # tasks.json
    old_g = json.loads((D21 / "group_prompt_v3/predictions.json").read_text(encoding="utf8"))
    imgs = {int(t["task"]): list(t["images"]) for t in old_g["tasks"]}
    tasks_map = {str(ti): imgs[ti] for ti in TASKS}
    (WORK / "tasks.json").write_text(json.dumps(tasks_map, ensure_ascii=False, indent=2), encoding="utf8")
    # reference subset
    ref = json.loads((D21 / "reference_source.json").read_text(encoding="utf8"))
    ref_sub = dict(tasks=[t for t in ref["tasks"] if t["task"] in TASKS])
    (WORK / "reference_source.json").write_text(json.dumps(ref_sub, ensure_ascii=False, indent=2), encoding="utf8")
    # grouping subset from v9 + 加试 normalization
    grp = json.loads((V9 / "group_prompt_v3/predictions.json").read_text(encoding="utf8"))
    grp_sub = dict(tasks=[t for t in grp["tasks"] if t["task"] in TASKS])
    blocks3 = json.loads((D21 / "candidates_a123/t3/blocks.json").read_text(encoding="utf8"))["blocks"]
    by3 = {b["id"]: b for b in blocks3}
    jp = {b["page"] for b in blocks3 if "加试" in b.get("text", "")}
    t3 = [t for t in grp_sub["tasks"] if t["task"] == 3][0]
    seq = [q for q in t3["grouping"]["questions"]
           if q.get("block_ids") and {by3[i]["page"] for i in q["block_ids"] if i in by3}.issubset(jp)]
    for i, q in enumerate(seq, 1):
        q["number"] = f"加试{i}"
    (WORK / "group_prompt_v3/predictions.json").write_text(json.dumps(grp_sub, ensure_ascii=False, indent=2), encoding="utf8")

    if stage in ("all", "post"):
        pm = load(PROJ / "scripts/A1-23/postprocess_multi.py", "pm_val")
        pm.SRC = WORK; pm.INPUT = D21 / "input"; pm.CANDS = D21 / "candidates_a123"
        pm.GROUP = WORK / "group_prompt_v3/predictions.json"; pm.OUT = WORK / "group_prompt_v3_post_multi"
        print("=== postprocess val T01-T05", flush=True); pm.main()
        # normalize post predictions 加试 numbers
        pp = WORK / "group_prompt_v3_post_multi/predictions.json"
        pred = json.loads(pp.read_text(encoding="utf8"))
        pt3 = [t for t in pred["tasks"] if t["task"] == 3][0]
        seqp = [q for q in pt3["questions"] if q.get("fragments") and {f["page"] for f in q["fragments"]}.issubset(jp)]
        for i, q in enumerate(seqp, 1):
            q["number"] = f"加试{i}"
        pp.write_text(json.dumps(pred, ensure_ascii=False, indent=2), encoding="utf8")
    if stage in ("all", "eval"):
        ev = load(PROJ / "scripts/A1-23/evaluate.py", "ev_val")
        ev.BASE = WORK; ev.INPUT = D21 / "input"; ev.REF_SRC = WORK / "reference_source.json"
        ev.TASK_IMAGES = imgs
        sys.argv = ["ev", "--tag", "group_prompt_v3_post_multi"]
        print("=== evaluate val T01-T05", flush=True); ev.main()
    if stage in ("all", "flags"):
        bf = load(HERE / "build_flags_evidence_v2.py", "bf_val")
        bf.BASE_DIR = WORK; bf.TASKS_FILE = WORK / "tasks.json"; bf.INPUT_DIR = D21 / "input"
        bf.CANDS_DIR = D21 / "candidates_a123"; bf.POST_DIR = WORK / "group_prompt_v3_post_multi"
        bf.GROUP_FILE = WORK / "group_prompt_v3/predictions.json"; bf.REF_FILE = WORK / "reference_source.json"
        bf.OUT_DIR = WORK; bf.EVID_DIR = WORK / "judge/evidence"
        print("=== flags/evidence val T01-T05", flush=True); bf.main()
    if stage in ("all", "judge"):
        jp_file = WORK / "judge/predictions.json"
        if jp_file.exists():
            jp_file.unlink()
        rj = load(PROJ / "scripts/A1-22/run_judge.py", "rj_val")
        rj.OUT = WORK / "judge"; rj.EVID = WORK / "judge/evidence"; rj.FLAGS = WORK / "flags.json"
        sys.argv = ["rj", "--live"]
        print("=== judge val T01-T05", flush=True); rj.main()


if __name__ == "__main__":
    main()
