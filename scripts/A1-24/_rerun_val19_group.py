import importlib.util, json, shutil, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJ = HERE.parents[1]
D21 = PROJ / "data/A1-21"
D23 = PROJ / "data/A1-23"
sys.path.insert(0, str(HERE))
import run_val_rest as r


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


def normalize_addfix(doc, blocks_path):
    blocks = json.loads(Path(blocks_path).read_text(encoding="utf8"))["blocks"]
    jp = {b["page"] for b in blocks if "加试" in b.get("text", "")}
    if not jp:
        return
    for t in doc["tasks"]:
        if t.get("task") != 3:
            continue
        seq = [q for q in t["questions"]
               if q.get("fragments") and {f["page"] for f in q["fragments"]}.issubset(jp)]
        for i, q in enumerate(seq, 1):
            q["number"] = f"加试{i}"
        gq = (t.get("grouping") or {}).get("questions") or []
        if gq:
            pages_of = {}
            for q in t["questions"]:
                pages_of[q["number"]] = {f["page"] for f in q.get("fragments", [])}
            # map by order: grouping questions align with top-level questions
            for q, g in zip(t["questions"], gq):
                g["number"] = q["number"]


def group_live(work, tasks_map, input_dir, cands_dir):
    rg = load(PROJ / "scripts/A1-23/run_grouping.py", f"rg_{work.name}")
    rg.DATA = work; rg.INPUT = input_dir; rg.CANDS = cands_dir
    rg.TASKS = tasks_map
    out = work / "group_prompt_v3"
    if out.exists():
        shutil.rmtree(out)
    rg.OUT_DIR = out
    sys.argv = ["run_grouping.py", "--live"]
    print(f"=== grouping {work.name}", flush=True); rg.main()
    return json.loads((out / "predictions.json").read_text(encoding="utf8"))


def main():
    v1_imgs = {int(k): list(v) for k, v in json.loads((D21 / "group_prompt_v3/predictions.json").read_text(encoding="utf8"))["tasks"][0].items()} if False else None
    old_g = json.loads((D21 / "group_prompt_v3/predictions.json").read_text(encoding="utf8"))
    v1_imgs = {int(t["task"]): list(t["images"]) for t in old_g["tasks"]}
    v1_ref = json.loads((D21 / "reference_source.json").read_text(encoding="utf8"))
    e10_tasks = {int(k): list(v) for k, v in json.loads((D23 / "tasks.json").read_text(encoding="utf8")).items()}
    e10_ref = json.loads((D23 / "reference_source.json").read_text(encoding="utf8"))

    # v1 T01-T05
    work = D23 / "regression/val_t01_t05"
    ts = [1, 2, 3, 4, 5]
    g = group_live(work, {ti: v1_imgs[ti] for ti in ts}, D21 / "input", D21 / "candidates_a123")
    normalize_addfix(g, D21 / "candidates_a123/t3/blocks.json")
    r.run("val_t01_t05", {ti: v1_imgs[ti] for ti in ts}, D21 / "input", D21 / "candidates_a123",
          g, dict(tasks=[t for t in v1_ref["tasks"] if t["task"] in ts]), work, "all")

    # v1 T06-T09
    work = D23 / "regression/val_t06_t09"
    ts = [6, 7, 8, 9]
    g = group_live(work, {ti: v1_imgs[ti] for ti in ts}, D21 / "input", D21 / "candidates_a123")
    r.run("val_t06_t09", {ti: v1_imgs[ti] for ti in ts}, D21 / "input", D21 / "candidates_a123",
          g, dict(tasks=[t for t in v1_ref["tasks"] if t["task"] in ts]), work, "all")

    # e10 T01-T10
    work = D23 / "regression/e10_v2"
    ts = list(range(1, 11))
    g = group_live(work, {ti: e10_tasks[ti] for ti in ts}, D23 / "input", D23 / "candidates")
    r.run("e10_v2", {ti: e10_tasks[ti] for ti in ts}, D23 / "input", D23 / "candidates",
          g, dict(tasks=[t for t in e10_ref["tasks"] if t["task"] in ts]), work, "all")


if __name__ == "__main__":
    main()
