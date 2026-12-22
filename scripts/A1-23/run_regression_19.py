"""A1-23 19-task regression: 9 validation tasks (A1-21 data) + 10 electronic_v2 tasks (A1-23 data).

Stages: candidates -> VLM grouping -> postprocess -> evaluate -> strict0 flags+evidence -> judge.
Usage: python scripts/A1-23/run_regression_19.py [--skip-candidates] [--skip-grouping] [--skip-judge]
"""
import argparse
import importlib.util
import json
import os
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJ = HERE.parents[1]
D23 = PROJ / "data/A1-23"
D21 = PROJ / "data/A1-21"
REG = D23 / "regression"


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def v9_tasks():
    g = json.loads((D21 / "group_prompt_v3/predictions.json").read_text(encoding="utf8"))
    return {int(t["task"]): list(t["images"]) for t in g["tasks"]}


def e10_tasks():
    raw = json.loads((D23 / "tasks.json").read_text(encoding="utf8"))
    return {int(k): list(v) for k, v in raw.items()}


def build_candidates(dataset, tasks, input_dir, outbase, tag):
    m = load(HERE / "build_candidates_snap.py", f"bcs_{dataset}")
    m.INPUT = input_dir
    m.OUTBASE = outbase
    m.TASKS = tasks
    sys.argv = ["build_candidates_snap.py", "--tag", tag]
    print(f"=== candidates {dataset} ({len(tasks)} tasks) ===", flush=True)
    m.main()


def run_grouping(dataset, tasks, input_dir, cands, out_dir):
    rg = load(HERE / "run_grouping.py", f"rg_{dataset}")
    rg.DATA = REG / dataset
    rg.INPUT = input_dir
    rg.CANDS = cands
    rg.TASKS = tasks
    rg.OUT_DIR = out_dir
    sys.argv = ["run_grouping.py", "--live"]
    print(f"=== grouping {dataset} ({len(tasks)} tasks) ===", flush=True)
    rg.main()


def run_postprocess(dataset, input_dir, cands, group_dir, out_dir):
    pm = load(HERE / "postprocess_multi.py", f"pm_{dataset}")
    pm.SRC = REG / dataset
    pm.INPUT = input_dir
    pm.CANDS = cands
    pm.GROUP = group_dir / "predictions.json"
    pm.OUT = out_dir
    print(f"=== postprocess {dataset} ===", flush=True)
    pm.main()


def normalize_addfix(workdir, blocks_dir):
    """A1-21 加试 pages: map question numbers on 加试 pages to reference convention 加试1..N."""
    pp = workdir / "group_prompt_v3_post_multi/predictions.json"
    pred = json.loads(pp.read_text(encoding="utf8"))
    for t in pred["tasks"]:
        ti = t["task"]
        blocks = json.loads((blocks_dir / f"t{ti}/blocks.json").read_text(encoding="utf8"))["blocks"]
        jp = {b["page"] for b in blocks if "加试" in b.get("text", "")}
        if not jp:
            continue
        seq = [q for q in t["questions"] if q.get("fragments") and {f["page"] for f in q["fragments"]}.issubset(jp)]
        for i, q in enumerate(seq, 1):
            q["number"] = f"加试{i}"
    pp.write_text(json.dumps(pred, ensure_ascii=False, indent=2), encoding="utf8")


def run_evaluate(dataset, input_dir, ref_src, tasks, workdir):
    ev = load(HERE / "evaluate.py", f"ev_{dataset}")
    ev.BASE = workdir
    ev.INPUT = input_dir
    ev.REF_SRC = ref_src
    ev.TASK_IMAGES = tasks
    sys.argv = ["evaluate.py", "--tag", "group_prompt_v3_post_multi"]
    print(f"=== evaluate {dataset} ===", flush=True)
    ev.main()


def run_flags(dataset, input_dir, workdir):
    bf = load(PROJ / "scripts/A1-22/build_flags_evidence.py", f"bf_{dataset}")
    bf.D19 = workdir
    bf.INPUT = input_dir
    bf.OUT = workdir
    bf.EVID = workdir / "judge/evidence"
    print(f"=== flags/evidence {dataset} ===", flush=True)
    bf.main()


def run_judge(dataset, workdir):
    rj = load(PROJ / "scripts/A1-22/run_judge.py", f"rj_{dataset}")
    rj.OUT = workdir / "judge"
    rj.EVID = workdir / "judge/evidence"
    rj.FLAGS = workdir / "flags.json"
    sys.argv = ["run_judge.py", "--live"]
    print(f"=== judge {dataset} ===", flush=True)
    rj.main()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-candidates", action="store_true")
    ap.add_argument("--skip-grouping", action="store_true")
    ap.add_argument("--skip-judge", action="store_true")
    ap.add_argument("--only", default="v9,e10")
    args = ap.parse_args()
    only = [x.strip() for x in args.only.split(",") if x.strip()]
    REG.mkdir(parents=True, exist_ok=True)
    v9t, e10t = v9_tasks(), e10_tasks()
    datasets = {
        "v9": dict(tasks=v9t, input=D21 / "input", ref=D21 / "reference_source.json",
                   cands=D21 / "candidates_a123", cands_base=D21, cands_tag="candidates_a123"),
        "e10": dict(tasks=e10t, input=D23 / "input", ref=D23 / "reference_source.json",
                    cands=D23 / "candidates", cands_base=D23, cands_tag="candidates"),
    }
    for name in only:
        ds = datasets[name]
        work = REG / name
        work.mkdir(parents=True, exist_ok=True)
        shutil.copy(ds["ref"], work / "reference_source.json")
        if not args.skip_candidates:
            build_candidates(name, ds["tasks"], ds["input"], ds["cands_base"], ds["cands_tag"])
        if not args.skip_grouping:
            run_grouping(name, ds["tasks"], ds["input"], ds["cands"], work / "group_prompt_v3")
        run_postprocess(name, ds["input"], ds["cands"], work / "group_prompt_v3", work / "group_prompt_v3_post_multi")
        if name == "v9":
            normalize_addfix(work, ds["cands"])
        run_evaluate(name, ds["input"], work / "reference_source.json", ds["tasks"], work)
        run_flags(name, ds["input"], work)
        if not args.skip_judge:
            run_judge(name, work)


if __name__ == "__main__":
    main()
