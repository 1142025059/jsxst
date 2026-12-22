"""A1-53 post + strict0 flags: bounded blanking with residual protection OFF."""
import argparse
import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJ = HERE.parents[1]
D36 = PROJ / "data/A1-36"


def load(p, n):
    s = importlib.util.spec_from_file_location(n, p)
    m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", choices=["reg", "test"], required=True)
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()
    base = D36 / "regression49" if args.base == "reg" else D36
    stage = PROJ / "data/A1-53" / args.tag
    group_file = stage / "group_think/predictions.json"
    post = stage / "post"
    flags = stage / "flags"

    pe = load(HERE / "postprocess_expand.py", f"pe49_{args.tag}")
    pe._tiny_component_near_kept = lambda *a, **k: False
    pe._protected_residual = lambda *a, **k: False
    pe.SRC = base; pe.INPUT = base / "input"; pe.CANDS = base / "candidates"
    pe.GROUP = group_file; pe.OUT = post
    print("=== POST no residual protection", args.tag, flush=True)
    pe.main()

    flags.mkdir(parents=True, exist_ok=True)
    bf = load(HERE / "bfv2_stage.py", f"bf49_{args.tag}")
    bf.TASKS_FILE = base / "tasks.json"; bf.INPUT_DIR = base / "input"
    bf.CANDS_DIR = base / "candidates"; bf.POST_DIR = post
    bf.GROUP_FILE = group_file; bf.REF_FILE = base / "reference_source.json"
    bf.OUT_DIR = flags; bf.EVID_DIR = flags / "judge/evidence"
    print("=== FLAGS", args.tag, flush=True)
    bf.main()
    d = json.loads((flags / "flags.json").read_text(encoding="utf8"))
    by = {}
    for r in d["flags"]:
        by.setdefault(r["task"], []).append(r)
    print("SUMMARY", json.dumps({str(k): len(v) for k, v in sorted(by.items())}, ensure_ascii=False), "n_ref", d["n_ref_questions"], "rule_pass", d["rule_pass"], flush=True)


if __name__ == "__main__":
    main()