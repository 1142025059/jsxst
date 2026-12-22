"""A1-54: strict0 flags on clean/predictions.json (VLM-cleanup output)."""
import argparse
import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJ = HERE.parents[1]
D36 = PROJ / "data/A1-36"
D57 = PROJ / "data/A1-57" / "base"
D61 = PROJ / "data/A1-61" / "base"
D61B = PROJ / "data/A1-61" / "base_new20"


def load(p, n):
    s = importlib.util.spec_from_file_location(n, p)
    m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", choices=["reg", "test", "v6", "new10", "new20"], required=True)
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()
    base = D36 / "regression49" if args.base == "reg" else (D36 if args.base == "test" else (D57 if args.base == "v6" else (D61B if args.base == "new20" else D61)))
    stage = PROJ / "data/A1-64" / args.tag
    out_stage = PROJ / "data/A1-64" / args.tag
    clean = stage / "clean"
    flags = out_stage / "flags"
    flags.mkdir(parents=True, exist_ok=True)
    bf = load(HERE / "bfv2_stage.py", f"bf53_{args.tag}")
    bf.TASKS_FILE = base / "tasks.json"; bf.INPUT_DIR = base / "input"
    bf.CANDS_DIR = base / "candidates"; bf.POST_DIR = clean
    bf.GROUP_FILE = stage / "group_think/predictions.json"; bf.REF_FILE = base / "reference_source.json"
    bf.OUT_DIR = flags; bf.EVID_DIR = flags / "judge/evidence"
    bf.main()
    d = json.loads((flags / "flags.json").read_text(encoding="utf8"))
    by = {}
    for r in d["flags"]:
        by.setdefault(r["task"], []).append(r)
    print("SUMMARY", json.dumps({str(k): len(v) for k, v in sorted(by.items())}, ensure_ascii=False), "n_ref", d["n_ref_questions"], "rule_pass", d["rule_pass"], flush=True)


if __name__ == "__main__":
    main()








