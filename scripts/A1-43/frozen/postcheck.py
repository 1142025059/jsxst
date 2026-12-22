"""A1-43 post-validation + postprocess + judge on ONLY the two target cases.

Reuses A1-42's two-pass VLM grouping outputs (tasks 3,9) without new grouping calls.
Post-validation:
  1) boundary residual geometry check: non-text block assigned to Q_i that sits
     much closer to Q_{i+1}'s first text line -> move to Q_{i+1}
     (fixes T9-Q13 B78 -> Q14).
  2) protected ignored/foreign prose text guard in postprocess (fixes T3-Q1 B20).
Then postprocess/crop flags for tasks 3,9, and call judge v2 only for T3-Q1-0 and T9-Q13-0.
"""
import importlib.util
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJ = HERE.parents[1]
D42 = PROJ / "data/A1-42"
D43 = PROJ / "data/A1-43"
X36 = PROJ / "data/A1-36"


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def y_gap(a, b):
    return max(b["y0"] - a["y1"], a["y0"] - b["y1"], 0)


def post_validate(ti, grouping, blocks):
    by_id = {b["id"]: b for b in blocks}
    qs = grouping["questions"]
    moves = []
    for i in range(len(qs) - 1):
        cur, nxt = qs[i], qs[i + 1]
        cur_text = [by_id[x] for x in cur["block_ids"] if by_id[x]["kind"] == "text"]
        nxt_text = [by_id[x] for x in nxt["block_ids"] if by_id[x]["kind"] == "text"]
        if not cur_text or not nxt_text:
            continue
        for bid in list(cur["block_ids"]):
            b = by_id[bid]
            if b["kind"] == "text":
                continue
            # restrict to same page/column as next question's first text line
            if not any(t["page"] == b["page"] and t["column"] == b["column"] for t in nxt_text):
                continue
            cur_same = [t for t in cur_text if t["page"] == b["page"] and t["column"] == b["column"]]
            nxt_same = [t for t in nxt_text if t["page"] == b["page"] and t["column"] == b["column"]]
            if not cur_same or not nxt_same:
                continue
            gc = min(y_gap(b, t) for t in cur_same)
            gn = min(y_gap(b, t) for t in nxt_same)
            if gn <= 20 and gn + 6 < gc:
                cur["block_ids"].remove(bid)
                # insert in reading-ish order: append then sort by page,column,y0
                nxt["block_ids"].append(bid)
                nxt["block_ids"].sort(key=lambda x: (by_id[x]["page"], by_id[x]["column"], by_id[x]["y0"], by_id[x]["x0"]))
                moves.append(dict(task=ti, block=bid, from_num=cur["number"], to_num=nxt["number"],
                                  gap_cur=gc, gap_next=gn))
    return grouping, moves


def main():
    tw = json.loads((D42 / "twopass/summary.json").read_text(encoding="utf8"))
    tasks_map_all = json.loads((X36 / "tasks.json").read_text(encoding="utf8"))
    ref_all = json.loads((X36 / "reference_source.json").read_text(encoding="utf8"))
    tasks = [3, 9]
    sub_tasks = {str(t): tasks_map_all[str(t)] for t in tasks}
    sub_ref = {"tasks": [t for t in ref_all["tasks"] if t["task"] in tasks]}
    groups = {}
    all_moves = []
    blocks_by_task = {}
    for ti in tasks:
        blocks = json.loads((X36 / f"candidates/t{ti}/blocks.json").read_text(encoding="utf8"))["blocks"]
        blocks_by_task[ti] = blocks
        g = tw["results"][str(ti)]["grouping"]
        g2, moves = post_validate(ti, g, blocks)
        groups[ti] = g2
        all_moves += moves
        print(f"T{ti} post_validate moves:", moves, flush=True)

    # subset group predictions for postprocess (tasks entry needs task/images/grouping)
    pred_group = {"tasks": []}
    for ti in tasks:
        pred_group["tasks"].append(dict(
            task=ti, images=tasks_map_all[str(ti)],
            grouping=dict(questions=groups[ti]["questions"], ignored_blocks=groups[ti].get("ignored_blocks", []),
                          missing_blocks=[])))
    inp = D43 / "inputs"
    inp.mkdir(parents=True, exist_ok=True)
    gfile = inp / "group_predictions.json"
    gfile.write_text(json.dumps(pred_group, ensure_ascii=False, indent=2), encoding="utf8")
    tfile = inp / "tasks.json"
    tfile.write_text(json.dumps(sub_tasks, ensure_ascii=False, indent=2), encoding="utf8")
    rfile = inp / "reference_source.json"
    rfile.write_text(json.dumps(sub_ref, ensure_ascii=False, indent=2), encoding="utf8")

    # 1) postprocess (A1-43 patched postprocess)
    pe = load(HERE / "postprocess_expand.py", "pe43")
    pe.SRC = X36
    pe.INPUT = X36 / "input"
    pe.CANDS = X36 / "candidates"
    pe.GROUP = gfile
    pe.OUT = D43 / "post"
    print("=== postprocess", flush=True)
    pe.main()

    # 2) flags + evidence on tasks 3,9
    bf = load(HERE / "bfv2.py", "bf43")
    bf.BASE_DIR = X36
    bf.TASKS_FILE = tfile
    bf.INPUT_DIR = X36 / "input"
    bf.CANDS_DIR = X36 / "candidates"
    bf.POST_DIR = D43 / "post"
    bf.GROUP_FILE = gfile
    bf.REF_FILE = rfile
    bf.OUT_DIR = D43
    bf.EVID_DIR = D43 / "judge/evidence"
    print("=== flags", flush=True)
    bf.main()

    # 3) restrict judge to the two target cases only
    fl = json.loads((D43 / "flags.json").read_text(encoding="utf8"))
    target_flags = []
    for f in fl["flags"]:
        cid = f"T{f['task']}-Q{f['key'][0]}-{f['key'][1]}"
        if cid in ("T3-Q1-0", "T9-Q13-0"):
            target_flags.append(f)
    (D43 / "flags_2targets.json").write_text(json.dumps(dict(flags=target_flags, n=len(target_flags)), ensure_ascii=False, indent=2), encoding="utf8")
    print("target flags:", [(f["task"], f["key"], [(x.get("miss_px"), x.get("extra_px")) for x in f["fragments"]]) for f in target_flags], flush=True)

    rj = load(HERE / "run_judge_v2.py", "rj43")
    rj.OUT = D43 / "judge"
    rj.EVID = D43 / "judge/evidence"
    rj.FLAGS = D43 / "flags_2targets.json"
    rj.PROMPT_FILE = HERE / "prompt_judge_v2.txt"
    rj.SCHEMA_FILE = PROJ / "scripts/A1-22/schema_judge.json"
    sys.argv = ["rj43", "--live"]
    print("=== judge 2 targets", flush=True)
    rj.main()

    (D43 / "postcheck_summary.json").write_text(json.dumps(dict(
        experiment="A1-43", tasks=tasks, post_validate_moves=all_moves,
        target_flags=[dict(task=f["task"], key=f["key"], fragments=f["fragments"]) for f in target_flags],
    ), ensure_ascii=False, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()