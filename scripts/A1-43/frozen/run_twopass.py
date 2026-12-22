"""A1-42 focused two-pass VLM experiment on only the two current bad cases:
T3-Q1-0 and T9-Q13-0 (so only Task 3 and Task 9 are sent to the VLM).
Pass 1: normal grouping prompt.
Pass 2: verify/correct the draft grouping with focus on boundary residual blocks
        and ignored section text, then revalidate the JSON.
"""
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJ = HERE.parents[1]
D42 = PROJ / "data/A1-42"
X36 = PROJ / "data/A1-36"
TASKS = [3, 9]
TARGETS = {3: "1", 9: "13"}


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def main():
    rg = load(HERE / "run_grouping_v32.py", "rg42")
    rg.PROMPT_FILE = HERE / "prompt_v3_2.txt"
    rg.SCHEMA_FILE = HERE / "schema.json"
    rg.CANDS = X36 / "candidates"
    rg.INPUT = X36 / "input"
    key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    out = D42 / "twopass"
    out.mkdir(parents=True, exist_ok=True)

    tasks_map = json.loads((X36 / "tasks.json").read_text(encoding="utf8"))
    extra = (HERE / "prompt_verify_extra.txt").read_text(encoding="utf8")

    all_res = {}
    for ti in TASKS:
        images = tasks_map[str(ti)]
        doc = json.loads((X36 / f"candidates/t{ti}/blocks.json").read_text(encoding="utf8"))
        blocks = doc["blocks"]
        block_ids = [b["id"] for b in blocks]
        annotated = [X36 / f"candidates/t{ti}/page{pi}_annot.jpg" for pi in range(1, len(images) + 1)]
        base_prompt = rg.build_prompt(ti, blocks, images)

        print(f"=== T{ti} pass1 call", flush=True)
        res1, cont1 = rg.call_api(base_prompt, annotated, key)
        g1, err1, miss1 = rg.parse_grouping(cont1, set(block_ids)) if cont1 else (None, ["empty"], None)
        print("pass1", "err", err1, "missing", len(miss1 or []), flush=True)

        # Pass 2 receives the same annotated pages + table, plus draft + review instructions.
        draft = {"questions": [{"number": q["number"], "block_ids": q["block_ids"]} for q in (g1["questions"] if g1 else [])],
                 "ignored_blocks": (g1 or {}).get("ignored_blocks", [])}
        verify_prompt = base_prompt + "\n\n" + extra.replace("{{DRAFT}}", json.dumps(draft, ensure_ascii=False))
        print(f"=== T{ti} pass2 verify call", flush=True)
        res2, cont2 = rg.call_api(verify_prompt, annotated, key)
        g2, err2, miss2 = rg.parse_grouping(cont2, set(block_ids)) if cont2 else (None, ["empty"], None)
        print("pass2", "err", err2, "missing", len(miss2 or []), flush=True)

        def report(tag, g, res):
            print(f"--- T{ti} {tag} usage", (res or {}).get("usage"), "finish", (res or {}).get("finish"), flush=True)
            if not g:
                return
            for qn in TARGETS.get(ti, ""):
                pass
            qn = TARGETS[ti]
            q = next((x for x in g["questions"] if str(x["number"]) == qn), None)
            print(f"  Q{qn} block_ids", q["block_ids"] if q else None, flush=True)
            owners = {}
            for qq in g["questions"]:
                for bid in qq["block_ids"]:
                    owners[bid] = f"Q{qq['number']}"
            for bid in g.get("ignored_blocks", []):
                owners[bid] = "IGNORED"
            for bid in (["B20"] if ti == 3 else ["B78", "B79"]):
                print("  ", bid, "->", owners.get(bid), flush=True)

        report("pass1", g1, res1)
        report("pass2", g2, res2)

        # Post-validation (deterministic): pass2 output must be a valid partition
        # (parse_grouping already enforces no duplicate/unknown ids); prefer pass2
        # only if it actually parses and is non-empty, else keep pass1.
        chosen = g2 if g2 else g1
        chosen_tag = "pass2" if g2 else "pass1"
        all_res[str(ti)] = dict(
            images=images,
            pass1=dict(grouping=g1, errors=err1, missing=miss1, response=res1,
                       content=cont1, prompt=base_prompt),
            pass2=dict(grouping=g2, errors=err2, missing=miss2, response=res2,
                       content=cont2, prompt=verify_prompt),
            chosen=chosen_tag,
            chosen_grouping=chosen,
        )
        (out / f"t{ti}_pass1.json").write_text(json.dumps(all_res[str(ti)]["pass1"], ensure_ascii=False, indent=2), encoding="utf8")
        (out / f"t{ti}_pass2.json").write_text(json.dumps(all_res[str(ti)]["pass2"], ensure_ascii=False, indent=2), encoding="utf8")

    (out / "summary.json").write_text(json.dumps({
        "experiment": "A1-42",
        "tasks": TASKS,
        "targets": TARGETS,
        "results": {k: dict(chosen=v["chosen"], grouping=v["chosen_grouping"]) for k, v in all_res.items()},
    }, ensure_ascii=False, indent=2), encoding="utf8")
    print("DONE", flush=True)


if __name__ == "__main__":
    main()