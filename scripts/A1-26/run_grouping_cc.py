"""A1-26 grouping runner: CC-rule candidate blocks -> deepseek-flash grouping (image-driven, no OCR text).

Reuses A1-23/run_grouping.py helpers (call_api, parse_grouping, build_predictions, save_new)
but with A1-26 prompt (prompt_v3_cc.txt), text-less block table and A1-26 paths.
"""
import argparse
import hashlib
import importlib.util
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
PROJ = HERE.parents[1]
WORK = PROJ / "data/A1-26"
INPUT = PROJ / "data/A1-24/input"
OUT_DIR = WORK / "group_prompt_v3"
PROMPT_FILE = HERE / "prompt_v3_cc.txt"
SCHEMA_FILE = PROJ / "scripts/A1-23/schema.json"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def table_text_cc(blocks):
    lines = []
    for b in blocks:
        kind = "图" if b["kind"] == "figure" else "文"
        lines.append(f"{b['id']} | p{b['page']} c{b['column']} | {kind} | [{b['x0']},{b['y0']},{b['x1']},{b['y1']}]")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--live", action="store_true")
    args = ap.parse_args()
    if not args.live:
        raise SystemExit("pass --live")
    if (OUT_DIR / "predictions.json").exists() or (OUT_DIR / "freeze.json").exists():
        raise FileExistsError("grouping first run exists")
    key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if not key:
        raise SystemExit("DEEPSEEK_API_KEY not set")
    rg = load(PROJ / "scripts/A1-23/run_grouping.py", "rg23_for_a126")
    rg.DATA = WORK
    rg.INPUT = INPUT
    rg.CANDS = WORK / "candidates"
    rg.TASKS = {int(k): v for k, v in json.loads((WORK / "tasks.json").read_text(encoding="utf8")).items()}
    rg.OUT_DIR = OUT_DIR
    rg.PROMPT_FILE = PROMPT_FILE
    rg.SCHEMA_FILE = SCHEMA_FILE
    rg.table_text = table_text_cc
    rg.MAX_ATTEMPTS = 3  # A1-26: no OCR text -> VLM more error-prone; allow 2 retries
    tasks = rg.TASKS
    freeze = dict(
        experiment="A1-26", variant="group_prompt_v3_cc", created_at=datetime.now().astimezone().isoformat(timespec="seconds"),
        model=rg.MODEL, host=rg.HOST, path=rg.PATH, params=rg.PARAMS, temperature=rg.TEMPERATURE,
        max_tokens=rg.MAX_TOKENS, response_format={"type": "json_object"}, max_attempts=rg.MAX_ATTEMPTS, pad=rg.PAD,
        dataset="A1-26: CC-rule candidate blocks (no OCR) on A1-24 T8/T12/T13/T16/T17",
        inference_inputs="annotated pages (CC-rule blocks) + text-less block list (id/page/col/kind/bbox); no OCR text, no reference labels",
        files={
            "run_grouping_cc.py": sha(HERE / "run_grouping_cc.py"),
            "prompt_v3_cc.txt": sha(PROMPT_FILE),
            "schema.json": sha(SCHEMA_FILE),
            "build_candidates_cc.py": sha(HERE / "build_candidates_cc.py"),
            "split_images_v6.py": sha(PROJ / "scripts/A1-06/split_images_v6.py"),
            "candidates/overview.json": sha(WORK / "candidates/overview.json"),
            **{f"candidates/t{ti}/blocks.json": sha(WORK / f"candidates/t{ti}/blocks.json") for ti in tasks},
            **{f"input/{n}": sha(INPUT / n) for ti, imgs in tasks.items() for n in imgs},
        },
        prompt_template=PROMPT_FILE.read_text(encoding="utf8"),
        schema=json.loads(SCHEMA_FILE.read_text(encoding="utf8")),
    )
    rg.save_new(OUT_DIR / "freeze.json", freeze)
    raw_dir = OUT_DIR / "raw"
    tasks_out, timing = [], []
    total_usage = {}
    calls = 0
    t_all = time.perf_counter()
    for ti, images in tasks.items():
        blocks = json.loads((WORK / f"candidates/t{ti}/blocks.json").read_text(encoding="utf8"))["blocks"]
        block_ids = {b["id"] for b in blocks}
        annotated = [WORK / f"candidates/t{ti}/page{pi}_annot.jpg" for pi in range(1, len(images) + 1)]
        base_prompt = rg.build_prompt(ti, blocks, images)
        t0 = time.perf_counter()
        grouping, err_final = None, None
        prompt_used = base_prompt
        api_s = 0.0
        usage_total = {}
        attempts = []
        for k in range(1, rg.MAX_ATTEMPTS + 1):
            res, text = rg.call_api(prompt_used, annotated, key)
            calls += 1
            api_s += res.get("seconds", 0.0)
            usage = res.get("usage") or {}
            for kk, vv in usage.items():
                if isinstance(vv, (int, float)) and not isinstance(vv, bool):
                    usage_total[kk] = usage_total.get(kk, 0) + vv
                    total_usage[kk] = total_usage.get(kk, 0) + vv
            entry = dict(attempt=k, task=ti, images=[p.name for p in annotated], prompt=prompt_used, response=res)
            if res.get("error"):
                entry["validation_errors"] = None
                rg.save_new(raw_dir / f"t{ti}-attempt{k}.json", entry)
                attempts.append(dict(attempt=k, status=res.get("status"), error=res.get("error"),
                                     seconds=res.get("seconds"), usage=usage, validation=False))
                err_final = res.get("error")
                if res.get("status") in (401, 402, 403):
                    break
                time.sleep(1.0)
                continue
            parsed, errs, missing = rg.parse_grouping(text, block_ids)
            entry["validation_errors"] = errs
            entry["missing_blocks"] = missing
            rg.save_new(raw_dir / f"t{ti}-attempt{k}.json", entry)
            attempts.append(dict(attempt=k, status=res.get("status"), error=None,
                                 reported_model=res.get("reported_model"), finish=res.get("finish"),
                                 seconds=res.get("seconds"), usage=usage,
                                 validation=(len(errs) == 0), validation_errors=errs,
                                 missing_blocks=len(missing or []),
                                 grouping_questions=len(parsed["questions"]) if parsed else 0))
            if not errs and parsed is not None:
                grouping, err_final = parsed, None
                break
            err_final = "; ".join(errs[:8]) if errs else "validation failed"
            if k < rg.MAX_ATTEMPTS:
                prompt_used = base_prompt + ("\n\n上一次输出未通过校验：" + "；".join(errs[:8]) +
                                             "。请重新只输出符合 JSON Schema 的完整分组结果，覆盖全部候选 ID 且不重复。")
                time.sleep(1.0)
        if grouping is None:
            qs = []
        else:
            qs = rg.build_predictions(ti, images, blocks, grouping)
            for q in qs:
                parts = []
                pages_pil = [Image.open(INPUT / n).convert("RGB") for n in images]
                for f in q["fragments"]:
                    parts.append(pages_pil[f["page"] - 1].crop(tuple(f["bbox"])))
                canvas = Image.new("RGB", (max(p.width for p in parts) + 20, sum(p.height + 12 for p in parts) + 8), "white")
                yy = 10
                for p in parts:
                    canvas.paste(p, (10, yy))
                    yy += p.height + 12
                op = OUT_DIR / f"crops/predicted/t{ti}-grp-{q['id']:02d}.png"
                canvas.save(op)
                q["full_image"] = f"crops/predicted/{op.name}"
        wall = round(time.perf_counter() - t0, 3)
        tasks_out.append(dict(task=ti, images=images, questions=qs, seconds=wall,
                              api_seconds=round(api_s, 3), attempts=attempts,
                              usage=usage_total, error=err_final,
                              grouping=grouping if grouping else None,
                              block_count=len(blocks)))
        timing.append(dict(task=ti, blocks=len(blocks), calls=len(attempts), seconds=wall,
                           api_seconds=round(api_s, 3), usage=usage_total, error=err_final,
                           predicted_questions=len(qs),
                           predicted_fragments=sum(len(q["fragments"]) for q in qs)))
        print(f"A1-26 group_prompt_v3_cc task {ti}: blocks={len(blocks)} q={len(qs)} frags={sum(len(q['fragments']) for q in qs)} "
              f"attempts={len(attempts)} api_s={api_s:.2f} err={err_final} missing={attempts[-1].get('missing_blocks') if attempts else None}", flush=True)
    summary = dict(experiment="A1-26", variant="group_prompt_v3_cc",
                   created_at=datetime.now().astimezone().isoformat(timespec="seconds"),
                   model=rg.MODEL,
                   reported_models=sorted({a.get("reported_model") for t in tasks_out for a in t["attempts"] if a.get("reported_model")}),
                   method="CC-rule candidate blocks (no OCR text) -> VLM block grouping (image-driven) -> deterministic bbox union/pad -> crop",
                   tasks=tasks_out,
                   total=dict(tasks=len(tasks_out), calls=calls,
                              predicted_questions=sum(len(t["questions"]) for t in tasks_out),
                              predicted_fragments=sum(len(q["fragments"]) for t in tasks_out for q in t["questions"]),
                              seconds=round(time.perf_counter() - t_all, 3),
                              api_seconds=round(sum(t["api_seconds"] for t in tasks_out), 3),
                              usage=total_usage))
    rg.save_new(OUT_DIR / "predictions.json", summary)
    rg.save_new(OUT_DIR / "timing.json", dict(experiment="A1-26", variant="group_prompt_v3_cc", tasks=timing, total=summary["total"]))
    print("TOTAL", json.dumps(summary["total"], ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()