"""A1-11: OCR/image candidate blocks + VLM semantic grouping (no VLM coordinates).

VLM receives annotated page images (block IDs) and block list; returns
  {"questions":[{"number":"1","block_ids":["B.."]}], "ignored_blocks":[..]}
Program deterministically builds fragments from block bboxes (group by page/column),
pads, crops and saves predictions compatible with A1-03 scoring.
Validation set only: 3 Task / 4 pages / 35 questions / 37 reference fragments.
"""
import argparse
import base64
import hashlib
import http.client
import json
import math
import os
import re
import time
from datetime import datetime
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
PROJ = HERE.parents[1]
DATA = PROJ / "data/A1-21"
INPUT = DATA / "input"
CANDS = DATA / "candidates"
PROMPT_FILE = HERE / "prompt_v3.txt"
SCHEMA_FILE = HERE / "schema.json"
OUT_DIR = DATA / "group_prompt_v3"
HOST = "api.deepseek.com"
PATH = "/chat/completions"
MODEL = "deepseek-flash"
PARAMS = {"thinking": {"type": "disabled"}}
TEMPERATURE = 0
MAX_TOKENS = 4096
MAX_ATTEMPTS = 2
TASKS = {
    1: ["t1-page1.jpg", "t1-page2.jpg", "t1-page3.jpg", "t1-page4.jpg"],
    2: ["t2-page1.jpg", "t2-page2.jpg", "t2-page3.jpg", "t2-page4.jpg"],
    3: ["t3-page1.jpg", "t3-page2.jpg", "t3-page3.jpg"],
    4: ["t4-page1.jpg", "t4-page2.jpg"],
    5: ["t5-page1.jpg", "t5-page2.jpg"],
    6: ["t6-page1.jpg", "t6-page2.jpg", "t6-page3.jpg", "t6-page4.jpg"],
    7: ["t7-page1.jpg", "t7-page2.jpg", "t7-page3.jpg", "t7-page4.jpg"],
    8: ["t8-page1.jpg", "t8-page2.jpg"],
    9: ["t9-page1.jpg", "t9-page2.jpg"],
}
PAD = (4, 3, 5, 4)


def sha256_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def save_new(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def table_text(blocks):
    lines = []
    for b in blocks:
        txt = re.sub(r"\s+", " ", b["text"]).strip()
        if len(txt) > 90:
            txt = txt[:88] + "…"
        kind = "图" if b["kind"] == "figure" else "文"
        lines.append(f"{b['id']} | p{b['page']} c{b['column']} | {kind} | [{b['x0']},{b['y0']},{b['x1']},{b['y1']}] | {txt}")
    return "\n".join(lines)


def build_prompt(ti, blocks, images):
    schema_text = json.dumps(json.loads(SCHEMA_FILE.read_text(encoding="utf8")), ensure_ascii=False, separators=(",", ":"))
    text = PROMPT_FILE.read_text(encoding="utf8")
    return (text.replace("{{N}}", str(len(images)))
                .replace("{{SCHEMA}}", schema_text)
                .replace("{{TABLE}}", table_text(blocks)))


def call_api(prompt, annotated_paths, key):
    content = [dict(type="text", text=prompt)]
    for p in annotated_paths:
        url = "data:image/jpeg;base64," + base64.b64encode(Path(p).read_bytes()).decode("ascii")
        content.append(dict(type="image_url", image_url=dict(url=url)))
    body = dict(model=MODEL, messages=[dict(role="user", content=content)],
                temperature=TEMPERATURE, max_tokens=MAX_TOKENS, stream=False, **PARAMS)
    body["response_format"] = {"type": "json_object"}
    meta = json.loads(json.dumps(body))
    for part in meta["messages"][0]["content"]:
        if part.get("type") == "image_url":
            part["image_url"]["url"] = "<image-base64-omitted>"
    result = dict(request_meta=dict(model=MODEL, host=HOST, path=PATH, body=meta))
    conn = http.client.HTTPSConnection(HOST, timeout=180)
    t0 = time.perf_counter()
    try:
        conn.request("POST", PATH, json.dumps(body, ensure_ascii=False).encode("utf8"),
                     {"Content-Type": "application/json", "Authorization": "Bearer " + key})
        r = conn.getresponse()
        raw = r.read()
        result["status"] = r.status
        result["seconds"] = round(time.perf_counter() - t0, 3)
        text = raw.decode("utf8", "replace")
        if key and key in text:
            raise RuntimeError("reflected credential")
        if r.status != 200:
            result["error"] = "http_failure"
            try:
                err = json.loads(text).get("error") or {}
                if isinstance(err, dict):
                    code = str(err.get("code") or "")
                    msg = str(err.get("message") or "")
                    if re.fullmatch(r"[A-Za-z0-9_.-]{1,64}", code) and "sk-" not in code:
                        result["error_code"] = code
                    if "sk-" not in msg:
                        result["error_message"] = msg[:300]
            except Exception:
                pass
            return result, None
        try:
            data = json.loads(text)
        except ValueError:
            result["error"] = "non_json_http_body"
            return result, None
        result["reported_model"] = data.get("model")
        result["usage"] = data.get("usage")
        try:
            choice = data["choices"][0]
            result["finish"] = choice.get("finish_reason")
            result["content"] = choice["message"]["content"]
            return result, choice["message"]["content"]
        except (KeyError, IndexError, TypeError):
            result["error"] = "unexpected_response_shape"
            return result, None
    except Exception as e:
        result["seconds"] = round(time.perf_counter() - t0, 3)
        result["error"] = type(e).__name__
        return result, None
    finally:
        conn.close()


def parse_grouping(content_text, block_ids):
    if not isinstance(content_text, str) or not content_text.strip():
        return None, ["empty content"], None
    text = content_text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    try:
        obj = json.loads(text)
    except ValueError as e:
        return None, [f"JSON parse error: {str(e)[:120]}"], None
    if not isinstance(obj, dict) or "questions" not in obj or not set(obj).issubset({"questions", "ignored_blocks"}):
        return None, ["top-level must have questions (and optional ignored_blocks) only"], None
    qs = obj["questions"]
    ign = obj.get("ignored_blocks", [])
    if not isinstance(qs, list) or len(qs) == 0:
        return None, ["questions must be non-empty array"], None
    if not isinstance(ign, list):
        return None, ["ignored_blocks must be array"], None
    errors, seen = [], {}
    parsed = []
    for i, q in enumerate(qs):
        if not isinstance(q, dict) or set(q.keys()) != {"number", "block_ids"}:
            errors.append(f"q{i+1}: keys must be exactly number,block_ids")
            continue
        num = q["number"]
        if not isinstance(num, str) or not re.fullmatch(r"[0-9]{1,2}", num):
            errors.append(f"q{i+1}: number must be 1-2 digit string")
            continue
        ids = q["block_ids"]
        if not isinstance(ids, list) or len(ids) == 0 or not all(isinstance(x, str) for x in ids):
            errors.append(f"q{i+1}: block_ids must be non-empty string array")
            continue
        bad = [x for x in ids if x not in block_ids]
        if bad:
            errors.append(f"q{i+1}: unknown block ids {bad[:5]}")
            continue
        for x in ids:
            if x in seen:
                errors.append(f"duplicate block id {x} (q{seen[x]} and q{i+1})")
            seen[x] = i + 1
        parsed.append(dict(number=num, block_ids=ids, idx=i + 1))
    for x in ign:
        if not isinstance(x, str) or x not in block_ids:
            errors.append(f"unknown ignored block id {x}")
            continue
        if x in seen:
            errors.append(f"duplicate block id {x} (q{seen[x]} and ignored)")
        seen[x] = "ignored"
    if errors:
        return None, errors[:12], None
    missing = [x for x in block_ids if x not in seen]
    return dict(questions=parsed, ignored_blocks=list(ign), missing_blocks=missing), [], missing


def build_predictions(ti, images, blocks, grouping):
    by_id = {b["id"]: b for b in blocks}
    pages = [Image.open(INPUT / n).convert("RGB") for n in images]
    crops = OUT_DIR / "crops/predicted"
    crops.mkdir(parents=True, exist_ok=True)
    qs_out = []
    for qi, g in enumerate(grouping["questions"], 1):
        ids = sorted(g["block_ids"], key=lambda x: int(x[1:]))
        # split into contiguous runs of same (page,column), preserving reading order
        runs = []
        for bid in ids:
            b = by_id[bid]
            key = (b["page"], b["column"])
            if runs and runs[-1][0] == key:
                runs[-1][1].append(b)
            else:
                runs.append((key, [b]))
        frags = []
        for (page, column), bs in runs:
            W, H = pages[page - 1].size
            x0 = min(b["x0"] for b in bs) - PAD[0]
            y0 = min(b["y0"] for b in bs) - PAD[1]
            x1 = max(b["x1"] for b in bs) + PAD[2]
            y1 = max(b["y1"] for b in bs) + PAD[3]
            x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
            frags.append(dict(page=page, column=column, bbox=[int(x0), int(y0), int(x1), int(y1)]))
        q = dict(id=qi, number=g["number"], fragments=frags)
        qs_out.append(q)
    return qs_out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--live", action="store_true")
    args = ap.parse_args()
    if not args.live:
        raise SystemExit("pass --live")
    if (OUT_DIR / "predictions.json").exists() or (OUT_DIR / "freeze.json").exists():
        raise FileExistsError("vlm_group first run exists")
    key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if not key:
        raise SystemExit("DEEPSEEK_API_KEY not set")
    fdir = HERE / "frozen/grouping"
    for name, src in [("run_grouping.py", HERE / "run_grouping.py"),
                      ("prompt_v3.txt", PROMPT_FILE), ("schema.json", SCHEMA_FILE)]:
        fp = fdir / name
        if not fp.exists() or sha256_file(fp) != sha256_file(src):
            raise RuntimeError(f"frozen mismatch {fp}")
    freeze = dict(
        experiment="A1-21", variant="group_prompt_v3", created_at=datetime.now().astimezone().isoformat(timespec="seconds"),
        model=MODEL, host=HOST, path=PATH, params=PARAMS, temperature=TEMPERATURE, max_tokens=MAX_TOKENS,
        response_format={"type": "json_object"}, max_attempts=MAX_ATTEMPTS, pad=PAD,
        dataset="9-Task V1 validation/regression tier (electronic_v1: dev 5 + test 4); A1-21 ink-aware snapped candidates (sub-line snap refinement)",
        inference_inputs="annotated pages + candidate block list (OCR + image residual); no reference labels",
        files={
            "run_grouping.py": sha256_file(HERE / "run_grouping.py"),
            "frozen/grouping/run_grouping.py": sha256_file(fdir / "run_grouping.py"),
            "frozen/grouping/prompt_v3.txt": sha256_file(fdir / "prompt_v3.txt"),
            "frozen/grouping/schema.json": sha256_file(fdir / "schema.json"),
            "build_candidates_snap.py": sha256_file(HERE / "build_candidates_snap.py"),
            "A1-17/extract_qwen35_ocr.py": sha256_file(PROJ / "scripts/A1-17/extract_qwen35_ocr.py"),
            "frozen/candidates/build_candidates_snap.py": sha256_file(fdir.parent / "candidates/build_candidates_snap.py"),
            "v6_layout.py": sha256_file(PROJ / "scripts/A1-06/split_images_v6.py"),
            "candidates/overview.json": sha256_file(CANDS / "overview.json"),
            **{f"candidates/t{ti}/blocks.json": sha256_file(CANDS / f"t{ti}/blocks.json") for ti in TASKS},
            **{f"input/{n}": sha256_file(INPUT / n) for ti, imgs in TASKS.items() for n in imgs},
        },
        prompt_template=PROMPT_FILE.read_text(encoding="utf8"),
        schema=json.loads(SCHEMA_FILE.read_text(encoding="utf8")),
    )
    save_new(OUT_DIR / "freeze.json", freeze)
    raw_dir = OUT_DIR / "raw"
    tasks_out, timing = [], []
    total_usage = {}
    calls = 0
    t_all = time.perf_counter()
    for ti, images in TASKS.items():
        blocks = json.loads((CANDS / f"t{ti}/blocks.json").read_text(encoding="utf8"))["blocks"]
        block_ids = {b["id"] for b in blocks}
        annotated = [CANDS / f"t{ti}/page{pi}_annot.jpg" for pi in range(1, len(images) + 1)]
        base_prompt = build_prompt(ti, blocks, images)
        t0 = time.perf_counter()
        attempts, grouping, err_final = [], None, None
        prompt_used = base_prompt
        api_s = 0.0
        usage_total = {}
        for k in range(1, MAX_ATTEMPTS + 1):
            res, text = call_api(prompt_used, annotated, key)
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
                save_new(raw_dir / f"t{ti}-attempt{k}.json", entry)
                attempts.append(dict(attempt=k, status=res.get("status"), error=res.get("error"),
                                     seconds=res.get("seconds"), usage=usage, validation=False))
                err_final = res.get("error")
                if res.get("status") in (401, 402, 403):
                    break
                time.sleep(1.0)
                continue
            parsed, errs, missing = parse_grouping(text, block_ids)
            entry["validation_errors"] = errs
            entry["missing_blocks"] = missing
            save_new(raw_dir / f"t{ti}-attempt{k}.json", entry)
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
            if k < MAX_ATTEMPTS:
                prompt_used = base_prompt + ("\n\n上一次输出未通过校验：" + "；".join(errs[:8]) +
                                             "。请重新只输出符合 JSON Schema 的完整分组结果，覆盖全部候选 ID 且不重复。")
                time.sleep(1.0)
        if grouping is None:
            qs = []
        else:
            qs = build_predictions(ti, images, blocks, grouping)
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
        print(f"A1-21 group_prompt_v3 task {ti}: blocks={len(blocks)} q={len(qs)} frags={sum(len(q['fragments']) for q in qs)} "
              f"attempts={len(attempts)} api_s={api_s:.2f} err={err_final} missing={attempts[-1].get('missing_blocks') if attempts else None}", flush=True)
    summary = dict(experiment="A1-21", variant="group_prompt_v3",
                   created_at=datetime.now().astimezone().isoformat(timespec="seconds"),
                   model=MODEL,
                   reported_models=sorted({a.get("reported_model") for t in tasks_out for a in t["attempts"] if a.get("reported_model")}),
                   method="candidate blocks (OCR lines + residual figure regions) -> VLM block grouping (no coords) -> deterministic bbox union/pad -> crop",
                   tasks=tasks_out,
                   total=dict(tasks=len(tasks_out), calls=calls,
                              predicted_questions=sum(len(t["questions"]) for t in tasks_out),
                              predicted_fragments=sum(len(q["fragments"]) for t in tasks_out for q in t["questions"]),
                              seconds=round(time.perf_counter() - t_all, 3),
                              api_seconds=round(sum(t["api_seconds"] for t in tasks_out), 3),
                              usage=total_usage))
    save_new(OUT_DIR / "predictions.json", summary)
    save_new(OUT_DIR / "timing.json", dict(experiment="A1-21", variant="group_prompt_v3", tasks=timing, total=summary["total"]))
    print("TOTAL", json.dumps(summary["total"], ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
