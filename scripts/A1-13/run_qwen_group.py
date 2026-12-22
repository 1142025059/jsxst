"""A1-13: use Qwen OCR/VLM models as the *grouping* step on the SAME A1-11 v3 candidate
blocks (block IDs only, no coordinates), identical prompt_v3/schema as A1-12.
"""
import argparse
import json
import re
import sys
import time
from datetime import datetime
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
PROJ = HERE.parents[1]
sys.path.insert(0, str(HERE))
from qwen_client import chat_images, extract_chat_text  # noqa: E402

A11 = PROJ / "data/A1-11"
CANDS = A11 / "candidates"
INPUT = A11 / "input"
PROMPT_FILE = PROJ / "scripts/A1-12/prompt_v3.txt"
SCHEMA_FILE = PROJ / "scripts/A1-11/schema.json"
BASE_OUT = PROJ / "data/A1-13"
TASKS = {1: ["t1-page1.jpg"], 2: ["t2-page1.jpg", "t2-page2.jpg"], 3: ["t3-page1.jpg"]}
PAD = (4, 3, 5, 4)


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


def strip_fences(text):
    if not isinstance(text, str):
        return ""
    t = text.strip()
    if t.startswith("```"):
        lines = t.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        t = "\n".join(lines).strip()
    return t


def repair_unbalanced(text):
    """Insert missing closing brace/bracket when the model closes an array while
    an object is still open (e.g. ["B30","B31"]],"ignored_blocks")."""
    out = []; stack = []; in_str = False; esc = False; changed = False
    for ch in text:
        if in_str:
            out.append(ch)
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True; out.append(ch); continue
        if ch == "{":
            stack.append("{"); out.append(ch); continue
        if ch == "[":
            stack.append("["); out.append(ch); continue
        if ch == "}":
            if stack and stack[-1] == "{":
                stack.pop()
            elif stack and stack[-1] == "[":
                out.append("]"); stack.pop()
                if stack and stack[-1] == "{":
                    stack.pop()
                changed = True
            out.append(ch); continue
        if ch == "]":
            if stack and stack[-1] == "[":
                stack.pop()
            elif stack and stack[-1] == "{":
                out.append("}"); stack.pop()
                if stack and stack[-1] == "[":
                    stack.pop()
                changed = True
            out.append(ch); continue
        out.append(ch)
    return "".join(out), changed


def parse_grouping(content_text, block_ids):
    text = strip_fences(content_text)
    if not text:
        return None, ["empty content"], None
    try:
        obj = json.loads(text)
    except ValueError as e:
        repaired, changed = repair_unbalanced(text)
        if changed:
            try:
                obj = json.loads(repaired)
            except ValueError:
                return None, [f"JSON parse error: {str(e)[:120]}"], None
        else:
            return None, [f"JSON parse error: {str(e)[:120]}"], None
    if not isinstance(obj, dict) or "questions" not in obj or not set(obj).issubset({"questions", "ignored_blocks"}):
        return None, ["top-level must have questions (and optional ignored_blocks) only"], None
    qs = obj["questions"]; ign = obj.get("ignored_blocks", [])
    if not isinstance(qs, list) or len(qs) == 0:
        return None, ["questions must be non-empty array"], None
    if not isinstance(ign, list):
        return None, ["ignored_blocks must be array"], None
    errors, seen, parsed = [], {}, []
    for i, q in enumerate(qs):
        if not isinstance(q, dict) or set(q.keys()) != {"number", "block_ids"}:
            errors.append(f"q{i+1}: keys must be exactly number,block_ids"); continue
        num = q["number"]
        if not isinstance(num, str) or not re.fullmatch(r"[0-9]{1,2}", num):
            errors.append(f"q{i+1}: number must be 1-2 digit string"); continue
        ids = q["block_ids"]
        if not isinstance(ids, list) or len(ids) == 0 or not all(isinstance(x, str) for x in ids):
            errors.append(f"q{i+1}: block_ids must be non-empty string array"); continue
        bad = [x for x in ids if x not in block_ids]
        if bad:
            errors.append(f"q{i+1}: unknown block ids {bad[:5]}"); continue
        for x in ids:
            if x in seen:
                errors.append(f"duplicate block id {x} (q{seen[x]} and q{i+1})")
            seen[x] = i + 1
        parsed.append(dict(number=num, block_ids=ids, idx=i + 1))
    for x in ign:
        if not isinstance(x, str) or x not in block_ids:
            errors.append(f"unknown ignored block id {x}"); continue
        if x in seen:
            errors.append(f"duplicate block id {x} (q{seen[x]} and ignored)"); continue
        seen[x] = "ignored"
    if errors:
        return None, errors[:12], None
    missing = [x for x in block_ids if x not in seen]
    return dict(questions=parsed, ignored_blocks=list(ign), missing_blocks=missing), [], missing


def build_predictions(ti, images, blocks, grouping, out_dir):
    by_id = {b["id"]: b for b in blocks}
    pages = [Image.open(INPUT / n).convert("RGB") for n in images]
    crops = out_dir / "crops/predicted"
    crops.mkdir(parents=True, exist_ok=True)
    qs_out = []
    for qi, g in enumerate(grouping["questions"], 1):
        ids = sorted(g["block_ids"], key=lambda x: int(x[1:]))
        runs = []
        for bid in ids:
            b = by_id[bid]; key = (b["page"], b["column"])
            if runs and runs[-1][0] == key:
                runs[-1][1].append(b)
            else:
                runs.append((key, [b]))
        frags = []
        for (page, column), bs in runs:
            W, H = pages[page - 1].size
            x0 = max(0, min(b["x0"] for b in bs) - PAD[0])
            y0 = max(0, min(b["y0"] for b in bs) - PAD[1])
            x1 = min(W, max(b["x1"] for b in bs) + PAD[2])
            y1 = min(H, max(b["y1"] for b in bs) + PAD[3])
            frags.append(dict(page=page, column=column, bbox=[int(x0), int(y0), int(x1), int(y1)]))
        q = dict(id=qi, number=g["number"], fragments=frags)
        parts = [pages[f["page"] - 1].crop(tuple(f["bbox"])) for f in q["fragments"]]
        canvas = Image.new("RGB", (max(p.width for p in parts) + 20, sum(p.height + 12 for p in parts) + 8), "white")
        yy = 10
        for p in parts:
            canvas.paste(p, (10, yy)); yy += p.height + 12
        op = crops / f"t{ti}-grp-{q['id']:02d}.png"
        canvas.save(op)
        q["full_image"] = f"crops/predicted/{op.name}"
        qs_out.append(q)
    return qs_out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--live", action="store_true")
    args = ap.parse_args()
    if not args.live:
        raise SystemExit("pass --live")
    out_dir = BASE_OUT / args.tag
    if (out_dir / "predictions.json").exists():
        raise FileExistsError(out_dir)
    raw_dir = out_dir / "raw"; raw_dir.mkdir(parents=True, exist_ok=True)
    tasks_out, timing = [], []
    calls = 0; total_usage = {}; t_all = time.perf_counter()
    for ti, images in TASKS.items():
        blocks = json.loads((CANDS / f"t{ti}/blocks.json").read_text(encoding="utf8"))["blocks"]
        block_ids = {b["id"] for b in blocks}
        annotated = [CANDS / f"t{ti}/page{pi}_annot.jpg" for pi in range(1, len(images) + 1)]
        prompt = build_prompt(ti, blocks, images)
        t0 = time.perf_counter(); res = None; grouping = None; err = None; content = ""
        attempts = []
        prompt_used = prompt
        for k_attempt in range(1, 3):
            try:
                res = chat_images(args.model, annotated, prompt_used, max_tokens=4096)
                calls += 1
                content = extract_chat_text(res)
                data = res.get("data") or {}
                usage = data.get("usage") or {}
                for k, v in usage.items():
                    if isinstance(v, (int, float)) and not isinstance(v, bool):
                        total_usage[k] = total_usage.get(k, 0) + v
                parsed, errs, missing = parse_grouping(content, block_ids)
                entry = dict(task=ti, attempt=k_attempt, model=args.model, prompt=prompt_used,
                             response=dict(status=res["status"], seconds=res["seconds"], usage=usage,
                                           finish=(data.get("choices") or [{}])[0].get("finish_reason"),
                                           content=content, request=res["request_meta"]),
                             validation_errors=errs, missing_blocks=missing)
                (raw_dir / f"t{ti}-attempt{k_attempt}.json").write_text(json.dumps(entry, ensure_ascii=False, indent=2), encoding="utf8")
                attempts.append(dict(attempt=k_attempt, seconds=res["seconds"], finish=entry["response"]["finish"],
                                     validation_errors=errs, missing_blocks=len(missing or []) if missing is not None else None))
                if not errs and parsed is not None:
                    grouping = parsed; err = None
                    break
                err = "; ".join(errs[:8]) if errs else "validation failed"
                if k_attempt < 2:
                    prompt_used = prompt + ("\n\n上一次输出未通过校验：" + "；".join(errs[:8]) +
                                            "。请重新只输出符合 JSON Schema 的完整分组结果，覆盖全部候选 ID 且不重复，不要输出 Markdown 代码块。")
            except Exception as e:
                err = f"{type(e).__name__}: {e}"
                calls += 1
                res = dict(seconds=0, status=-1)
                attempts.append(dict(attempt=k_attempt, error=err))
                if k_attempt >= 2:
                    break
        qs = []
        if grouping is not None:
            qs = build_predictions(ti, images, blocks, grouping, out_dir)
        wall = round(time.perf_counter() - t0, 3)
        tasks_out.append(dict(task=ti, images=images, questions=qs, seconds=wall,
                              api_seconds=(res or {}).get("seconds", 0), error=err,
                              attempts=attempts, grouping=grouping, block_count=len(blocks)))
        timing.append(dict(task=ti, blocks=len(blocks), seconds=wall, error=err,
                           predicted_questions=len(qs), predicted_fragments=sum(len(q["fragments"]) for q in qs)))
        print(f"{args.tag} {args.model} task {ti}: q={len(qs)} frags={sum(len(q['fragments']) for q in qs)} err={err}", flush=True)
    doc = dict(experiment="A1-13", variant=args.tag, model=args.model,
               created_at=datetime.now().astimezone().isoformat(timespec="seconds"),
               method="same A1-11 v3 candidate blocks + A1-12 prompt_v3 grouping (block_ids only) -> deterministic bbox union/pad",
               prompt_template=PROMPT_FILE.read_text(encoding="utf8"),
               tasks=tasks_out, total=dict(tasks=len(tasks_out), calls=calls,
                                           predicted_questions=sum(len(t["questions"]) for t in tasks_out),
                                           predicted_fragments=sum(len(q["fragments"]) for t in tasks_out for q in t["questions"]),
                                           seconds=round(time.perf_counter() - t_all, 3),
                                           usage=total_usage))
    (out_dir / "predictions.json").write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf8")
    (out_dir / "timing.json").write_text(json.dumps(dict(total=doc["total"], tasks=timing), ensure_ascii=False, indent=2), encoding="utf8")
    print("TOTAL", json.dumps(doc["total"], ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
