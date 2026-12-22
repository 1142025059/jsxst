"""A1-09: pure-VLM baseline on the 3-Task validation tier (pilot4_v3).

Input: 3 Tasks / 4 pages (released original page images only; no OCR, no labels).
Model: DeepSeek API deepseek-flash (user designated latest December version),
       chat completions, temperature 0, thinking disabled, json_object mode,
       JSON Schema embedded in prompt + local strict validation.
Output: per-task question numbers and fragments (page, bbox in original pixels).
Writes raw responses, predictions, renders crops, timing and usage under data/A1-09/.
"""
import argparse
import base64
import hashlib
import http.client
import json
import math
import os
import re
import sys
import time
from datetime import datetime
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
PROJ = HERE.parents[1]
DATA = PROJ / "data/A1-09"
INPUT = DATA / "input"
RAW = DATA / "raw"
PROMPT_FILE = HERE / "prompt.txt"
SCHEMA_FILE = HERE / "schema.json"

HOST = "api.deepseek.com"
PATH = "/chat/completions"
MODEL = "deepseek-flash"
PARAMS = {"thinking": {"type": "disabled"}}
TEMPERATURE = 0
MAX_TOKENS = 4096
MAX_ATTEMPTS = 2
TASKS = [
    dict(task=1, images=["t1-page1.jpg"]),
    dict(task=2, images=["t2-page1.jpg", "t2-page2.jpg"]),
    dict(task=3, images=["t3-page1.jpg"]),
]


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha256_file(p):
    return sha256_bytes(Path(p).read_bytes())


def build_prompt(images):
    schema = json.loads(SCHEMA_FILE.read_text(encoding="utf8"))
    schema_text = json.dumps(schema, ensure_ascii=False, separators=(",", ":"))
    sizes = []
    for i, name in enumerate(images, 1):
        im = Image.open(INPUT / name)
        sizes.append(f"第{i}页 {im.width}×{im.height} 像素")
    pages = "本 Task 页面尺寸（宽×高，按页序）：" + "；".join(sizes) + "。"
    text = PROMPT_FILE.read_text(encoding="utf8")
    text = text.replace("{{N}}", str(len(images))).replace("{{PAGES}}", pages).replace("{{SCHEMA}}", schema_text)
    return text


def build_content(prompt, images):
    content = [dict(type="text", text=prompt)]
    for name in images:
        data = (INPUT / name).read_bytes()
        url = "data:image/jpeg;base64," + base64.b64encode(data).decode("ascii")
        content.append(dict(type="image_url", image_url=dict(url=url)))
    return content


def call_api(content, key):
    body = dict(model=MODEL, messages=[dict(role="user", content=content)],
                temperature=TEMPERATURE, max_tokens=MAX_TOKENS, stream=False, **PARAMS)
    body["response_format"] = {"type": "json_object"}
    # metadata copy without base64 payload
    meta_body = json.loads(json.dumps(body))
    for part in meta_body["messages"][0]["content"]:
        if part.get("type") == "image_url":
            part["image_url"]["url"] = "<image-base64-omitted>"
    result = dict(request_meta=dict(model=MODEL, host=HOST, path=PATH, body=meta_body))
    conn = http.client.HTTPSConnection(HOST, timeout=180)
    t0 = time.perf_counter()
    try:
        conn.request("POST", PATH, json.dumps(body, ensure_ascii=False).encode("utf-8"),
                     {"Content-Type": "application/json", "Authorization": "Bearer " + key})
        r = conn.getresponse()
        raw = r.read()
        result["status"] = r.status
        result["seconds"] = round(time.perf_counter() - t0, 3)
        text = raw.decode("utf-8", "replace")
        if key and key in text:
            raise RuntimeError("reflected credential in response")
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
            result["body_head"] = text[:300]
            return result, None
        result["reported_model"] = data.get("model")
        result["usage"] = data.get("usage")
        result["response_id"] = data.get("id")
        try:
            choice = data["choices"][0]
            result["finish"] = choice.get("finish_reason")
            content_text = choice["message"]["content"]
            result["content"] = content_text
            return result, content_text
        except (KeyError, IndexError, TypeError):
            result["error"] = "unexpected_response_shape"
            result["response_keys"] = list(data)[:10]
            return result, None
    except Exception as e:
        result["seconds"] = round(time.perf_counter() - t0, 3)
        result["error"] = type(e).__name__
        return result, None
    finally:
        conn.close()


def validate_and_parse(content_text, images):
    """Return (questions, errors). Strict schema + coordinate bounds validation."""
    errors = []
    if not isinstance(content_text, str) or not content_text.strip():
        return None, ["empty content"]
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
        return None, [f"JSON parse error: {str(e)[:120]}"]
    if not isinstance(obj, dict) or set(obj.keys()) != {"questions"}:
        return None, ["top-level must be object with only key 'questions'"]
    qs = obj["questions"]
    if not isinstance(qs, list) or len(qs) == 0:
        return None, ["questions must be non-empty array"]
    sizes = []
    for name in images:
        im = Image.open(INPUT / name)
        sizes.append((im.width, im.height))
    parsed = []
    for i, q in enumerate(qs):
        if not isinstance(q, dict) or set(q.keys()) != {"number", "fragments"}:
            errors.append(f"q{i+1}: keys must be exactly number, fragments")
            continue
        num = q["number"]
        if not isinstance(num, str) or not re.fullmatch(r"[0-9]{1,2}", num):
            errors.append(f"q{i+1}: number must be 1-2 digit string")
            continue
        frs = q["fragments"]
        if not isinstance(frs, list) or len(frs) == 0:
            errors.append(f"q{i+1}: fragments must be non-empty array")
            continue
        out_frs = []
        for j, fr in enumerate(frs):
            if not isinstance(fr, dict) or set(fr.keys()) != {"page", "bbox"}:
                errors.append(f"q{i+1}.f{j+1}: keys must be exactly page, bbox")
                continue
            page = fr["page"]
            if isinstance(page, bool) or not isinstance(page, int) or not (1 <= page <= len(images)):
                errors.append(f"q{i+1}.f{j+1}: page must be integer in 1..{len(images)}")
                continue
            bb = fr["bbox"]
            if not isinstance(bb, list) or len(bb) != 4:
                errors.append(f"q{i+1}.f{j+1}: bbox must be [x0,y0,x1,y1]")
                continue
            if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)) for v in bb):
                errors.append(f"q{i+1}.f{j+1}: bbox values must be finite numbers")
                continue
            vals = [int(round(float(v))) for v in bb]
            W, H = sizes[page - 1]
            x0, y0, x1, y1 = vals
            if x0 < -2 or y0 < -2 or x1 > W + 2 or y1 > H + 2:
                errors.append(f"q{i+1}.f{j+1}: bbox {vals} out of page {page} bounds {W}x{H}")
                continue
            x0, y0 = max(0, x0), max(0, y0)
            x1, y1 = min(W, x1), min(H, y1)
            if not (x0 < x1 and y0 < y1):
                errors.append(f"q{i+1}.f{j+1}: bbox must satisfy x0<x1 and y0<y1 ({vals})")
                continue
            out_frs.append(dict(page=page, bbox=[x0, y0, x1, y1]))
        if len(out_frs) != len(frs):
            continue
        parsed.append(dict(number=num, fragments=out_frs))
    if errors:
        return None, errors[:12]
    if len(parsed) != len(qs):
        return None, ["some questions invalid"]
    for i, q in enumerate(parsed, 1):
        q["id"] = i
    return parsed, []


def render(images_pil, q, out_path):
    parts = [images_pil[f["page"] - 1].crop(tuple(f["bbox"])) for f in q["fragments"]]
    canvas = Image.new("RGB", (max(p.width for p in parts) + 20, sum(p.height + 12 for p in parts) + 8), "white")
    y = 10
    for p in parts:
        canvas.paste(p, (10, y))
        y += p.height + 12
    canvas.save(out_path)


def save_new(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--live", action="store_true", help="actually call the API")
    args = ap.parse_args()
    if not args.live:
        raise SystemExit("Dry run only: pass --live to call the API (will create fresh files, never overwrite).")

    key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if not key:
        raise SystemExit("DEEPSEEK_API_KEY is not set in this process environment")
    for p in [DATA / "predictions.json", DATA / "freeze.json"]:
        if p.exists():
            raise FileExistsError(f"{p} exists; A1-09 first run must not be overwritten")
    RAW.mkdir(parents=True, exist_ok=True)
    crops = DATA / "crops/predicted"
    crops.mkdir(parents=True, exist_ok=True)

    frozen_script = HERE / "frozen/run_a1_09.py"
    if not frozen_script.exists() or sha256_file(frozen_script) != sha256_file(HERE / "run_a1_09.py"):
        raise RuntimeError("frozen run_a1_09.py missing or differs from working script")
    freeze = dict(
        experiment="A1-09",
        created_at=datetime.now().astimezone().isoformat(timespec="seconds"),
        model=MODEL, host=HOST, path=PATH, params=PARAMS,
        temperature=TEMPERATURE, max_tokens=MAX_TOKENS,
        response_format={"type": "json_object"},
        max_attempts=MAX_ATTEMPTS,
        dataset="3-Task validation tier (pilot4_v3)",
        tasks=[dict(task=t["task"], images=t["images"]) for t in TASKS],
        inference_inputs="original page images only; no OCR, no labels, no question counts",
        files={
            "run_a1_09.py": sha256_file(HERE / "run_a1_09.py"),
            "frozen/run_a1_09.py": sha256_file(frozen_script),
            "prompt.txt": sha256_file(PROMPT_FILE),
            "schema.json": sha256_file(SCHEMA_FILE),
            **{f"input/{n}": sha256_file(INPUT / n) for t in TASKS for n in t["images"]},
        },
        prompt_template=PROMPT_FILE.read_text(encoding="utf8"),
        schema=json.loads(SCHEMA_FILE.read_text(encoding="utf8")),
    )
    save_new(DATA / "freeze.json", freeze)

    tasks_out, timing = [], []
    for t in TASKS:
        ti = t["task"]
        images = t["images"]
        base_prompt = build_prompt(images)
        images_pil = [Image.open(INPUT / n).convert("RGB") for n in images]
        task_start = time.perf_counter()
        attempts = []
        final_q = None
        final_err = None
        prompt_used = base_prompt
        api_seconds = 0.0
        usage_total = {}
        for k in range(1, MAX_ATTEMPTS + 1):
            content = build_content(prompt_used, images)
            res, text = call_api(content, key)
            api_seconds += res.get("seconds", 0.0)
            usage = res.get("usage") or {}
            for kk, vv in usage.items():
                if isinstance(vv, (int, float)) and not isinstance(vv, bool):
                    usage_total[kk] = usage_total.get(kk, 0) + vv
            entry = dict(attempt=k, prompt=prompt_used, response=res)
            if res.get("error"):
                entry["validation_errors"] = None
                save_new(RAW / f"task{ti}-attempt{k}.json", entry)
                attempts.append(dict(attempt=k, status=res.get("status"), error=res.get("error"),
                                     error_code=res.get("error_code"), seconds=res.get("seconds"),
                                     usage=usage, validation=False))
                final_err = res.get("error")
                if res.get("status") in (401, 402, 403):
                    break
                time.sleep(1.0)
                continue
            parsed, errs = validate_and_parse(text, images)
            entry["validation_errors"] = errs
            save_new(RAW / f"task{ti}-attempt{k}.json", entry)
            attempts.append(dict(attempt=k, status=res.get("status"), error=None,
                                 reported_model=res.get("reported_model"), finish=res.get("finish"),
                                 seconds=res.get("seconds"), usage=usage,
                                 validation=(len(errs) == 0), validation_errors=errs,
                                 content_chars=len(text or "")))
            if not errs and parsed is not None:
                final_q = parsed
                final_err = None
                break
            final_err = "; ".join(errs[:8]) if errs else "unknown validation failure"
            if k < MAX_ATTEMPTS:
                prompt_used = base_prompt + ("\n\n上一次输出未通过校验：" + "；".join(errs[:8]) +
                                             "。请严格按要求重新只输出符合 JSON Schema 的 JSON 对象。")
                time.sleep(1.0)
        wall = round(time.perf_counter() - task_start, 3)
        if final_q is None:
            final_q = []
        for q in final_q:
            out_png = crops / f"t{ti}-vlm-{q['id']:02d}.png"
            render(images_pil, q, out_png)
            q["full_image"] = f"crops/predicted/{out_png.name}"
        task_obj = dict(task=ti, images=images, questions=final_q,
                        seconds=wall, api_seconds=round(api_seconds, 3),
                        attempts=attempts, usage=usage_total, error=final_err)
        tasks_out.append(task_obj)
        timing.append(dict(task=ti, images=images, attempts=len(attempts), seconds=wall,
                           api_seconds=round(api_seconds, 3),
                           predicted_questions=len(final_q),
                           predicted_fragments=sum(len(q["fragments"]) for q in final_q),
                           usage=usage_total, error=final_err))
        print(f"A1-09 task {ti}: questions={len(final_q)} fragments={sum(len(q['fragments']) for q in final_q)} "
              f"attempts={len(attempts)} api_seconds={api_seconds:.2f} wall={wall:.2f} error={final_err}", flush=True)

    total_usage = {}
    for t in tasks_out:
        for kk, vv in (t.get("usage") or {}).items():
            if isinstance(vv, (int, float)) and not isinstance(vv, bool):
                total_usage[kk] = total_usage.get(kk, 0) + vv
    summary = dict(
        experiment="A1-09", created_at=datetime.now().astimezone().isoformat(timespec="seconds"),
        model=MODEL, reported_models=sorted({a.get("reported_model") for t in tasks_out for a in t["attempts"] if a.get("reported_model")}),
        tasks=tasks_out,
        total=dict(tasks=len(tasks_out), calls=sum(len(t["attempts"]) for t in tasks_out),
                   predicted_questions=sum(len(t["questions"]) for t in tasks_out),
                   predicted_fragments=sum(len(q["fragments"]) for t in tasks_out for q in t["questions"]),
                   seconds=round(sum(t["seconds"] for t in tasks_out), 3),
                   api_seconds=round(sum(t["api_seconds"] for t in tasks_out), 3),
                   usage=total_usage),
    )
    save_new(DATA / "predictions.json", summary)
    save_new(DATA / "timing.json", dict(experiment="A1-09", tasks=timing, total=summary["total"]))
    print("TOTAL", json.dumps(summary["total"], ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
