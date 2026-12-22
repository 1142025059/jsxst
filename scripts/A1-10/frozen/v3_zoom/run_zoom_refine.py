"""A1-10 v3_zoom: two-pass VLM local refinement of v1 rough boxes.

Stage 1 proposals come frozen from v1_norm1000. For each predicted fragment:
crop its page around the rough box (8% W / 10% H margin), ask the VLM to
output the tight bbox of that question inside the crop in 0-1000 normalized
coords, then map back to original page pixels.
No OCR / labels / question counts are used at inference.
"""
import base64
import hashlib
import http.client
import io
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
DATA = PROJ / "data/A1-10"
INPUT = DATA / "input"
OUT_DIR = DATA / "v3_zoom"
PROPOSAL = DATA / "v1_norm1000/predictions.json"
PROMPT_FILE = HERE / "prompts/v3_zoom_refine.txt"
SCHEMA_FILE = HERE / "schemas/v3_zoom_bbox.json"
HOST = "api.deepseek.com"
PATH = "/chat/completions"
MODEL = "deepseek-flash"
PARAMS = {"thinking": {"type": "disabled"}}
TEMPERATURE = 0
MAX_TOKENS = 512
MAX_ATTEMPTS = 2
MARGIN_X = 0.08
MARGIN_Y = 0.10
TASKS = [
    (1, ["t1-page1.jpg"]),
    (2, ["t2-page1.jpg", "t2-page2.jpg"]),
    (3, ["t3-page1.jpg"]),
]


def sha256_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def save_new(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def build_prompt(page, W, H, cx0, cy0, cx1, cy1, number):
    schema = json.loads(SCHEMA_FILE.read_text(encoding="utf8"))
    schema_text = json.dumps(schema, ensure_ascii=False, separators=(",", ":"))
    text = PROMPT_FILE.read_text(encoding="utf8")
    for k, v in {
        "{{PAGE}}": str(page), "{{W}}": str(W), "{{H}}": str(H),
        "{{CX0}}": str(cx0), "{{CY0}}": str(cy0), "{{CX1}}": str(cx1), "{{CY1}}": str(cy1),
        "{{NUMBER}}": str(number), "{{SCHEMA}}": schema_text,
    }.items():
        text = text.replace(k, v)
    return text


def call_api(prompt, crop_bytes, key):
    content = [dict(type="text", text=prompt),
               dict(type="image_url", image_url=dict(
                   url="data:image/jpeg;base64," + base64.b64encode(crop_bytes).decode("ascii")))]
    body = dict(model=MODEL, messages=[dict(role="user", content=content)],
                temperature=TEMPERATURE, max_tokens=MAX_TOKENS, stream=False, **PARAMS)
    body["response_format"] = {"type": "json_object"}
    meta = json.loads(json.dumps(body))
    meta["messages"][0]["content"][1]["image_url"]["url"] = "<image-base64-omitted>"
    result = dict(request_meta=dict(model=MODEL, host=HOST, path=PATH, body=meta))
    conn = http.client.HTTPSConnection(HOST, timeout=120)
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
            content_text = choice["message"]["content"]
            result["content"] = content_text
            return result, content_text
        except (KeyError, IndexError, TypeError):
            result["error"] = "unexpected_response_shape"
            return result, None
    except Exception as e:
        result["seconds"] = round(time.perf_counter() - t0, 3)
        result["error"] = type(e).__name__
        return result, None
    finally:
        conn.close()


def parse_bbox(content_text):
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
        return None, [f"JSON parse error: {str(e)[:100]}"]
    if not isinstance(obj, dict) or set(obj.keys()) != {"bbox"}:
        return None, ["must be object with only key bbox"]
    bb = obj["bbox"]
    if not isinstance(bb, list) or len(bb) != 4:
        return None, ["bbox must be 4 numbers"]
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)) for v in bb):
        return None, ["bbox values must be finite numbers"]
    vals = [int(round(float(v))) for v in bb]
    if any(v < 0 or v > 1000 for v in vals):
        return None, [f"bbox {vals} out of 0..1000"]
    if not (vals[0] < vals[2] and vals[1] < vals[3]):
        return None, [f"bbox must satisfy x0<x1, y0<y1: {vals}"]
    return vals, []


def main():
    live = "--live" in os.sys.argv
    if not live:
        raise SystemExit("pass --live")
    if (OUT_DIR / "predictions.json").exists() or (OUT_DIR / "freeze.json").exists():
        raise FileExistsError("v3_zoom already has results")
    key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if not key:
        raise SystemExit("DEEPSEEK_API_KEY not set")
    fdir = HERE / "frozen/v3_zoom"
    for name, src in [("run_zoom_refine.py", HERE / "run_zoom_refine.py"),
                      ("prompt.txt", PROMPT_FILE), ("schema.json", SCHEMA_FILE)]:
        fp = fdir / name
        if not fp.exists() or sha256_file(fp) != sha256_file(src):
            raise RuntimeError(f"frozen mismatch {fp}")
    prop = json.loads(PROPOSAL.read_text(encoding="utf8"))
    freeze = dict(
        experiment="A1-10", variant="v3_zoom", created_at=datetime.now().astimezone().isoformat(timespec="seconds"),
        model=MODEL, host=HOST, path=PATH, params=PARAMS, temperature=TEMPERATURE, max_tokens=MAX_TOKENS,
        response_format={"type": "json_object"}, max_attempts=MAX_ATTEMPTS,
        margin_x=MARGIN_X, margin_y=MARGIN_Y,
        dataset="3-Task validation tier (pilot4_v3)",
        proposal="data/A1-10/v1_norm1000/predictions.json",
        files={
            "run_zoom_refine.py": sha256_file(HERE / "run_zoom_refine.py"),
            "frozen/v3_zoom/run_zoom_refine.py": sha256_file(fdir / "run_zoom_refine.py"),
            "frozen/v3_zoom/prompt.txt": sha256_file(fdir / "prompt.txt"),
            "frozen/v3_zoom/schema.json": sha256_file(fdir / "schema.json"),
            "proposal_predictions.json": sha256_file(PROPOSAL),
            **{f"input/{n}": sha256_file(INPUT / n) for _, imgs in TASKS for n in imgs},
        },
        prompt_template=PROMPT_FILE.read_text(encoding="utf8"),
        schema=json.loads(SCHEMA_FILE.read_text(encoding="utf8")),
    )
    save_new(OUT_DIR / "freeze.json", freeze)
    (OUT_DIR / "crops/input").mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "crops/predicted").mkdir(parents=True, exist_ok=True)
    raw_dir = OUT_DIR / "raw"

    tasks_out, timing = [], []
    total_usage = {}
    all_calls = 0
    t0_all = time.perf_counter()
    for ti, images in TASKS:
        task_prop = next(t for t in prop["tasks"] if t["task"] == ti)
        pages = [Image.open(INPUT / n).convert("RGB") for n in images]
        task_t0 = time.perf_counter()
        new_questions = []
        task_calls = 0
        task_api_s = 0.0
        task_usage = {}
        errors = []
        for q in task_prop["questions"]:
            q2 = dict(id=q["id"], number=q["number"], fragments=[])
            for fi, fr in enumerate(q["fragments"], 1):
                page = fr["page"]
                bx0, by0, bx1, by1 = fr["bbox"]
                W, H = pages[page - 1].size
                mx, my = int(round(MARGIN_X * W)), int(round(MARGIN_Y * H))
                cx0, cy0 = max(0, bx0 - mx), max(0, by0 - my)
                cx1, cy1 = min(W, bx1 + mx), min(H, by1 + my)
                crop = pages[page - 1].crop((cx0, cy0, cx1, cy1))
                buf = io.BytesIO()
                crop.save(buf, "JPEG", quality=95)
                crop_bytes = buf.getvalue()
                crop_name = f"t{ti}-q{q['id']:02d}-f{fi}.jpg"
                (OUT_DIR / "crops/input" / crop_name).write_bytes(crop_bytes)
                prompt = build_prompt(page, W, H, cx0, cy0, cx1, cy1, q["number"])
                attempts = []
                refined = None
                err_final = None
                prompt_used = prompt
                for k in range(1, MAX_ATTEMPTS + 1):
                    res, text = call_api(prompt_used, crop_bytes, key)
                    task_calls += 1
                    all_calls += 1
                    task_api_s += res.get("seconds", 0.0)
                    usage = res.get("usage") or {}
                    for kk, vv in usage.items():
                        if isinstance(vv, (int, float)) and not isinstance(vv, bool):
                            task_usage[kk] = task_usage.get(kk, 0) + vv
                            total_usage[kk] = total_usage.get(kk, 0) + vv
                    entry = dict(attempt=k, task=ti, question=q["number"], qid=q["id"], frag_index=fi,
                                 page=page, crop=[cx0, cy0, cx1, cy1], prompt=prompt_used, response=res)
                    if res.get("error"):
                        entry["validation_errors"] = None
                        save_new(raw_dir / f"t{ti}-q{q['id']:02d}-f{fi}-attempt{k}.json", entry)
                        attempts.append(dict(attempt=k, status=res.get("status"), error=res.get("error"),
                                             seconds=res.get("seconds"), usage=usage, validation=False))
                        err_final = res.get("error")
                        if res.get("status") in (401, 402, 403):
                            break
                        time.sleep(0.5)
                        continue
                    vals, errs = parse_bbox(text)
                    entry["validation_errors"] = errs
                    save_new(raw_dir / f"t{ti}-q{q['id']:02d}-f{fi}-attempt{k}.json", entry)
                    attempts.append(dict(attempt=k, status=res.get("status"), error=None,
                                         reported_model=res.get("reported_model"), finish=res.get("finish"),
                                         seconds=res.get("seconds"), usage=usage,
                                         validation=(len(errs) == 0), validation_errors=errs,
                                         content_chars=len(text or "")))
                    if not errs and vals is not None:
                        refined = vals
                        err_final = None
                        break
                    err_final = "; ".join(errs[:6]) if errs else "validation failed"
                    if k < MAX_ATTEMPTS:
                        prompt_used = prompt + ("\n\n上一次输出未通过校验：" + "；".join(errs[:6]) +
                                                "。请严格只输出符合 Schema 的 JSON 对象。")
                        time.sleep(0.5)
                if refined is None:
                    # fall back to proposal fragment
                    new_fr = dict(page=page, bbox=[int(bx0), int(by0), int(bx1), int(by1)],
                                  refined=False, error=err_final)
                    errors.append(dict(qid=q["id"], number=q["number"], frag=fi, error=err_final))
                else:
                    nx0, ny0, nx1, ny1 = refined
                    x0 = int(round(cx0 + nx0 / 1000.0 * (cx1 - cx0)))
                    y0 = int(round(cy0 + ny0 / 1000.0 * (cy1 - cy0)))
                    x1 = int(round(cx0 + nx1 / 1000.0 * (cx1 - cx0)))
                    y1 = int(round(cy0 + ny1 / 1000.0 * (cy1 - cy0)))
                    x0, x1 = max(0, min(W, x0)), max(0, min(W, x1))
                    y0, y1 = max(0, min(H, y0)), max(0, min(H, y1))
                    if x0 >= x1 or y0 >= y1:
                        new_fr = dict(page=page, bbox=[int(bx0), int(by0), int(bx1), int(by1)],
                                      refined=False, error="mapped bbox empty")
                        errors.append(dict(qid=q["id"], number=q["number"], frag=fi, error="mapped bbox empty"))
                    else:
                        new_fr = dict(page=page, bbox=[x0, y0, x1, y1], refined=True)
                q2["fragments"].append(new_fr)
            # render predicted stitched image
            parts = [pages[f["page"] - 1].crop(tuple(f["bbox"])) for f in q2["fragments"]]
            canvas = Image.new("RGB", (max(p.width for p in parts) + 20, sum(p.height + 12 for p in parts) + 8), "white")
            yy = 10
            for p in parts:
                canvas.paste(p, (10, yy)); yy += p.height + 12
            out_png = OUT_DIR / f"crops/predicted/t{ti}-zoom-{q2['id']:02d}.png"
            canvas.save(out_png)
            q2["full_image"] = f"crops/predicted/{out_png.name}"
            new_questions.append(q2)
        wall = round(time.perf_counter() - task_t0, 3)
        tasks_out.append(dict(task=ti, images=images, questions=new_questions, seconds=wall,
                              api_seconds=round(task_api_s, 3), calls=task_calls,
                              usage=task_usage, errors=errors))
        timing.append(dict(task=ti, seconds=wall, api_seconds=round(task_api_s, 3), calls=task_calls,
                           usage=task_usage, errors=len(errors)))
        print(f"v3_zoom task {ti}: q={len(new_questions)} calls={task_calls} api_s={task_api_s:.1f} "
              f"wall={wall:.1f} errs={len(errors)}", flush=True)

    summary = dict(
        experiment="A1-10", variant="v3_zoom", created_at=datetime.now().astimezone().isoformat(timespec="seconds"),
        model=MODEL, method="two-pass v1 proposal -> crop zoom -> VLM refine bbox (norm1000 in crop) -> pixel mapping",
        reported_models=sorted({a.get("reported_model") for t in tasks_out for a in t.get("attempts", []) if a.get("reported_model")}) or ["deepseek-flash"],
        tasks=tasks_out,
        total=dict(tasks=len(tasks_out), calls=all_calls,
                   predicted_questions=sum(len(t["questions"]) for t in tasks_out),
                   predicted_fragments=sum(len(q["fragments"]) for t in tasks_out for q in t["questions"]),
                   seconds=round(time.perf_counter() - t0_all, 3),
                   api_seconds=round(sum(t["api_seconds"] for t in tasks_out), 3),
                   usage=total_usage, errors=sum(len(t["errors"]) for t in tasks_out)),
    )
    save_new(OUT_DIR / "predictions.json", summary)
    save_new(OUT_DIR / "timing.json", dict(experiment="A1-10", variant="v3_zoom", tasks=timing, total=summary["total"]))
    print("TOTAL", json.dumps(summary["total"], ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
