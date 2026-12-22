"""A1-13 stage-0 probe: check Qwen3.5-OCR / qwen-vl-ocr API availability, endpoints and output shape.

Reads DASHSCOPE_API_KEY from environment. Base URL via DASHSCOPE_BASE_URL (default
https://dashscope.aliyuncs.com); if it fails, tries a small list of DashScope-compatible
hosts (no redirects, no key in logs/files). Saves sanitized raw responses under data/A1-13/probe.
"""
import argparse
import base64
import http.client
import json
import os
import time
from datetime import datetime
from pathlib import Path
from urllib.parse import urlparse

HERE = Path(__file__).resolve().parent
PROJ = HERE.parents[1]
DATA = PROJ / "data/A1-13"
OUT = DATA / "probe"
IMG = PROJ / "data/A1-11/input/t3-page1.jpg"
DEFAULT_BASES = [
    "https://dashscope.aliyuncs.com",
    "https://maas.qianwenaiapi.com",
    "https://cn-beijing.maas.qianwenaiapi.com",
]
MODELS = ["qwen3.5-ocr", "qwen-vl-ocr-2025-11-20", "qwen-vl-ocr"]
PROMPT_TEXT = "请输出图片中的所有文字，按阅读顺序每行一条，只输出文字。"
PROMPT_LOC = "定位所有的文字行，并且返回旋转矩形([cx, cy, width, height, angle])的坐标结果。"


def post_json(base, path, payload, key, timeout=180):
    u = urlparse(base)
    conn = http.client.HTTPSConnection(u.hostname, timeout=timeout)
    t0 = time.perf_counter()
    try:
        conn.request("POST", path, json.dumps(payload, ensure_ascii=False).encode("utf8"),
                     {"Content-Type": "application/json", "Authorization": "Bearer " + key})
        r = conn.getresponse()
        raw = r.read().decode("utf8", "replace")
        sec = round(time.perf_counter() - t0, 3)
        return r.status, raw, sec
    finally:
        conn.close()


def find_paths(obj, prefix=""):
    """Collect key paths that look like text/ocr_result/usage."""
    out = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            p = f"{prefix}.{k}" if prefix else k
            if k in ("text", "ocr_result", "words_info", "usage", "content", "output_text", "error", "code", "message", "finish_reason"):
                out.append((p, type(v).__name__, (str(v)[:160] if not isinstance(v, (dict, list)) else f"len={len(v)}")))
            out.extend(find_paths(v, p))
    elif isinstance(obj, list):
        for i, v in enumerate(obj[:3]):
            out.extend(find_paths(v, f"{prefix}[{i}]"))
    return out


def extract_text(data):
    txt = []
    try:
        choices = data.get("choices") or (data.get("output") or {}).get("choices") or []
        for ch in choices:
            msg = ch.get("message") or {}
            c = msg.get("content")
            if isinstance(c, str):
                txt.append(c)
            elif isinstance(c, list):
                for part in c:
                    if isinstance(part, dict):
                        if "text" in part and isinstance(part["text"], str):
                            txt.append(part["text"])
                        if "ocr_result" in part:
                            txt.append(json.dumps(part["ocr_result"], ensure_ascii=False))
        if not txt and isinstance(data.get("output_text"), str):
            txt.append(data["output_text"])
    except Exception:
        pass
    return "\n".join(txt)


def run_openai_chat(base, model, key, img_b64, prompt, tag):
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + img_b64}},
            {"type": "text", "text": prompt},
        ]}],
        "temperature": 0,
        "max_tokens": 4096,
        "stream": False,
    }
    status, raw, sec = post_json(base, "/compatible-mode/v1/chat/completions", payload, key)
    return status, raw, sec


def run_native_ocr(base, model, key, img_b64, prompt, tag):
    content = [{"image": "data:image/jpeg;base64," + img_b64}]
    if prompt:
        content.append({"text": prompt})
    payload = {
        "model": model,
        "input": {"messages": [{"role": "user", "content": content}]},
        "parameters": {"ocr_options": {"task": "advanced_recognition"}},
    }
    status, raw, sec = post_json(base, "/api/v1/services/aigc/multimodal-generation/generation", payload, key)
    return status, raw, sec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", default=str(IMG))
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--bases", default="")
    args = ap.parse_args()
    key = os.environ.get("DASHSCOPE_API_KEY", "").strip()
    if not key:
        raise SystemExit("DASHSCOPE_API_KEY not set")
    bases = [b.strip() for b in args.bases.split(",") if b.strip()] or \
            ([os.environ["DASHSCOPE_BASE_URL"].strip()] if os.environ.get("DASHSCOPE_BASE_URL") else DEFAULT_BASES)
    OUT.mkdir(parents=True, exist_ok=True)
    img_b64 = base64.b64encode(Path(args.image).read_bytes()).decode("ascii")
    summary = []
    working_base = None
    for base in bases:
        for model in args.models.split(","):
            # 1) OpenAI-compatible chat text recognition
            tag = f"{base}|{model}|openai_text"
            try:
                status, raw, sec = run_openai_chat(base, model, key, img_b64, PROMPT_TEXT, bar := tag)
            except Exception as e:
                status, raw, sec = -1, json.dumps({"error": type(e).__name__, "msg": str(e)[:200]}), 0.0
            rec = dict(base=base, model=model, mode="openai_text", status=status, seconds=sec, raw_bytes=len(raw))
            try:
                data = json.loads(raw)
            except Exception:
                data = {}
            rec["text_len"] = len(extract_text(data))
            rec["text_head"] = extract_text(data)[:200]
            rec["usage"] = data.get("usage")
            rec["error"] = (data.get("error") or {}).get("message") if isinstance(data.get("error"), dict) else None
            summary.append(rec)
            safe = dict(request=dict(base=base, model=model, mode="openai_text", max_tokens=4096),
                        status=status, seconds=sec, response=data if data else raw[:2000])
            (OUT / f"{model}_openai_text.json").write_text(json.dumps(safe, ensure_ascii=False, indent=2), encoding="utf8")
            print("OPENAI", model, base, "status", status, "sec", sec, "text_len", rec["text_len"], "err", rec["error"], flush=True)
            if status == 200 and working_base is None:
                working_base = base
        if working_base:
            break
    # 2) OpenAI-compatible localization prompt + native advanced_recognition on working base only
    if working_base:
        for model in args.models.split(","):
            for mode, fn in [("openai_loc", lambda: run_openai_chat(working_base, model, key, img_b64, PROMPT_LOC, "loc")),
                             ("native_adv", lambda: run_native_ocr(working_base, model, key, img_b64, "", "adv"))]:
                try:
                    status, raw, sec = fn()
                except Exception as e:
                    status, raw, sec = -1, json.dumps({"error": type(e).__name__, "msg": str(e)[:200]}), 0.0
                try:
                    data = json.loads(raw)
                except Exception:
                    data = {}
                rec = dict(base=working_base, model=model, mode=mode, status=status, seconds=sec, raw_bytes=len(raw),
                           keys=find_paths(data)[:40], text_head=extract_text(data)[:200], usage=data.get("usage"))
                summary.append(rec)
                safe = dict(request=dict(base=working_base, model=model, mode=mode),
                            status=status, seconds=sec, response=data if data else raw[:2000])
                (OUT / f"{model}_{mode}.json").write_text(json.dumps(safe, ensure_ascii=False, indent=2), encoding="utf8")
                print(mode.upper(), model, "status", status, "sec", sec, "text_len", len(extract_text(data)), flush=True)
    summary_doc = dict(experiment="A1-13", stage="probe", created_at=datetime.now().astimezone().isoformat(timespec="seconds"),
                       image=str(Path(args.image).name), working_base=working_base, results=summary)
    (OUT / "probe_summary.json").write_text(json.dumps(summary_doc, ensure_ascii=False, indent=2), encoding="utf8")
    print("working_base", working_base, "saved", OUT)


if __name__ == "__main__":
    main()
