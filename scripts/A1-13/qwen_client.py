"""Minimal raw-HTTP client for Qwen OCR models (OpenAI-compatible + DashScope native).

No third-party SDK required. Reads DASHSCOPE_API_KEY from env; never logs it.
"""
import base64
import http.client
import json
import os
import time
from pathlib import Path
from urllib.parse import urlparse

BASE = os.environ.get("DASHSCOPE_BASE_URL", "https://dashscope.aliyuncs.com").rstrip("/")


def _post(path, payload, timeout=240, attempts=4):
    key = os.environ.get("DASHSCOPE_API_KEY", "").strip()
    if not key:
        raise RuntimeError("DASHSCOPE_API_KEY not set")
    u = urlparse(BASE)
    body = json.dumps(payload, ensure_ascii=False).encode("utf8")
    last_err = None
    for k in range(attempts):
        conn = http.client.HTTPSConnection(u.hostname, timeout=timeout)
        t0 = time.perf_counter()
        try:
            conn.request("POST", path, body,
                         {"Content-Type": "application/json", "Authorization": "Bearer " + key})
            r = conn.getresponse()
            raw = r.read().decode("utf8", "replace")
            sec = round(time.perf_counter() - t0, 3)
            try:
                data = json.loads(raw)
            except Exception:
                data = None
            return r.status, data, raw, sec
        except Exception as e:
            last_err = e
            time.sleep(2.0 * (k + 1))
        finally:
            conn.close()
    raise last_err


def _img_data_uri(path):
    return "data:image/jpeg;base64," + base64.b64encode(Path(path).read_bytes()).decode("ascii")


def chat(messages, model, max_tokens=4096, temperature=0, timeout=240, extra_params=None):
    payload = dict(model=model, messages=messages, temperature=temperature,
                   max_tokens=max_tokens, stream=False)
    if extra_params:
        payload.update(extra_params)
    status, data, raw, sec = _post("/compatible-mode/v1/chat/completions", payload, timeout=timeout)
    meta = dict(model=model, mode="openai_chat", max_tokens=max_tokens, temperature=temperature)
    return dict(status=status, data=data, raw=raw, seconds=sec, request_meta=meta)


def chat_images(model, images, prompt, max_tokens=4096, temperature=0, timeout=240, min_pixels=None, max_pixels=None):
    content = []
    for p in images:
        part = dict(type="image_url", image_url=dict(url=_img_data_uri(p)))
        if min_pixels is not None:
            part["min_pixels"] = min_pixels
        if max_pixels is not None:
            part["max_pixels"] = max_pixels
        content.append(part)
    content.append(dict(type="text", text=prompt))
    return chat([dict(role="user", content=content)], model, max_tokens=max_tokens,
                temperature=temperature, timeout=timeout)


def native_ocr(model, image, task="advanced_recognition", prompt=None, timeout=240):
    content = [{"image": _img_data_uri(image)}]
    if prompt:
        content.append({"text": prompt})
    payload = dict(model=model, input=dict(messages=[dict(role="user", content=content)]),
                   parameters=dict(ocr_options=dict(task=task)))
    status, data, raw, sec = _post("/api/v1/services/aigc/multimodal-generation/generation", payload, timeout=timeout)
    meta = dict(model=model, mode="native_ocr", task=task, has_prompt=bool(prompt))
    return dict(status=status, data=data, raw=raw, seconds=sec, request_meta=meta)


def extract_chat_text(resp):
    data = resp.get("data") or {}
    try:
        return data["choices"][0]["message"]["content"] or ""
    except Exception:
        return ""


def extract_native_ocr(resp):
    """Return (text, words_info) from DashScope native OCR response."""
    data = resp.get("data") or {}
    try:
        content = data["output"]["choices"][0]["message"]["content"]
        texts, words = [], None
        for part in content:
            if isinstance(part, dict):
                if isinstance(part.get("text"), str):
                    texts.append(part["text"])
                if part.get("ocr_result") is not None:
                    o = part["ocr_result"]
                    if isinstance(o, dict) and "words_info" in o:
                        words = o["words_info"]
                    texts.append(json.dumps(o, ensure_ascii=False))
        return "\n".join(texts), words
    except Exception:
        return "", None
