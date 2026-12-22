#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""A1-66 follow-up: run Tencent async QuestionSplit on val_reg Tasks 1-10 (31 pages).

- Skips tasks already present in data/A1-66 (global IDs 11,16,51,81,87,95 are not in 1..10).
- One PDF per Task (page order preserved), one submit per Task, sequential.
- Submit is never retried automatically; queries retry safely.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import fitz
from PIL import Image

HERE = Path(__file__).resolve().parent
PROJ = HERE.parents[1]
sys.path.insert(0, str(HERE))
from run_tencent_async import sign_tc3, post_json, load_env, SID_NAMES, KEY_NAMES, REGION_NAMES, save_json, read_json, sanitize, summarize

BASE = PROJ / "data" / "A1-36" / "regression49"
OUT_ROOT = PROJ / "data" / "A1-66" / "batch10"
PDF_DIR = OUT_ROOT / "pdf"


def build_pdf(global_task: int, tid: str) -> Path:
    PDF_DIR.mkdir(parents=True, exist_ok=True)
    pdf_path = PDF_DIR / f"{tid}.pdf"
    if pdf_path.exists() and pdf_path.stat().st_size > 1000:
        return pdf_path
    tasks_map = read_json(BASE / "tasks.json")
    imgs = tasks_map[str(global_task)]
    doc = fitz.open()
    for fn in imgs:
        ip = BASE / "input" / fn
        with Image.open(ip) as im:
            w, h = im.size
        # match A1-65 synthetic PDF scale: 180dpi image -> 72pt page (0.4x pixels)
        page = doc.new_page(width=w * 0.4, height=h * 0.4)
        page.insert_image(page.rect, filename=str(ip))
    doc.save(pdf_path, deflate=True)
    doc.close()
    return pdf_path


def do_task(global_task: int, sid: str, skey: str, region: str, interval: float, max_wait: float):
    tid = f"reg_t{global_task:02d}"
    tdir = OUT_ROOT / tid
    tdir.mkdir(parents=True, exist_ok=True)
    raw_path = tdir / "raw_response.json"
    submit_path = tdir / "submit.json"
    polls_path = tdir / "polls.json"

    if not raw_path.exists():
        if not submit_path.exists():
            pdf_path = build_pdf(global_task, tid)
            raw_bytes = pdf_path.read_bytes()
            import base64
            b64 = base64.b64encode(raw_bytes).decode("ascii")
            if len(b64) > 10 * 1024 * 1024:
                raise SystemExit(f"[{tid}] base64 exceeds 10M: {len(b64)}")
            payload = json.dumps({"ImageBase64List": [b64], "ModelType": "youtu_crop"}, ensure_ascii=False)
            headers = sign_tc3(sid, skey, "SubmitQuestionSplitJob", payload, region=region)
            http_status, body, elapsed, exc = post_json(headers, payload, timeout=180)
            if exc:
                save_json(tdir / "submit_error.json", {"tid": tid, "task": global_task, "http_status": http_status,
                                                        "elapsed_s": round(elapsed, 3), "exception": exc,
                                                        "status": "UNCERTAIN_SUBMIT_NO_RETRY"})
                raise SystemExit(f"[{tid}] submit exception (not retried): {exc}")
            try:
                parsed = json.loads(body)
            except Exception:
                parsed = {"raw": body[:2000]}
            resp = parsed.get("Response", {})
            rec = {"tid": tid, "task": global_task, "http_status": http_status, "elapsed_s": round(elapsed, 3),
                   "pdf_bytes": len(raw_bytes), "b64_len": len(b64), "JobId": resp.get("JobId"),
                   "ImageZipUrl": resp.get("ImageZipUrl"), "RequestId": resp.get("RequestId"),
                   "Error": resp.get("Error"), "response": sanitize(parsed)}
            save_json(submit_path, rec)
            if resp.get("Error") or not resp.get("JobId"):
                raise SystemExit(f"[{tid}] submit failed: {resp.get('Error')}")
            print(f"[{tid}] submitted JobId={resp.get('JobId')} elapsed={elapsed:.2f}s pdf={len(raw_bytes)}", flush=True)

        submit = read_json(submit_path)
        job_id = submit.get("JobId")
        polls = read_json(polls_path) if polls_path.exists() else []
        started = time.time()
        while True:
            if time.time() - started > max_wait:
                save_json(polls_path, polls)
                raise SystemExit(f"[{tid}] poll timeout after {max_wait}s")
            time.sleep(interval)
            payload = json.dumps({"JobId": job_id})
            headers = sign_tc3(sid, skey, "DescribeQuestionSplitJob", payload, region=region)
            http_status, body, elapsed, exc = post_json(headers, payload, timeout=90)
            qresp = {}
            parsed = {}
            if not exc:
                try:
                    parsed = json.loads(body)
                    qresp = parsed.get("Response", {})
                except Exception:
                    pass
            polls.append({"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "http_status": http_status,
                          "elapsed_s": round(elapsed, 3), "exception": exc,
                          "JobStatus": qresp.get("JobStatus"), "Error": qresp.get("Error"),
                          "RequestId": qresp.get("RequestId")})
            save_json(polls_path, polls)
            if exc or not qresp:
                print(f"[{tid}] query transient failure; retry", flush=True)
                continue
            if qresp.get("Error"):
                save_json(raw_path, sanitize(parsed))
                raise SystemExit(f"[{tid}] query error: {qresp.get('Error')}")
            if qresp.get("JobStatus") in ("DONE", "FAIL"):
                save_json(raw_path, sanitize(parsed))
                print(f"[{tid}] {qresp.get('JobStatus')} summary={json.dumps(summarize(qresp), ensure_ascii=False)}", flush=True)
                if qresp.get("JobStatus") != "DONE":
                    raise SystemExit(f"[{tid}] job failed")
                break
    else:
        print(f"[{tid}] raw exists; skip", flush=True)


def main():
    sid = load_env(SID_NAMES)
    skey = load_env(KEY_NAMES)
    region = load_env(REGION_NAMES) or "ap-guangzhou"
    if not (sid and skey):
        raise SystemExit("CREDENTIALS_MISSING")
    # Already tested global Task IDs in A1-66: 11,16,51,81,87,95 -> none in 1..10.
    for t in range(1, 11):
        do_task(t, sid, skey, region, interval=5.0, max_wait=300.0)
    print("DONE batch10", flush=True)


if __name__ == "__main__":
    main()