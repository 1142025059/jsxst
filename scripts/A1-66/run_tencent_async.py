#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""A1-66: Tencent Cloud async Question Split baseline on the 7 historical bad cases.

Design goals:
  - Only the 6 Tasks / 16 pages already selected for A1-65 are sent.
  - One async job per Task PDF (preserves cross-page context).
  - Submit calls are NEVER retried automatically: a lost submit response could
    otherwise double-bill.  Query calls (same JobId) are safe to retry.
  - State is persisted after submit so an interrupted run resumes by polling.
  - Credentials are read from environment / Windows user env and never logged.
"""
from __future__ import annotations

import argparse
import base64
import datetime as _dt
import hashlib
import hmac
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

HOST = "ocr.tencentcloudapi.com"
ENDPOINT = f"https://{HOST}/"
SERVICE = "ocr"
VERSION = "2018-11-19"

HERE = Path(__file__).resolve().parent
PROJ = HERE.parents[1]
PDF_ROOT = PROJ / "data" / "A1-65" / "strict_7cases" / "work"
OUT_ROOT = PROJ / "data" / "A1-66"

TASKS = [
    "val_reg_t16",
    "val_reg_t11",
    "val_test_t2",
    "test_new20_t2",
    "test_new20_t8",
    "test_new20_t16",
]

SID_NAMES = ("TENCENTCLOUD_SECRET_ID", "TENCENT_SECRET_ID", "TC_SECRET_ID")
KEY_NAMES = ("TENCENTCLOUD_SECRET_KEY", "TENCENT_SECRET_KEY", "TC_SECRET_KEY")
REGION_NAMES = ("TENCENTCLOUD_REGION", "TENCENT_REGION")


def _read_user_env(name: str) -> str | None:
    if os.name != "nt":
        return None
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Environment") as k:
            val, _ = winreg.QueryValueEx(k, name)
            return str(val) if val else None
    except Exception:
        return None


def load_env(names: tuple[str, ...]) -> str | None:
    for n in names:
        v = os.environ.get(n)
        if v:
            return v
    for n in names:
        v = _read_user_env(n)
        if v:
            return v
    return None


def _sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _hmac_sha256(key: bytes, msg: str) -> bytes:
    return hmac.new(key, msg.encode("utf-8"), hashlib.sha256).digest()


def sign_tc3(secret_id: str, secret_key: str, action: str, payload: str,
             timestamp: int | None = None, region: str = "") -> dict:
    ts = int(timestamp if timestamp is not None else time.time())
    date = _dt.datetime.fromtimestamp(ts, _dt.timezone.utc).strftime("%Y-%m-%d")
    content_type = "application/json; charset=utf-8"
    signed_headers = "content-type;host"
    canonical_headers = f"content-type:{content_type}\nhost:{HOST}\n"
    canonical_request = "\n".join([
        "POST", "/", "", canonical_headers, signed_headers,
        _sha256_hex(payload.encode("utf-8")),
    ])
    credential_scope = f"{date}/{SERVICE}/tc3_request"
    string_to_sign = "\n".join([
        "TC3-HMAC-SHA256", str(ts), credential_scope,
        _sha256_hex(canonical_request.encode("utf-8")),
    ])
    secret_date = _hmac_sha256(("TC3" + secret_key).encode("utf-8"), date)
    secret_service = _hmac_sha256(secret_date, SERVICE)
    secret_signing = _hmac_sha256(secret_service, "tc3_request")
    signature = hmac.new(secret_signing, string_to_sign.encode("utf-8"), hashlib.sha256).hexdigest()
    headers = {
        "Host": HOST,
        "Content-Type": content_type,
        "Authorization": (
            f"TC3-HMAC-SHA256 Credential={secret_id}/{credential_scope}, "
            f"SignedHeaders={signed_headers}, Signature={signature}"
        ),
        "X-TC-Action": action,
        "X-TC-Timestamp": str(ts),
        "X-TC-Version": VERSION,
    }
    if region:
        headers["X-TC-Region"] = region
    return headers


def post_json(headers: dict, payload: str, timeout: int) -> tuple[int | None, str, float, str | None]:
    req = urllib.request.Request(ENDPOINT, data=payload.encode("utf-8"), headers=headers, method="POST")
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.read().decode("utf-8", errors="replace"), time.perf_counter() - t0, None
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", errors="replace"), time.perf_counter() - t0, None
    except Exception as e:
        return None, "", time.perf_counter() - t0, f"{type(e).__name__}: {e}"


def save_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def sanitize(obj):
    """Avoid huge inline image payloads in copied summaries, keep structure/text."""
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            if k == "ImageBase64" and isinstance(v, str) and v:
                out[k] = f"<omitted len={len(v)}>"
            else:
                out[k] = sanitize(v)
        return out
    if isinstance(obj, list):
        return [sanitize(x) for x in obj]
    return obj


def summarize(resp: dict) -> dict:
    qinfo = resp.get("QuestionInfo") or []
    pages = []
    items = 0
    for i, qi in enumerate(qinfo):
        rl = qi.get("ResultList") or []
        items += len(rl)
        pages.append({
            "idx": i,
            "PageIndex": qi.get("PageIndex"),
            "Width": qi.get("Width"),
            "Height": qi.get("Height"),
            "OrgWidth": qi.get("OrgWidth"),
            "OrgHeight": qi.get("OrgHeight"),
            "n_result": len(rl),
        })
    return {
        "JobStatus": resp.get("JobStatus"),
        "ErrorCode": resp.get("ErrorCode"),
        "ErrorMessage": resp.get("ErrorMessage"),
        "RequestId": resp.get("RequestId"),
        "n_question_info": len(qinfo),
        "n_result_items": items,
        "pages": pages,
    }


def submit_task(task: str, sid: str, skey: str, region: str) -> None:
    tdir = OUT_ROOT / task
    tdir.mkdir(parents=True, exist_ok=True)
    submit_path = tdir / "submit.json"
    raw_path = tdir / "raw_response.json"
    if raw_path.exists():
        print(f"[{task}] already has raw_response.json; skip", flush=True)
        return
    if submit_path.exists():
        print(f"[{task}] submit.json exists; skip submit and continue polling", flush=True)
        return

    pdf_path = PDF_ROOT / task / f"{task}.pdf"
    raw = pdf_path.read_bytes()
    b64 = base64.b64encode(raw).decode("ascii")
    if len(b64) > 10 * 1024 * 1024:
        raise SystemExit(f"[{task}] base64 exceeds 10M: {len(b64)}")
    payload = json.dumps({"ImageBase64List": [b64], "ModelType": "youtu_crop"}, ensure_ascii=False)
    headers = sign_tc3(sid, skey, "SubmitQuestionSplitJob", payload, region=region)
    http_status, body, elapsed, exc = post_json(headers, payload, timeout=180)

    # A network exception on submit is an UNCERTAIN outcome: do NOT retry automatically.
    if exc:
        rec = {"task": task, "http_status": http_status, "elapsed_s": round(elapsed, 3), "exception": exc,
               "status": "UNCERTAIN_SUBMIT_NO_RETRY", "pdf_bytes": len(raw), "b64_len": len(b64)}
        save_json(tdir / "submit_error.json", rec)
        print(f"[{task}] SUBMIT_EXCEPTION (not retried): {exc}", flush=True)
        raise SystemExit(2)

    try:
        parsed = json.loads(body)
    except Exception:
        parsed = {"raw": body[:2000]}
    resp = parsed.get("Response", {})
    rec = {
        "task": task, "http_status": http_status, "elapsed_s": round(elapsed, 3),
        "pdf_bytes": len(raw), "b64_len": len(b64),
        "JobId": resp.get("JobId"), "ImageZipUrl": resp.get("ImageZipUrl"),
        "RequestId": resp.get("RequestId"), "Error": resp.get("Error"),
        "response": sanitize(parsed),
    }
    save_json(submit_path, rec)
    if resp.get("Error") or not resp.get("JobId"):
        print(f"[{task}] submit failed/error: {resp.get('Error')}; http={http_status}", flush=True)
        raise SystemExit(3)
    print(f"[{task}] submitted JobId={resp.get('JobId')} elapsed={elapsed:.2f}s pages={len(b64)}", flush=True)


def poll_task(task: str, sid: str, skey: str, region: str, interval: float, max_wait: float) -> None:
    tdir = OUT_ROOT / task
    raw_path = tdir / "raw_response.json"
    if raw_path.exists():
        print(f"[{task}] done raw exists; skip", flush=True)
        return
    submit = read_json(tdir / "submit.json")
    job_id = submit.get("JobId")
    if not job_id:
        raise SystemExit(f"[{task}] no JobId in submit.json")
    polls_path = tdir / "polls.json"
    polls = read_json(polls_path) if polls_path.exists() else []
    started = time.time()
    last_status = None
    while True:
        if time.time() - started > max_wait:
            save_json(polls_path, polls)
            print(f"[{task}] poll timeout after {max_wait}s", flush=True)
            raise SystemExit(4)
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
                qresp = {}
        poll_rec = {
            "ts": _dt.datetime.now().isoformat(timespec="seconds"),
            "http_status": http_status,
            "elapsed_s": round(elapsed, 3),
            "exception": exc,
            "JobStatus": qresp.get("JobStatus"),
            "Error": qresp.get("Error"),
            "ErrorCode": qresp.get("ErrorCode"),
            "ErrorMessage": qresp.get("ErrorMessage"),
            "RequestId": qresp.get("RequestId"),
        }
        polls.append(poll_rec)
        save_json(polls_path, polls)

        if exc or not qresp:
            # Query is idempotent/free of charge; safe to retry next loop.
            print(f"[{task}] query transient failure: {exc or 'non-json'}; retry", flush=True)
            continue
        status = qresp.get("JobStatus")
        if status != last_status:
            print(f"[{task}] status={status} elapsed={elapsed:.2f}s", flush=True)
            last_status = status
        if qresp.get("Error"):
            print(f"[{task}] query error: {qresp.get('Error')}", flush=True)
            save_json(tdir / "raw_response.json", sanitize(parsed))
            raise SystemExit(5)
        if status in ("DONE", "FAIL"):
            save_json(tdir / "raw_response.json", sanitize(parsed))
            print(f"[{task}] finished status={status} summary={json.dumps(summarize(qresp), ensure_ascii=False)}", flush=True)
            if status != "DONE":
                raise SystemExit(6)
            return


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default=None, help="run only one task, else all 6 sequentially")
    ap.add_argument("--poll-interval", type=float, default=5.0)
    ap.add_argument("--poll-timeout", type=float, default=300.0)
    args = ap.parse_args()

    sid = load_env(SID_NAMES)
    skey = load_env(KEY_NAMES)
    region = load_env(REGION_NAMES) or "ap-guangzhou"
    if not (sid and skey):
        raise SystemExit("CREDENTIALS_MISSING")
    tasks = [args.task] if args.task else TASKS

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    for task in tasks:
        if task not in TASKS:
            raise SystemExit(f"unknown task {task}")
        # State machine: submit (once) -> poll until DONE/FAIL.
        tdir = OUT_ROOT / task
        if not (tdir / "raw_response.json").exists():
            if not (tdir / "submit.json").exists():
                submit_task(task, sid, skey, region)
            poll_task(task, sid, skey, region, args.poll_interval, args.poll_timeout)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())