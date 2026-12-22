#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""A1-02 前瞻探测：腾讯云 OCR「试卷切题」三种接口最小调用脚本。

设计约束：
  * 仅使用 Python 标准库（本机项目 venv 未安装 tencentcloud-sdk-python，且不污染项目依赖）。
  * 密钥只从环境变量读取，不写入任何文件/日志；本脚本也不会打印密钥或其长度。
  * 默认只打 1 张开发集图片（project/jsxst/data/A1-02/input/t5-page2.jpg）。
  * 响应中的大字段（ImageBase64 / ReturnImageUrl）在落盘前脱敏。

用法（需要腾讯云凭据时）：
  export TENCENTCLOUD_SECRET_ID=...   TENCENTCLOUD_SECRET_KEY=...
  # 可选：export TENCENTCLOUD_REGION=ap-guangzhou（文档标注 Region 为可选参数）

  python probe.py --check                       # 不需要密钥：检查凭据存在性 + 端点连通性
  python probe.py --action layout --image ../../data/A1-02/input/t5-page2.jpg
  python probe.py --action sync   --image ../../data/A1-02/input/t5-page2.jpg
  python probe.py --action async  --image ../../data/A1-02/input/t5-page2.jpg

接口（均为 POST https://ocr.tencentcloudapi.com/ ，Version=2018-11-19）：
  QuestionSplitLayoutOCR  试卷切题（仅检测）   同步
  QuestionSplitOCR        试卷切题             同步（返回题目坐标 + 文字）
  SubmitQuestionSplitJob  异步试卷切题-提交
  DescribeQuestionSplitJob 异步试卷切题-查询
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
DEFAULT_IMAGE = HERE.parents[2] / "data" / "A1-02" / "input" / "t5-page2.jpg"

SECRET_ID_ENVS = ("TENCENTCLOUD_SECRET_ID", "TENCENT_SECRET_ID", "TC_SECRET_ID")
SECRET_KEY_ENVS = ("TENCENTCLOUD_SECRET_KEY", "TENCENT_SECRET_KEY", "TC_SECRET_KEY")
REGION_ENVS = ("TENCENTCLOUD_REGION", "TENCENT_REGION")


# --------------------------------------------------------------------------- #
# TC3-HMAC-SHA256 签名（腾讯云 API 3.0）
# --------------------------------------------------------------------------- #
def _sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _hmac_sha256(key: bytes, msg: str) -> bytes:
    return hmac.new(key, msg.encode("utf-8"), hashlib.sha256).digest()


def sign_tc3(secret_id: str, secret_key: str, action: str, payload: str,
             timestamp: int | None = None, region: str = "") -> dict:
    """返回带 Authorization 的请求头字典。不打印、不返回密钥。"""
    ts = int(timestamp if timestamp is not None else time.time())
    date = _dt.datetime.fromtimestamp(ts, _dt.timezone.utc).strftime("%Y-%m-%d")
    content_type = "application/json; charset=utf-8"

    signed_headers = "content-type;host"
    canonical_headers = f"content-type:{content_type}\nhost:{HOST}\n"
    canonical_request = "\n".join([
        "POST",
        "/",
        "",
        canonical_headers,
        signed_headers,
        _sha256_hex(payload.encode("utf-8")),
    ])
    credential_scope = f"{date}/{SERVICE}/tc3_request"
    string_to_sign = "\n".join([
        "TC3-HMAC-SHA256",
        str(ts),
        credential_scope,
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


def post_json(headers: dict, payload: str, timeout: int = 90) -> tuple[int, str, float]:
    req = urllib.request.Request(ENDPOINT, data=payload.encode("utf-8"), headers=headers, method="POST")
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.read().decode("utf-8", errors="replace"), time.perf_counter() - t0
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", errors="replace"), time.perf_counter() - t0


# --------------------------------------------------------------------------- #
# 凭据与连通性
# --------------------------------------------------------------------------- #
def env_presence(names: tuple[str, ...]) -> dict:
    """只返回变量名 -> 是否存在(True/False)，绝不返回值。"""
    return {n: bool(os.environ.get(n)) for n in names}


def load_credentials() -> tuple[str | None, str | None, dict]:
    sid_presence = env_presence(SECRET_ID_ENVS)
    skey_presence = env_presence(SECRET_KEY_ENVS)
    sid = next((os.environ[n] for n in SECRET_ID_ENVS if os.environ.get(n)), None)
    skey = next((os.environ[n] for n in SECRET_KEY_ENVS if os.environ.get(n)), None)
    region = next((os.environ[n] for n in REGION_ENVS if os.environ.get(n)), "")
    return sid, (skey if sid else None), {"secret_id_envs": sid_presence, "secret_key_envs": skey_presence, "region_set": bool(region), "_region": region}


def _parse_error(body: str):
    try:
        parsed = json.loads(body)
        err = parsed.get("Response", {}).get("Error", {})
        rid = parsed.get("Response", {}).get("RequestId")
        return err.get("Code"), err.get("Message"), rid
    except Exception:
        return "NON_JSON", body[:300], None


def connectivity_check() -> dict:
    """不带签名请求端点 + 用明显非法的假凭据做一次 TC3 签名请求（预期 AuthFailure.SecretIdNotFound）。
    都不使用真实凭据、不消耗任何配额；后者用于验证本地 TC3 签名头能否通过网关解析。"""
    out: dict = {}
    payload = "{}"
    unsigned_headers = {
        "Host": HOST,
        "Content-Type": "application/json; charset=utf-8",
        "X-TC-Action": "QuestionSplitLayoutOCR",
        "X-TC-Timestamp": str(int(time.time())),
        "X-TC-Version": VERSION,
    }
    try:
        status, body, elapsed = post_json(unsigned_headers, payload, timeout=30)
        code, msg, rid = _parse_error(body)
        out["unsigned"] = {"http_status": status, "elapsed_s": round(elapsed, 3), "error_code": code, "error_message": msg, "request_id": rid}
    except Exception as e:
        out["unsigned"] = {"http_status": None, "error": f"{type(e).__name__}: {e}"}
    try:
        dummy_headers = sign_tc3("PROBE_DUMMY_SECRET_ID_NOT_VALID", "PROBE_DUMMY_SECRET_KEY_NOT_VALID", "QuestionSplitLayoutOCR", payload)
        status, body, elapsed = post_json(dummy_headers, payload, timeout=30)
        code, msg, rid = _parse_error(body)
        out["signed_with_dummy_credentials"] = {"http_status": status, "elapsed_s": round(elapsed, 3), "error_code": code, "error_message": msg, "request_id": rid}
    except Exception as e:
        out["signed_with_dummy_credentials"] = {"http_status": None, "error": f"{type(e).__name__}: {e}"}
    return out


# --------------------------------------------------------------------------- #
# 响应脱敏与摘要
# --------------------------------------------------------------------------- #
def sanitize_response(obj):
    """去掉大体积/含图字段，保留结构与文字。"""
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            if k == "ImageBase64" and isinstance(v, str):
                out[k] = f"<omitted base64 len={len(v)}>" if v else ""
            elif k in ("ReturnImageUrl",) and isinstance(v, str):
                out[k] = "<omitted url>" if v else ""
            else:
                out[k] = sanitize_response(v)
        return out
    if isinstance(obj, list):
        return [sanitize_response(x) for x in obj]
    return obj


def summarize_question_info(qinfo: list) -> list:
    """从 QuestionInfo[] 抽取每题 bbox（像素坐标）与结构指标。"""
    rows = []
    for page_i, page in enumerate(qinfo or []):
        for item in page.get("ResultList") or []:
            bbox = None
            coords = item.get("Coord") or []
            if coords:
                pts = []
                for quad in coords:
                    for corner in ("LeftTop", "RightTop", "RightBottom", "LeftBottom"):
                        p = quad.get(corner)
                        if isinstance(p, dict):
                            pts.append((p.get("X", 0), p.get("Y", 0)))
                if pts:
                    xs = [p[0] for p in pts]
                    ys = [p[1] for p in pts]
                    bbox = [min(xs), min(ys), max(xs), max(ys)]
            qs = item.get("Question") or []
            opts = item.get("Option") or []
            rows.append({
                "page_index": page_i + 1,
                "bbox_xyxy": bbox,
                "n_question_blocks": len(qs),
                "question_text_len": sum(len((b.get("Text") or "")) for b in qs),
                "question_head": ((qs[0].get("Text") or "")[:80] if qs else ""),
                "group_type": (qs[0].get("GroupType") if qs else None),
                "n_options": len(opts),
                "n_answers": len(item.get("Answer") or []),
                "n_parse": len(item.get("Parse") or []),
                "n_figures": len(item.get("Figure") or []),
                "n_tables": len(item.get("Table") or []),
                "page_index_field": (qs[0].get("PageIndex") if qs else None),
            })
    return rows


def build_sync_payload(mode: str, image_path: Path, region: str) -> tuple[str, dict]:
    raw = image_path.read_bytes()
    b64 = base64.b64encode(raw).decode("ascii")
    if len(b64) > 10 * 1024 * 1024:
        raise SystemExit(f"图片 Base64 超过 10M 限制（{len(b64)} bytes），请先等比缩放后再探测。")
    params: dict = {"ImageBase64": b64}
    if mode == "sync":
        # 默认 UseNewModel=true（混元多模态模型；不返回选项/题型但坐标与文本更准）；如需完全结构化可设 false。
        use_new = os.environ.get("PROBE_USE_NEW_MODEL", "true").lower() == "true"
        params["UseNewModel"] = use_new
        if os.environ.get("PROBE_CROSS_COLUMN", "false").lower() == "true":
            params["AllowCrossColumn"] = True
    elif mode == "layout":
        # 仅检测：UseNewModel 默认 true 只返回最外层边框；false 返回结构化子区域。
        params["UseNewModel"] = os.environ.get("PROBE_USE_NEW_MODEL", "true").lower() == "true"
    return json.dumps(params, ensure_ascii=False), {"image": str(image_path), "bytes": len(raw), "base64_len": len(b64), "extra_params": {k: v for k, v in params.items() if k != "ImageBase64"}}


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #
def main() -> int:
    ap = argparse.ArgumentParser(description="腾讯云 OCR 试卷切题最小探测（TC3 签名，纯标准库）")
    ap.add_argument("--action", choices=["layout", "sync", "async"], default="layout")
    ap.add_argument("--image", default=str(DEFAULT_IMAGE))
    ap.add_argument("--check", action="store_true", help="仅检查凭据存在性与端点连通性（不发送图片）")
    ap.add_argument("--out", default=str(HERE / "raw_response.json"))
    ap.add_argument("--poll-interval", type=float, default=3.0)
    ap.add_argument("--poll-timeout", type=float, default=180.0)
    args = ap.parse_args()

    sid, skey, meta = load_credentials()
    region = meta.pop("_region", "")
    status: dict = {"credentials": meta, "region": region or "<unset>", "action": args.action, "image": args.image}

    if args.check or not (sid and skey):
        status["connectivity"] = connectivity_check()
        if not (sid and skey):
            status["result"] = "SKIPPED_MISSING_CREDENTIALS"
            status["missing"] = {
                "secret_id": [n for n, ok in meta["secret_id_envs"].items() if not ok],
                "secret_key": [n for n, ok in meta["secret_key_envs"].items() if not ok],
            }
            print(json.dumps(status, ensure_ascii=False, indent=2))
            (HERE / "connectivity_check.json").write_text(json.dumps(status, ensure_ascii=False, indent=2), encoding="utf-8")
            return 0 if args.check else 2
        print(json.dumps(status, ensure_ascii=False, indent=2))
        (HERE / "connectivity_check.json").write_text(json.dumps(status, ensure_ascii=False, indent=2), encoding="utf-8")
        if args.check:
            return 0

    image_path = Path(args.image).resolve()
    if not image_path.exists():
        print(f"image not found: {image_path}", file=sys.stderr)
        return 3

    if args.action in ("layout", "sync"):
        action_name = "QuestionSplitLayoutOCR" if args.action == "layout" else "QuestionSplitOCR"
        payload, img_meta = build_sync_payload(args.action, image_path, region)
        headers = sign_tc3(sid, skey, action_name, payload, region=region)
        http_status, body, elapsed = post_json(headers, payload, timeout=120)
        try:
            parsed = json.loads(body)
        except Exception:
            parsed = {"raw": body[:2000]}
        resp = parsed.get("Response", {})
        err = resp.get("Error")
        summary_rows = summarize_question_info(resp.get("QuestionInfo")) if not err else []
        out = {
            "action": action_name, "http_status": http_status, "elapsed_s": round(elapsed, 3),
            "request": img_meta, "error": err, "request_id": resp.get("RequestId"),
            "n_question_info": len(resp.get("QuestionInfo") or []), "n_items": len(summary_rows),
            "items": summary_rows[:30], "response_sanitized": sanitize_response(parsed),
        }
        Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps({k: out[k] for k in ("action", "http_status", "elapsed_s", "error", "request_id", "n_question_info", "n_items")}, ensure_ascii=False, indent=2))
        return 0 if not err else 4

    # async: SubmitQuestionSplitJob -> DescribeQuestionSplitJob
    raw = image_path.read_bytes()
    b64 = base64.b64encode(raw).decode("ascii")
    if len(b64) > 10 * 1024 * 1024:
        print("图片 Base64 超过 10M 限制", file=sys.stderr)
        return 3
    submit_params = {"ImageBase64List": [b64]}
    payload = json.dumps(submit_params, ensure_ascii=False)
    headers = sign_tc3(sid, skey, "SubmitQuestionSplitJob", payload, region=region)
    http_status, body, elapsed = post_json(headers, payload, timeout=120)
    parsed = json.loads(body)
    resp = parsed.get("Response", {})
    out = {"submit": {"http_status": http_status, "elapsed_s": round(elapsed, 3), "error": resp.get("Error"), "request_id": resp.get("RequestId"), "job_id": resp.get("JobId"), "image_zip_url": resp.get("ImageZipUrl"), "bytes": len(raw)}}
    job_id = resp.get("JobId")
    if resp.get("Error") or not job_id:
        Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(out, ensure_ascii=False, indent=2))
        return 4
    deadline = time.time() + args.poll_timeout
    final = None
    while time.time() < deadline:
        time.sleep(args.poll_interval)
        qpayload = json.dumps({"JobId": job_id})
        qheaders = sign_tc3(sid, skey, "DescribeQuestionSplitJob", qpayload, region=region)
        q_status, q_body, q_elapsed = post_json(qheaders, qpayload, timeout=60)
        q_resp = json.loads(q_body).get("Response", {})
        out["polls"] = out.get("polls", []) + [{"http_status": q_status, "elapsed_s": round(q_elapsed, 3), "job_status": q_resp.get("JobStatus"), "error": q_resp.get("Error"), "request_id": q_resp.get("RequestId")}]
        if q_resp.get("Error") or q_resp.get("JobStatus") in ("DONE", "FAIL"):
            final = q_resp
            break
    if final is None:
        out["result"] = "POLL_TIMEOUT"
        Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
        return 5
    rows = summarize_question_info(final.get("QuestionInfo"))
    out.update({"job_status": final.get("JobStatus"), "error_code": final.get("ErrorCode"), "error_message": final.get("ErrorMessage"), "n_question_info": len(final.get("QuestionInfo") or []), "n_items": len(rows), "items": rows[:30], "response_sanitized": sanitize_response(final)})
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: out.get(k) for k in ("job_status", "error_code", "n_question_info", "n_items")}, ensure_ascii=False, indent=2))
    return 0 if out.get("job_status") == "DONE" else 4


if __name__ == "__main__":
    raise SystemExit(main())
