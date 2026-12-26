"""Tencent Cloud async question-split strategy.

Only one lightweight rule is applied on top of the raw API response:
all Coord entries inside the same ResultList item are treated as fragments of that
single question (this is how the API represents cross-column / cross-page questions).
No box expansion, blanking, orphan merging, or other heuristic post-processing is done.
"""
from __future__ import annotations

import base64
import datetime as _dt
import hashlib
import hmac
import io
import json
import re
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from PIL import Image

from ..config import (
    DATA_DIR,
    TENCENT_KEY_NAMES,
    TENCENT_PRICE_PER_PAGE_CNY,
    TENCENT_REGION_NAMES,
    TENCENT_SID_NAMES,
    ensure_runtime_env,
    get_env,
)
from .common import StrategyError, StrategyResult, make_usage

HOST = "ocr.tencentcloudapi.com"
ENDPOINT = f"https://{HOST}/"
SERVICE = "ocr"
VERSION = "2018-11-19"
MAX_B64_BYTES = 10 * 1024 * 1024


def _sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _hmac_sha256(key: bytes, msg: str) -> bytes:
    return hmac.new(key, msg.encode("utf-8"), hashlib.sha256).digest()


def sign_tc3(secret_id: str, secret_key: str, action: str, payload: str,
             timestamp: int | None = None, region: str = "") -> dict[str, str]:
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


def _post_json(headers: dict[str, str], payload: str, timeout: int) -> tuple[int | None, str, float, str | None]:
    req = urllib.request.Request(ENDPOINT, data=payload.encode("utf-8"), headers=headers, method="POST")
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.read().decode("utf-8", errors="replace"), time.perf_counter() - t0, None
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read().decode("utf-8", errors="replace"), time.perf_counter() - t0, None
    except Exception as exc:  # network error on submit is uncertain: never auto-retry submit
        return None, "", time.perf_counter() - t0, f"{type(exc).__name__}: {exc}"


def _make_pdf_bytes(page_previews: list[Path], width_cap: int = 1600, quality: int = 84) -> tuple[bytes, int]:
    """Build one multi-page PDF from ordered preview page images (keeps page order)."""
    doc = fitz_open()
    try:
        for src in page_previews:
            im = Image.open(src).convert("RGB")
            if im.width > width_cap:
                im = im.resize((width_cap, max(1, round(im.height * width_cap / im.width))), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            im.save(buf, "JPEG", quality=quality, optimize=True)
            # Keep page size proportional to pixels; coordinates are returned relative to API page W/H.
            page = doc.new_page(width=im.width * 0.75, height=im.height * 0.75)
            page.insert_image(page.rect, stream=buf.getvalue())
        return doc.tobytes(garbage=3, deflate=True), doc.page_count
    finally:
        doc.close()


def fitz_open():
    import fitz

    return fitz.open()


def _request_pdf_base64(page_previews: list[Path]) -> tuple[str, int, bytes]:
    attempts = [(1600, 84), (1200, 76), (1000, 70)]
    last_size = 0
    for width_cap, quality in attempts:
        pdf_bytes, page_count = _make_pdf_bytes(page_previews, width_cap=width_cap, quality=quality)
        b64 = base64.b64encode(pdf_bytes).decode("ascii")
        last_size = len(b64)
        if len(b64) <= MAX_B64_BYTES:
            return b64, page_count, pdf_bytes
    raise StrategyError(f"合成 PDF 后 Base64 仍超过 10MB（{last_size} bytes），无法提交腾讯云异步接口")


def _element_text(elements: list[dict] | None) -> str:
    if not elements:
        return ""
    parts = [(e.get("Text") or "").strip() for e in elements]
    return "\n".join(p for p in parts if p).strip()


def normalize_response(resp: dict[str, Any]) -> list[dict[str, Any]]:
    """Turn Tencent Response into one question per ResultList item.

    A ResultList item may carry several Coord quads with CoordPageIndex; all of them
    are kept as fragments of that same question (simple cross-column / cross-page rule).
    """
    qinfos = resp.get("QuestionInfo") or []
    page_meta: dict[int, dict[str, Any]] = {}
    for pi, qi in enumerate(qinfos, 1):
        page_meta[pi] = {
            "Width": float(qi.get("Width") or 1000),
            "Height": float(qi.get("Height") or 1),
            "PageIndex": qi.get("PageIndex"),
        }

    questions: list[dict[str, Any]] = []
    seq = 0
    for qi_page, qi in enumerate(qinfos, 1):
        for rl_idx, item in enumerate(qi.get("ResultList") or [], 1):
            seq += 1
            q_text = _element_text(item.get("Question"))
            opt_text = _element_text(item.get("Option"))
            fig_text = _element_text(item.get("Figure"))
            table_text = _element_text(item.get("Table"))
            combined_text = "\n".join(t for t in (q_text, opt_text, fig_text, table_text) if t).strip()
            m = re.match(r"^\s*(\d{1,2})\s*[\.、．]", q_text)
            q_no = m.group(1) if m else str(seq)

            coords = item.get("Coord") or []
            coord_pages = item.get("CoordPageIndex") or []
            fragments: list[dict[str, Any]] = []
            for k, quad in enumerate(coords):
                cp = int(coord_pages[k]) if k < len(coord_pages) and coord_pages[k] is not None else qi_page
                meta = page_meta.get(cp) or page_meta[qi_page]
                try:
                    xs = [float(quad[p]["X"]) for p in ("LeftTop", "RightTop", "RightBottom", "LeftBottom")]
                    ys = [float(quad[p]["Y"]) for p in ("LeftTop", "RightTop", "RightBottom", "LeftBottom")]
                except Exception:
                    continue
                x0, x1 = min(xs), max(xs)
                y0, y1 = min(ys), max(ys)
                W = max(1.0, float(meta["Width"]))
                H = max(1.0, float(meta["Height"]))
                fragments.append({
                    "page": cp,
                    "bbox_norm": [round(x0 / W, 6), round(y0 / H, 6), round(x1 / W, 6), round(y1 / H, 6)],
                    "bbox_api": [round(x0, 2), round(y0, 2), round(x1, 2), round(y1, 2)],
                    "coord_page_index": cp,
                    "coord_index": k,
                })
            fragments.sort(key=lambda f: (f["page"], f["bbox_norm"][1], f["bbox_norm"][0]))
            questions.append({
                "order": seq,
                "question_no": q_no,
                "page": fragments[0]["page"] if fragments else qi_page,
                "fragments": fragments,
                "text": combined_text,
                "question_text": q_text,
                "option_text": opt_text,
                "figure_text": fig_text,
                "table_text": table_text,
                "source": {"qi_page": qi_page, "result_index": rl_idx},
            })
    return questions


_TENCENT_RUN_LOCK = threading.Lock()


def run_tencent_async(page_rows: list[dict], run_dir: Path, config: dict[str, Any] | None = None) -> StrategyResult:
    """Run one Tencent async job; process-level calls are strictly serial."""
    with _TENCENT_RUN_LOCK:
        return _run_tencent_async_locked(page_rows, run_dir, config)


def _run_tencent_async_locked(page_rows: list[dict], run_dir: Path, config: dict[str, Any] | None = None) -> StrategyResult:
    ensure_runtime_env()
    config = config or {}
    sid = get_env(*TENCENT_SID_NAMES)
    skey = get_env(*TENCENT_KEY_NAMES)
    if not (sid and skey):
        raise StrategyError("缺少腾讯云凭据：请设置 TENCENTCLOUD_SECRET_ID / TENCENTCLOUD_SECRET_KEY 环境变量")
    region = get_env(*TENCENT_REGION_NAMES) or "ap-guangzhou"
    poll_interval = float(config.get("poll_interval_s", 3.0))
    max_wait = float(config.get("poll_timeout_s", 300.0))

    page_paths = [Path(row.get("local_preview_path") or (DATA_DIR / row["preview_path"])) for row in page_rows]
    b64, page_count, pdf_bytes = _request_pdf_base64(page_paths)
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "tencent_input.pdf").write_bytes(pdf_bytes)

    usage_records: list[dict[str, Any]] = []
    api_calls = 0
    t_start = time.perf_counter()
    submit_elapsed_ms = 0
    job_id = None

    payload = json.dumps({"ImageBase64List": [b64], "ModelType": "youtu_crop"}, ensure_ascii=False)
    headers = sign_tc3(sid, skey, "SubmitQuestionSplitJob", payload, region=region)
    http_status, body, submit_elapsed, exc = _post_json(headers, payload, timeout=180)
    api_calls += 1
    submit_elapsed_ms = round(submit_elapsed * 1000)
    if exc:
        usage_records.append(make_usage(
            "tencent", "SubmitQuestionSplitJob", "async_submit", 1, submit_elapsed_ms,
            cost_cny=page_count * TENCENT_PRICE_PER_PAGE_CNY,
            billable_units={"pages": page_count, "unit_price_cny": TENCENT_PRICE_PER_PAGE_CNY},
            detail={"error": exc, "http_status": http_status, "note": "提交结果不确定，不自动重试以避免重复计费"},
        ))
        raise StrategyError(f"腾讯云提交异常（不自动重试）：{exc}", usage_records)
    try:
        parsed = json.loads(body)
    except Exception:
        parsed = {"raw": body[:2000]}
    resp = parsed.get("Response") or {}
    job_id = resp.get("JobId")
    if resp.get("Error") or not job_id:
        err = resp.get("Error") or {"Message": "no JobId returned"}
        usage_records.append(make_usage(
            "tencent", "SubmitQuestionSplitJob", "async_submit", 1, submit_elapsed_ms,
            cost_cny=page_count * TENCENT_PRICE_PER_PAGE_CNY,
            billable_units={"pages": page_count, "unit_price_cny": TENCENT_PRICE_PER_PAGE_CNY},
            detail={"error": err, "http_status": http_status},
        ))
        raise StrategyError(f"腾讯云提交失败：{err}", usage_records)

    # Poll same JobId (queries are not double billed).
    polls: list[dict[str, Any]] = []
    poll_started = time.perf_counter()
    qresp: dict[str, Any] = {}
    status = None
    while time.perf_counter() - poll_started <= max_wait:
        time.sleep(poll_interval)
        q_payload = json.dumps({"JobId": job_id})
        q_headers = sign_tc3(sid, skey, "DescribeQuestionSplitJob", q_payload, region=region)
        q_http, q_body, q_elapsed, q_exc = _post_json(q_headers, q_payload, timeout=90)
        api_calls += 1
        poll_rec = {"http_status": q_http, "elapsed_ms": round(q_elapsed * 1000), "exception": q_exc}
        if q_exc:
            poll_rec["status"] = "NETWORK_ERROR"
            polls.append(poll_rec)
            continue
        try:
            qparsed = json.loads(q_body)
            qresp = qparsed.get("Response") or {}
        except Exception:
            poll_rec["status"] = "NON_JSON"
            polls.append(poll_rec)
            continue
        status = qresp.get("JobStatus")
        poll_rec["status"] = status
        poll_rec["error"] = qresp.get("Error")
        polls.append(poll_rec)
        if qresp.get("Error"):
            break
        if status in ("DONE", "FAIL"):
            break
    else:
        qresp = {}

    total_duration_ms = round((time.perf_counter() - t_start) * 1000)
    poll_duration_ms = round((time.perf_counter() - poll_started) * 1000)
    usage_record = make_usage(
        "tencent",
        "SubmitQuestionSplitJob/DescribeQuestionSplitJob",
        "async_paper_split",
        calls=api_calls,
        duration_ms=total_duration_ms,
        cost_cny=page_count * TENCENT_PRICE_PER_PAGE_CNY,
        billable_units={"pages": page_count, "unit_price_cny": TENCENT_PRICE_PER_PAGE_CNY},
        detail={
            "job_id": job_id,
            "region": region,
            "submit_elapsed_ms": submit_elapsed_ms,
            "poll_count": len(polls),
            "poll_duration_ms": poll_duration_ms,
            "polls": polls,
            "free_quota_note": "成本按官方后付费刊例价 0.24 元/页统计；若账号有免费资源包抵扣，实际现金可能为 0。",
        },
    )
    usage_records.append(usage_record)

    if not qresp:
        raise StrategyError(f"腾讯云查询超时（>{max_wait:.0f}s）", usage_records)
    if qresp.get("Error"):
        raise StrategyError(f"腾讯云查询失败：{qresp.get('Error')}", usage_records)
    if status == "FAIL":
        raise StrategyError(
            f"腾讯云处理失败：{qresp.get('ErrorCode') or ''} {qresp.get('ErrorMessage') or ''}".strip(), usage_records
        )
    if status != "DONE":
        raise StrategyError(f"腾讯云任务未完成，最后状态：{status}", usage_records)

    (run_dir / "tencent_raw_response.json").write_text(
        json.dumps(parsed, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    questions = normalize_response(qresp)
    if not questions:
        raise StrategyError("腾讯云返回 DONE，但 ResultList 为空", usage_records)

    return StrategyResult(
        questions=questions,
        usage=usage_records,
        total_pages=page_count,
        meta={
            "job_id": job_id,
            "region": region,
            "api_pages": page_count,
            "raw_result_items": len(questions),
            "submit_elapsed_ms": submit_elapsed_ms,
            "poll_count": len(polls),
            "java_api_calls": api_calls,
            "strategy_note": "同一 ResultList 内的多个 Coord 原样合并为一道题的多个片段；不做额外后处理。",
        },
    )