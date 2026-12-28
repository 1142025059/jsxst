"""Alibaba Cloud Bailian EduTutor CutQuestions question-split strategy.

CutQuestions is a synchronous single-page API (EduTutor 2025-07-07):
POST https://edututor.cn-hangzhou.aliyuncs.com/service/cutApi?workspaceId=llm-xxx
body: {"image": "<public image URL>", "parameters": {"struct": true, "extract_images": false}}

Because the API only accepts a publicly reachable image URL (no binary/base64
upload), each page preview is first published to a temporary URL:
  1. Aliyun OSS (preferred): upload the preview JPEG with a signed URL
     (ALIYUN_OSS_BUCKET, optional ALIYUN_OSS_ENDPOINT / ALIYUN_OSS_PREFIX,
     optional ALIYUN_OSS_ACCESS_KEY_ID / ALIYUN_OSS_ACCESS_KEY_SECRET falling
     back to ALIBABA_CLOUD_ACCESS_KEY_ID / ALIBABA_CLOUD_ACCESS_KEY_SECRET);
  2. JSXST_PUBLIC_BASE_URL: when the service itself is publicly reachable,
     use {base}/media/<preview_path> without uploading anything.

Post-processing on the raw API response is deliberately limited to:
1. turning each 8-number `pos_list` polygon (4 corner points) into an
   axis-aligned bbox fragment; multiple polygons = multiple fragments of the
   same question;
2. assembling text from structured `info` (stem + option + subquestion;
   answer kept separately);
3. numbering questions sequentially 1..N in returned order.
No box expansion, blanking or other heuristic geometry post-processing.
"""
from __future__ import annotations

import hashlib
import json
import threading
import time
from pathlib import Path
from typing import Any
from urllib.parse import quote

from PIL import Image

from ..config import (
    ALIYUN_AK_NAMES,
    ALIYUN_CUT_COORD_SPACE_NAMES,
    ALIYUN_OSS_AK_NAMES,
    ALIYUN_OSS_BUCKET_NAMES,
    ALIYUN_OSS_ENDPOINT_NAMES,
    ALIYUN_OSS_PREFIX_NAMES,
    ALIYUN_OSS_SK_NAMES,
    ALIYUN_PUBLIC_BASE_NAMES,
    ALIYUN_SK_NAMES,
    ALIYUN_WORKSPACE_NAMES,
    DATA_DIR,
    ensure_runtime_env,
    get_env,
)
from .common import StrategyError, StrategyResult, make_usage

ALIYUN_REGION = "cn-hangzhou"
ALIYUN_ENDPOINT = "edututor.cn-hangzhou.aliyuncs.com"
DEFAULT_OSS_ENDPOINT = "https://oss-cn-hangzhou.aliyuncs.com"
DEFAULT_OSS_PREFIX = "jsxst/aliyun_cut/"
SIGNED_URL_TTL_S = 600
# Public beta rate limit is 5 QPS per account; keep a small safety margin and
# enforce it globally across all worker threads/process-local runs.
MIN_CALL_INTERVAL_S = 0.21

_RATE_LOCK = threading.Lock()
_LAST_CALL_TS = 0.0


def _throttle() -> None:
    global _LAST_CALL_TS
    with _RATE_LOCK:
        now = time.monotonic()
        wait = (_LAST_CALL_TS + MIN_CALL_INTERVAL_S) - now
        if wait > 0:
            time.sleep(wait)
            now = time.monotonic()
        _LAST_CALL_TS = now


# ---------------------------------------------------------------------------
# Public image URL hosting
# ---------------------------------------------------------------------------

class _PageUrlProvider:
    """Publish one local page preview at a temporary public image URL."""

    def __init__(self) -> None:
        self.bucket_name = (get_env(*ALIYUN_OSS_BUCKET_NAMES) or "").strip()
        endpoint = (get_env(*ALIYUN_OSS_ENDPOINT_NAMES) or DEFAULT_OSS_ENDPOINT).strip()
        if endpoint and not endpoint.startswith(("http://", "https://")):
            endpoint = "https://" + endpoint
        self.endpoint = endpoint
        prefix = (get_env(*ALIYUN_OSS_PREFIX_NAMES) or DEFAULT_OSS_PREFIX).strip().strip("/")
        self.prefix = f"{prefix}/" if prefix else ""
        self.public_base = (get_env(*ALIYUN_PUBLIC_BASE_NAMES) or "").strip().rstrip("/")
        self.oss_ak = get_env(*ALIYUN_OSS_AK_NAMES) or get_env(*ALIYUN_AK_NAMES)
        self.oss_sk = get_env(*ALIYUN_OSS_SK_NAMES) or get_env(*ALIYUN_SK_NAMES)
        self._bucket = None

    @property
    def mode(self) -> str:
        if self.bucket_name:
            return "oss"
        if self.public_base:
            return "public_base_url"
        return "none"

    def _bucket_client(self):
        if self._bucket is None:
            import oss2

            auth = oss2.Auth(self.oss_ak, self.oss_sk)
            self._bucket = oss2.Bucket(auth, self.endpoint, self.bucket_name)
        return self._bucket

    def prepare(self, local_path: Path, page_order: int, preview_path: str | None = None) -> tuple[str, str | None]:
        """Return (public Image URL, OSS object key to clean up or None)."""
        if self.mode == "oss":
            if not (self.oss_ak and self.oss_sk):
                raise StrategyError(
                    "缺少 OSS 访问凭据：请设置 ALIBABA_CLOUD_ACCESS_KEY_ID / ALIBABA_CLOUD_ACCESS_KEY_SECRET"
                )
            data = local_path.read_bytes()
            digest = hashlib.sha256(data).hexdigest()[:24]
            key = f"{self.prefix}{digest}_{int(page_order):03d}.jpg"
            bucket = self._bucket_client()
            bucket.put_object(key, data, headers={"Content-Type": "image/jpeg"})
            url = bucket.sign_url("GET", key, SIGNED_URL_TTL_S, slash_safe=True)
            return url, key
        if self.mode == "public_base_url":
            rel = str(preview_path or "").replace("\\", "/").lstrip("/")
            if not rel:
                raise StrategyError("页面预览缺少 preview_path，无法拼接公网 URL")
            return f"{self.public_base}/media/{quote(rel, safe='/')}", None
        raise StrategyError(
            "缺少图片公网托管配置：请设置 ALIYUN_OSS_BUCKET（推荐）或 JSXST_PUBLIC_BASE_URL"
        )

    def cleanup(self, object_key: str | None) -> None:
        if not object_key or self.mode != "oss":
            return
        try:
            self._bucket_client().delete_object(object_key)
        except Exception:
            pass


# ---------------------------------------------------------------------------
# API call
# ---------------------------------------------------------------------------

def _format_sdk_error(exc: Exception) -> str:
    code = getattr(exc, "code", None) or ""
    message = getattr(exc, "message", None) or str(exc)
    request_id = getattr(exc, "request_id", None) or ""
    parts = [str(message)]
    if code:
        parts.append(f"code={code}")
    if request_id:
        parts.append(f"request_id={request_id}")
    return "；".join(p for p in parts if p)


def _call_cut_questions(client: Any, workspace_id: str, image_url: str,
                        timeout_s: float) -> tuple[dict[str, Any], int]:
    """Call CutQuestions once and return normalized response fields + elapsed ms."""
    from alibabacloud_edututor20250707 import models as edu_models
    from alibabacloud_tea_util import models as util_models

    request = edu_models.CutQuestionsRequest(
        workspace_id=workspace_id,
        image=image_url,
        parameters=edu_models.CutQuestionsRequestParameters(struct=True, extract_images=False),
    )
    runtime = util_models.RuntimeOptions(
        connect_timeout=max(1000, int(timeout_s * 1000)),
        read_timeout=max(1000, int(timeout_s * 1000)),
        autoretry=False,
        max_attempts=1,
    )
    t0 = time.perf_counter()
    resp = client.cut_questions_with_options(request, {}, runtime)
    elapsed_ms = round((time.perf_counter() - t0) * 1000)

    body = getattr(resp, "body", None)
    if body is None:
        raise StrategyError("CutQuestions 返回空响应体")
    out = {
        "request_id": getattr(body, "request_id", None),
        "success": bool(getattr(body, "success", False)),
        "code": getattr(body, "code", None),
        "message": getattr(body, "message", None),
        "http_status_code": getattr(body, "http_status_code", None) or getattr(resp, "status_code", None),
        "input_tokens": int(getattr(body, "input_tokens", 0) or 0),
        "output_tokens": int(getattr(body, "output_tokens", 0) or 0),
        "data_raw": getattr(body, "data", None),
    }
    if not out["success"]:
        raise StrategyError(
            "CutQuestions 调用失败：code=%s message=%s request_id=%s"
            % (out["code"], out["message"], out["request_id"])
        )
    return out, elapsed_ms


def _parse_payload(data_raw: Any) -> dict[str, Any]:
    """`data` comes back as a JSON string that must be parsed a second time."""
    if isinstance(data_raw, dict):
        return data_raw
    if not data_raw:
        raise StrategyError("CutQuestions 返回 data 为空")
    try:
        payload = json.loads(data_raw)
    except Exception as exc:
        raise StrategyError(f"CutQuestions data 不是合法 JSON：{exc}") from exc
    if not isinstance(payload, dict):
        raise StrategyError("CutQuestions data 不是 JSON 对象")
    return payload


# ---------------------------------------------------------------------------
# Response normalization
# ---------------------------------------------------------------------------

def _quad_bounds_xy(quad: Any) -> tuple[float, float, float, float] | None:
    """CutQuestions pos_list entries are 8 numbers: x1,y1,x2,y2,x3,y3,x4,y4."""
    if not isinstance(quad, (list, tuple)) or len(quad) < 8:
        return None
    try:
        vals = [float(v) for v in quad[:8]]
    except (TypeError, ValueError):
        return None
    xs = vals[0::2]
    ys = vals[1::2]
    return min(xs), min(ys), max(xs), max(ys)


def _resolve_coord_mode(quads: list[Any], W: float, H: float, override: str | None = None) -> str:
    """Guess whether pos_list is in original-image pixels or normalized units.

    Docs do not state the coordinate space, and the published example values
    look like pixels. Auto mode therefore defaults to pixels and only switches
    to normalized units when coordinates clearly overflow the page or are 0..1.
    Set ALIYUN_CUT_COORD_SPACE=pixel|norm1000|norm1 to force a mode after the
    first live probe.
    """
    mode = (override or "").strip().lower()
    if mode in ("pixel", "px"):
        return "pixel"
    if mode in ("norm1000", "normalized_1000", "1000"):
        return "norm1000"
    if mode in ("norm1", "normalized_1", "1"):
        return "norm1"

    max_abs = 0.0
    seen = 0
    for q in quads:
        b = _quad_bounds_xy(q)
        if b is None:
            continue
        seen += 1
        max_abs = max(max_abs, abs(b[0]), abs(b[1]), abs(b[2]), abs(b[3]))
    if not seen:
        return "pixel"
    if max_abs <= 1.0:
        return "norm1"
    max_dim = max(W, H)
    if max_abs > max_dim * 1.01 and max_abs <= 1010.0:
        return "norm1000"
    if max_abs <= 1000.5 and max_dim > 1050.0 and max_abs < max_dim * 0.8:
        return "norm1000"
    return "pixel"


def _scale_bounds(bounds: tuple[float, float, float, float], mode: str,
                  W: float, H: float) -> tuple[float, float, float, float]:
    x0, y0, x1, y1 = bounds
    if mode == "norm1":
        x0, x1 = x0 * W, x1 * W
        y0, y1 = y0 * H, y1 * H
    elif mode == "norm1000":
        x0, x1 = x0 * W / 1000.0, x1 * W / 1000.0
        y0, y1 = y0 * H / 1000.0, y1 * H / 1000.0
    x0 = min(max(x0, 0.0), W)
    x1 = min(max(x1, 0.0), W)
    y0 = min(max(y0, 0.0), H)
    y1 = min(max(y1, 0.0), H)
    return x0, y0, x1, y1


def _build_fragments(quads: list[Any], page_order: int, W: float, H: float,
                     mode: str) -> list[dict[str, Any]]:
    fragments: list[dict[str, Any]] = []
    for k, quad in enumerate(quads):
        bounds = _quad_bounds_xy(quad)
        if bounds is None:
            continue
        x0, y0, x1, y1 = _scale_bounds(bounds, mode, W, H)
        if x1 - x0 <= 1.0 or y1 - y0 <= 1.0:
            continue
        fragments.append({
            "page": page_order,
            "bbox_norm": [round(x0 / W, 6), round(y0 / H, 6), round(x1 / W, 6), round(y1 / H, 6)],
            "bbox_api": [round(x0, 2), round(y0, 2), round(x1, 2), round(y1, 2)],
            "coord_index": k,
        })
    fragments.sort(key=lambda f: (f["bbox_norm"][1], f["bbox_norm"][0]))
    return fragments


def _as_nodes(value: Any) -> list[dict[str, Any]]:
    """Docs say stem is an array while the example is an object; accept both."""
    if isinstance(value, dict):
        return [value]
    if isinstance(value, list):
        return [v for v in value if isinstance(v, dict)]
    return []


def _extract_texts(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value.strip()] if value.strip() else []
    if isinstance(value, dict):
        text = value.get("text")
        return [str(text).strip()] if isinstance(text, str) and text.strip() else []
    if isinstance(value, list):
        out: list[str] = []
        for item in value:
            out.extend(_extract_texts(item))
        return out
    return []


def _collect_info_quads(info: dict[str, Any], depth: int = 0) -> list[Any]:
    """Fallback when top-level pos_list is empty: union of structured sub quads."""
    if depth > 8:
        return []
    quads: list[Any] = []

    def _add(node: dict[str, Any]) -> None:
        for quad in node.get("pos_list") or []:
            if _quad_bounds_xy(quad) is not None:
                quads.append(quad)

    for node in _as_nodes(info.get("stem")):
        _add(node)
    for key in ("option", "figure", "answer"):
        for node in _as_nodes(info.get(key)):
            _add(node)
    for sub in _as_nodes(info.get("subquestion")):
        quads.extend(_collect_info_quads(sub, depth + 1))
    return quads


def _compose_question_text(info: dict[str, Any], depth: int = 0) -> tuple[str, str, str]:
    """Return (question_text, option_text, answer_text) assembled from info."""
    question_parts = _extract_texts(info.get("stem"))
    option_parts = _extract_texts(info.get("option"))
    answer_parts = _extract_texts(info.get("answer"))
    if depth < 8:
        for sub in _as_nodes(info.get("subquestion")):
            sub_q, sub_o, sub_a = _compose_question_text(sub, depth + 1)
            if sub_q:
                question_parts.append(sub_q)
            if sub_o:
                option_parts.append(sub_o)
            if sub_a:
                answer_parts.append(sub_a)
    join = lambda parts: "\n".join(p.strip() for p in parts if p and p.strip()).strip()
    return join(question_parts), join(option_parts), join(answer_parts)


def normalize_page_questions(
    payload: dict[str, Any],
    page_order: int,
    W: float,
    H: float,
    request_id: str | None = None,
    coord_override: str | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], str]:
    """Turn one page's CutQuestions payload into unnumbered question dicts."""
    raw_questions = payload.get("questions") if isinstance(payload, dict) else None
    if not isinstance(raw_questions, list):
        return [], [], "pixel"

    all_pos_quads: list[Any] = []
    for item in raw_questions:
        if isinstance(item, dict):
            for quad in item.get("pos_list") or []:
                if _quad_bounds_xy(quad) is not None:
                    all_pos_quads.append(quad)
    mode = _resolve_coord_mode(all_pos_quads, W, H, coord_override)

    questions: list[dict[str, Any]] = []
    anomalies: list[dict[str, Any]] = []
    for idx, item in enumerate(raw_questions):
        if not isinstance(item, dict):
            continue
        info = item.get("info") if isinstance(item.get("info"), dict) else {}
        quads = list(item.get("pos_list") or [])
        if not any(_quad_bounds_xy(q) is not None for q in quads):
            quads = _collect_info_quads(info)
        fragments = _build_fragments(quads, page_order, W, H, mode)
        if not fragments:
            anomalies.append({
                "page": page_order,
                "question_index": idx,
                "issue": "no_valid_pos_list",
            })
            continue
        question_text, option_text, answer_text = _compose_question_text(info)
        full_text = "\n".join(p for p in (question_text, option_text) if p).strip()
        questions.append({
            "page": page_order,
            "fragments": fragments,
            "text": full_text,
            "question_text": question_text,
            "option_text": option_text,
            "answer_text": answer_text,
            "question_type": str(info.get("type") or ""),
            "source": {
                "page_order": page_order,
                "question_index": idx,
                "request_id": request_id,
            },
        })
    return questions, anomalies, mode


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

def _page_size(row: dict[str, Any], path: Path) -> tuple[float, float]:
    W = float(row.get("width") or 0)
    H = float(row.get("height") or 0)
    if W <= 0 or H <= 0:
        with Image.open(path) as im:
            W, H = float(im.width), float(im.height)
    return max(1.0, W), max(1.0, H)


def _aggregate_usage(api_calls: int, duration_ms: int, input_tokens: int, output_tokens: int,
                     hosting: str, page_summaries: list[dict[str, Any]]) -> dict[str, Any]:
    return make_usage(
        "aliyun",
        "EduTutor.CutQuestions",
        "sync_paper_split",
        calls=api_calls,
        duration_ms=duration_ms,
        prompt_tokens=input_tokens,
        completion_tokens=output_tokens,
        cost_cny=0.0,
        detail={
            "region": ALIYUN_REGION,
            "endpoint": f"https://{ALIYUN_ENDPOINT}/service/cutApi",
            "image_hosting": hosting,
            "pages": page_summaries,
            "token_note": "input_tokens/output_tokens 为接口返回的模型 token 用量（公测阶段不计费）。",
            "free_quota_note": "公测阶段免费：单账号单接口每天 1000 次调用、5 QPS；成本按 0 元统计，商用价格以阿里云官方为准。",
        },
    )


def run_aliyun_cut(page_rows: list[dict], run_dir: Path,
                   config: dict[str, Any] | None = None) -> StrategyResult:
    """Run CutQuestions once per page (synchronous single-page API)."""
    ensure_runtime_env()
    config = config or {}

    ak = get_env(*ALIYUN_AK_NAMES)
    sk = get_env(*ALIYUN_SK_NAMES)
    workspace_id = get_env(*ALIYUN_WORKSPACE_NAMES)
    missing: list[str] = []
    if not ak:
        missing.append(ALIYUN_AK_NAMES[0])
    if not sk:
        missing.append(ALIYUN_SK_NAMES[0])
    if not workspace_id:
        missing.append(ALIYUN_WORKSPACE_NAMES[0])
    if missing:
        raise StrategyError("缺少阿里云百炼凭据：请设置环境变量 " + "、".join(missing))

    provider = _PageUrlProvider()
    if provider.mode == "none":
        raise StrategyError("缺少图片公网托管配置：请设置 ALIYUN_OSS_BUCKET（推荐）或 JSXST_PUBLIC_BASE_URL")
    hosting = provider.mode

    timeout_s = float(config.get("request_timeout_s") or 120.0)
    coord_override = (get_env(*ALIYUN_CUT_COORD_SPACE_NAMES) or "").strip() or None

    from alibabacloud_edututor20250707.client import Client as EduTutorClient
    from alibabacloud_tea_openapi import models as open_api_models

    client = EduTutorClient(open_api_models.Config(
        access_key_id=ak,
        access_key_secret=sk,
        region_id=ALIYUN_REGION,
        endpoint=ALIYUN_ENDPOINT,
        connect_timeout=max(1000, int(timeout_s * 1000)),
        read_timeout=max(1000, int(timeout_s * 1000)),
    ))

    ordered = sorted(page_rows, key=lambda r: int(r.get("page_order") or 0))
    if not ordered:
        raise StrategyError("任务没有页面预览，无法调用 CutQuestions")

    out_dir = run_dir / "aliyun_cut"
    out_dir.mkdir(parents=True, exist_ok=True)

    page_summaries: list[dict[str, Any]] = []
    anomalies: list[dict[str, Any]] = []
    raw_questions: list[dict[str, Any]] = []
    api_calls = 0
    total_in = 0
    total_out = 0
    t_start = time.perf_counter()

    def _fail(message: str) -> StrategyError:
        usage = _aggregate_usage(
            api_calls, round((time.perf_counter() - t_start) * 1000),
            total_in, total_out, hosting, page_summaries,
        )
        return StrategyError(message, [usage])

    for row in ordered:
        page_order = int(row.get("page_order") or 0)
        path = Path(row.get("local_preview_path") or (DATA_DIR / str(row.get("preview_path") or "")))
        if not path.is_file():
            raise _fail(f"第 {page_order} 页预览图不存在：{path}")
        W, H = _page_size(row, path)

        upload_key = None
        elapsed_ms = 0
        try:
            try:
                image_url, upload_key = provider.prepare(path, page_order, row.get("preview_path"))
            except StrategyError as exc:
                raise _fail(f"第 {page_order} 页图片公网化失败：{exc}") from exc
            except Exception as exc:
                raise _fail(f"第 {page_order} 页图片公网化失败：{type(exc).__name__}: {exc}") from exc

            api_calls += 1
            _throttle()
            try:
                call_data, elapsed_ms = _call_cut_questions(client, workspace_id, image_url, timeout_s)
            except StrategyError as exc:
                raise _fail(f"第 {page_order} 页 {exc}") from exc
            except Exception as exc:
                raise _fail(f"第 {page_order} 页 CutQuestions 调用失败：{_format_sdk_error(exc)}") from exc
        finally:
            provider.cleanup(upload_key)

        request_id = call_data.get("request_id")
        in_tok = int(call_data.get("input_tokens") or 0)
        out_tok = int(call_data.get("output_tokens") or 0)
        total_in += in_tok
        total_out += out_tok

        try:
            payload = _parse_payload(call_data.get("data_raw"))
        except StrategyError as exc:
            raise _fail(f"第 {page_order} 页 {exc}") from exc

        raw_dump = {
            "page_order": page_order,
            "request_id": request_id,
            "success": call_data.get("success"),
            "code": call_data.get("code"),
            "message": call_data.get("message"),
            "http_status_code": call_data.get("http_status_code"),
            "input_tokens": in_tok,
            "output_tokens": out_tok,
            "elapsed_ms": elapsed_ms,
            "data": payload,
        }
        (out_dir / f"page_{page_order:03d}_response.json").write_text(
            json.dumps(raw_dump, ensure_ascii=False, indent=2), encoding="utf-8"
        )

        page_questions, page_anomalies, coord_mode = normalize_page_questions(
            payload, page_order, W, H, request_id=request_id, coord_override=coord_override
        )
        raw_questions.extend(page_questions)
        anomalies.extend(page_anomalies)
        page_summaries.append({
            "page_order": page_order,
            "request_id": request_id,
            "elapsed_ms": elapsed_ms,
            "input_tokens": in_tok,
            "output_tokens": out_tok,
            "question_count": len(page_questions),
            "question_count_api": len(payload.get("questions") or []) if isinstance(payload.get("questions"), list) else 0,
            "anomalies": len(page_anomalies),
            "coord_mode": coord_mode,
        })

    total_duration_ms = round((time.perf_counter() - t_start) * 1000)
    usage = _aggregate_usage(api_calls, total_duration_ms, total_in, total_out, hosting, page_summaries)
    if not raw_questions:
        raise StrategyError("CutQuestions 未返回任何题目", [usage])

    questions: list[dict[str, Any]] = []
    for seq, q in enumerate(raw_questions, 1):
        item = dict(q)
        item["order"] = seq
        item["question_no"] = str(seq)
        questions.append(item)

    return StrategyResult(
        questions=questions,
        usage=[usage],
        total_pages=len(ordered),
        meta={
            "api": "aliyun_bailian_edututor_cutquestions",
            "endpoint": ALIYUN_ENDPOINT,
            "region": ALIYUN_REGION,
            "image_hosting": hosting,
            "api_pages": len(ordered),
            "api_calls": api_calls,
            "input_tokens": total_in,
            "output_tokens": total_out,
            "anomalies": anomalies,
            "page_summaries": page_summaries,
            "strategy_note": "每题 pos_list 的多个四边形各生成一个片段；坐标口径自动识别（ALIYUN_CUT_COORD_SPACE 可覆盖为 pixel/norm1000/norm1）；题号按返回顺序 1..N；不做扩框/涂白等后处理。",
        },
    )