"""Read-only stage-by-stage Trace for workflow parsing runs.

The workflow already stores rich intermediate artifacts under
``service/data/runs/run_<id>/workflow`` (OCR lines, candidate blocks, raw VLM
responses, clean decisions, ownership ledger and delivery boxes).  This module
stitches them into one timeline so a bad case can be traced block-by-block and
question-by-question:

    OCR -> candidate blocks -> grouping -> clean -> ownership -> delivery

It does not modify any run data and never calls external services.
"""
from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any
from urllib.parse import quote

from .config import DATA_DIR, RUN_DIR
from .db import db, loads

SCHEMA_VERSION = 1
_OPTION_LABEL_RE = re.compile(r"^[\(（]\s*[A-Za-z]\s*[\)）]$")


def _load_json(path: Path, default: Any = None) -> Any:
    try:
        if path.is_file():
            return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        pass
    return default


def _bid_key(bid: str) -> int:
    m = re.match(r"^[A-Za-z]+(\d+)$", str(bid))
    return int(m.group(1)) if m else 10**9


def _file_url(path: Path) -> str | None:
    """Map a local file under DATA_DIR to the existing /media URL."""
    try:
        rel = Path(path).resolve().relative_to(DATA_DIR.resolve()).as_posix()
    except Exception:
        return None
    return f"/media/{rel}"


def _artifact(run_id: int, work: Path, rel: str | None, label: str | None = None) -> dict[str, Any] | None:
    if not rel:
        return None
    rel = str(rel).replace("\\", "/")
    p = work / rel
    if not p.is_file():
        return None
    return {
        "label": label or p.name,
        "path": rel,
        "url": f"/api/runs/{run_id}/trace/artifact?path={quote(rel)}",
    }


def resolve_trace_artifact(run_id: int, rel_path: str) -> Path:
    """Resolve a Trace artifact path safely inside run_<id>/workflow or agent_react/crops."""
    run_dir = (RUN_DIR / f"run_{int(run_id)}").resolve()
    raw = str(rel_path or "").replace("\\", "/").strip()
    if not raw or raw.startswith("/") or re.match(r"^[A-Za-z]:", raw):
        raise ValueError("非法 Trace 产物路径")
    if (
        raw.startswith("agent_react/")
        or raw.startswith("crops/")
        or raw.startswith("tencent_")
    ):
        base = run_dir
    else:
        base = (run_dir / "workflow").resolve()
        if not base.is_dir():
            raise ValueError("该 run 没有 workflow 产物目录")
    p = (base / raw).resolve()
    try:
        p.relative_to(base)
    except ValueError as exc:
        raise ValueError("非法 Trace 产物路径") from exc
    if not p.is_file():
        return None
    return p


def _page_size(path: Path) -> tuple[int, int] | None:
    try:
        from PIL import Image

        with Image.open(path) as im:
            return int(im.width), int(im.height)
    except Exception:
        return None


def _q_key(qi: int, number: str | None = None) -> str:
    return str(qi)


def build_run_trace(run_id: int) -> dict[str, Any]:
    run_id = int(run_id)
    with db() as conn:
        row = conn.execute(
            """SELECT r.*, t.name AS task_name
               FROM parsing_runs r LEFT JOIN tasks t ON t.id = r.task_id
               WHERE r.id = ?""",
            (run_id,),
        ).fetchone()
    if not row:
        raise ValueError("运行记录不存在")
    row = dict(row)
    strategy = str(row.get("strategy") or "")
    base_out = {
        "available": False,
        "schema_version": SCHEMA_VERSION,
        "run_id": run_id,
        "task_id": row.get("task_id"),
        "task_name": row.get("task_name"),
        "strategy": strategy,
    }
    if strategy == "agent_react":
        from .agent_trace import build_agent_run_trace

        return build_agent_run_trace(run_id, row)
    if strategy == "tencent_async":
        from .tencent_trace import build_tencent_run_trace

        return build_tencent_run_trace(run_id, row)
    if strategy != "workflow_7bad":
        return {**base_out, "reason": f"当前仅 workflow_7bad / agent_react / tencent_async 策略支持 Trace（本次策略：{strategy or '未知'}）"}

    run_dir = RUN_DIR / f"run_{run_id}"
    work = run_dir / "workflow"
    if not work.is_dir():
        return {**base_out, "reason": "未找到 workflow 产物目录（可能运行失败、运行中或产物已清理）"}

    meta_from_run = loads(row.get("result_json"), {}) or {}
    run_meta = meta_from_run if isinstance(meta_from_run, dict) else {}

    # ---------- load artifacts ----------
    blocks_doc = _load_json(work / "candidates/t1/blocks.json", {}) or {}
    blocks = blocks_doc.get("blocks") or []
    blocks_by_id: dict[str, dict] = {str(b.get("id")): b for b in blocks if b.get("id")}
    raw_doc = _load_json(work / "candidates/t1/blocks_raw.json", {}) or {}
    raw_blocks = raw_doc.get("blocks") or []
    raw_ids = {str(b.get("id")) for b in raw_blocks if b.get("id")}
    filtered_out_ids = sorted(raw_ids - set(blocks_by_id), key=_bid_key)

    group_pred = _load_json(work / "group_think/predictions.json", {}) or {}
    g_task = (group_pred.get("tasks") or [{}])[0] or {}
    grouping = g_task.get("grouping") or {}
    g_questions = grouping.get("questions") or []
    g_ignored = [str(x) for x in (grouping.get("ignored_blocks") or [])]
    g_missing = [str(x) for x in (grouping.get("missing_blocks") or [])]
    ignored_set = set(g_ignored)
    missing_set = set(g_missing)

    clean_pred = _load_json(work / "clean/predictions.json", {}) or {}
    c_task = (clean_pred.get("tasks") or [{}])[0] or {}
    c_questions = c_task.get("questions") or []
    clean_reliability = clean_pred.get("reliability") or {}

    own_trace = _load_json(work / "clean/ownership_trace.json", {}) or {}
    own_blocks = own_trace.get("blocks") or {}
    own_summary = own_trace.get("summary") or {}
    option_row_stats = own_trace.get("option_row_rule_stats") or {}
    questions_delivery = own_trace.get("questions_delivery") or {}

    # qi -> printed question number
    qi_to_number: dict[int, str] = {}
    for q in c_questions:
        try:
            qi = int(q.get("id"))
        except Exception:
            continue
        qi_to_number[qi] = str(q.get("number") or qi)
    for idx, gq in enumerate(g_questions, 1):
        try:
            qi = int(gq.get("idx") or idx)
        except Exception:
            qi = idx
        qi_to_number.setdefault(qi, str(gq.get("number") or qi))

    # grouping ownership per candidate block
    group_owner_by_bid: dict[str, dict[str, Any]] = {}
    for idx, gq in enumerate(g_questions, 1):
        try:
            qi = int(gq.get("idx") or idx)
        except Exception:
            qi = idx
        number = str(gq.get("number") or qi_to_number.get(qi, qi))
        for bid in gq.get("block_ids") or []:
            group_owner_by_bid[str(bid)] = {"qi": qi, "number": number}

    # clean VLM records
    vlm_records: list[tuple[dict[str, Any], str]] = []
    vlm_dir = work / "clean" / "vlm"
    if vlm_dir.is_dir():
        for f in sorted(vlm_dir.glob("*.json"), key=lambda x: _bid_key(re.sub(r"\D", "", x.stem) or "0")):
            rec = _load_json(f, {}) or {}
            if isinstance(rec, dict):
                vlm_records.append((rec, f.relative_to(work).as_posix()))

    clean_views_by_bid: dict[str, list[dict[str, Any]]] = defaultdict(list)
    clean_removed_by_bid: dict[str, list[dict[str, Any]]] = defaultdict(list)
    clean_adopted_by_bid: dict[str, list[dict[str, Any]]] = defaultdict(list)
    clean_protected_removed_by_bid: dict[str, list[dict[str, Any]]] = defaultdict(list)
    vlm_by_qi: dict[int, tuple[dict[str, Any], str]] = {}
    vlm_by_number: dict[str, tuple[dict[str, Any], str]] = {}
    clean_errors: list[str] = []
    clean_called = 0
    clean_removed_total = 0
    clean_adopted_total = 0

    for rec, rel in vlm_records:
        try:
            qi = int(rec.get("id"))
        except Exception:
            qi = 0
        number = str(rec.get("number") or qi_to_number.get(qi, qi))
        case_id = rec.get("case_id")
        called = bool(rec.get("called", True))
        vis_ids = [str(x) for x in (rec.get("vis_ids") or [])]
        adjacent = {str(x) for x in (rec.get("adjacent_ext_ids") or [])}
        if qi:
            vlm_by_qi.setdefault(qi, (rec, rel))
        vlm_by_number.setdefault(number, (rec, rel))
        if called:
            clean_called += 1
            clean_removed_total += len(rec.get("removed") or [])
            clean_adopted_total += len(rec.get("adopted") or [])
        if rec.get("error"):
            clean_errors.append(f"{case_id}: {rec.get('error')}")
        for bid in vis_ids:
            clean_views_by_bid[bid].append({
                "qi": qi,
                "number": number,
                "case_id": case_id,
                "called": called,
                "adjacent_ext": bid in adjacent,
            })
        for bid in rec.get("removed") or []:
            clean_removed_by_bid[str(bid)].append({"qi": qi, "number": number, "case_id": case_id})
        for bid in rec.get("adopted") or []:
            clean_adopted_by_bid[str(bid)].append({"qi": qi, "number": number, "case_id": case_id})
        for bid in rec.get("protected_removed") or []:
            clean_protected_removed_by_bid[str(bid)].append({"qi": qi, "number": number, "case_id": case_id})

    # final block ownership from delivered questions
    final_questions_by_bid: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for q in c_questions:
        try:
            qi = int(q.get("id"))
        except Exception:
            continue
        number = str(q.get("number") or qi)
        for bid in q.get("final_block_ids") or []:
            final_questions_by_bid[str(bid)].append({"qi": qi, "number": number})

    def _numbers_for_qis(qis: list[Any]) -> list[str]:
        out: list[str] = []
        for v in qis or []:
            try:
                out.append(qi_to_number.get(int(v), str(v)))
            except Exception:
                out.append(str(v))
        return out

    def _block_brief(bid: str) -> dict[str, Any] | None:
        b = blocks_by_id.get(str(bid))
        if not b:
            return None
        x0, y0, x1, y1 = [int(round(float(b.get(k) or 0))) for k in ("x0", "y0", "x1", "y1")]
        w, h = max(0, x1 - x0), max(0, y1 - y0)
        kind = str(b.get("kind") or "")
        return {
            "id": str(bid),
            "page": int(b.get("page") or 1),
            "kind": kind,
            "source": "ocr_text_line" if kind == "text" else "residual_ink_figure",
            "source_label": "qwen3.5-ocr 文字行" if kind == "text" else "残余墨迹连通域规则块",
            "text": str(b.get("text") or ""),
            "bbox": [x0, y0, x1, y1],
            "size": [w, h],
            "ink": b.get("ink"),
        }

    # ---------- block journey ----------
    blocks_trace: dict[str, dict[str, Any]] = {}
    for bid in sorted(blocks_by_id.keys(), key=_bid_key):
        b = blocks_by_id[bid]
        brief = _block_brief(bid) or {}
        gw = group_owner_by_bid.get(bid)
        if gw:
            g_status, g_owner_qi, g_owner_number = "assigned", gw["qi"], gw["number"]
        elif bid in ignored_set:
            g_status, g_owner_qi, g_owner_number = "ignored", None, None
        elif bid in missing_set:
            g_status, g_owner_qi, g_owner_number = "missing", None, None
        else:
            g_status, g_owner_qi, g_owner_number = "unmentioned", None, None

        o = own_blocks.get(bid) or {}
        own_info = {
            "group_owner_qi": o.get("group_owner_qi"),
            "group_owner_number": o.get("group_owner_number"),
            "removed_by_qi": o.get("removed_by_qi") or [],
            "removed_by_numbers": _numbers_for_qis(o.get("removed_by_qi") or []),
            "adopted_by_qi": o.get("adopted_by_qi") or [],
            "adopted_by_numbers": _numbers_for_qis(o.get("adopted_by_qi") or []),
            "retainers_qi": o.get("retainers_qi") or [],
            "retainers_numbers": o.get("retainers_numbers") or _numbers_for_qis(o.get("retainers_qi") or []),
            "final_owner_qi": o.get("final_owner_qi"),
            "final_owner_number": o.get("final_owner_number"),
            "reason": o.get("reason"),
            "option_rule_tag": o.get("option_rule_tag"),
        }
        final_in = final_questions_by_bid.get(bid, [])
        erased_in: list[dict[str, Any]] = []
        for deliv in questions_delivery.values():
            entries = deliv if isinstance(deliv, list) else [deliv]
            for ent in entries:
                if not isinstance(ent, dict):
                    continue
                erased = ent.get("erased_in_delivery") or {}
                if isinstance(erased, dict) and bid in erased:
                    erased_in.append({"qi": ent.get("qi"), "number": qi_to_number.get(int(ent.get("qi") or 0), str(ent.get("qi"))), "detail": erased.get(bid)})

        blocks_trace[bid] = {
            **brief,
            "grouping": {
                "status": g_status,
                "owner_qi": g_owner_qi,
                "owner_number": g_owner_number,
                "ignored": bid in ignored_set,
                "missing": bid in missing_set,
            },
            "clean": {
                "view_questions": clean_views_by_bid.get(bid, []),
                "removed_by": clean_removed_by_bid.get(bid, []),
                "adopted_by": clean_adopted_by_bid.get(bid, []),
                "protected_removed_by": clean_protected_removed_by_bid.get(bid, []),
            },
            "ownership": own_info,
            "delivery": {
                "in_final_questions": final_in,
                "erased_in_delivery": erased_in,
            },
            "final_status": (
                f"Q{o.get('final_owner_number')}"
                if o.get("final_owner_number") is not None
                else (f"Q{final_in[0]['number']}" if final_in else "未归属")
            ),
        }

    # ---------- question trace ----------
    def _delivery_for(qi: int, number: str) -> dict[str, Any] | None:
        for key in (str(qi), number):
            if key in questions_delivery:
                raw = questions_delivery[key]
                entries = raw if isinstance(raw, list) else [raw]
                for ent in entries:
                    if isinstance(ent, dict) and (ent.get("qi") is None or int(ent.get("qi") or -1) == qi):
                        return ent
                if entries and isinstance(entries[0], dict):
                    return entries[0]
        for raw in questions_delivery.values():
            entries = raw if isinstance(raw, list) else [raw]
            for ent in entries:
                if isinstance(ent, dict) and int(ent.get("qi") or -1) == qi:
                    return ent
        return None

    questions_trace: list[dict[str, Any]] = []
    for q in c_questions:
        try:
            qi = int(q.get("id"))
        except Exception:
            continue
        number = str(q.get("number") or qi)
        gq = next((x for x in g_questions if int(x.get("idx") or -1) == qi), None)
        if gq is None:
            gq = next((x for x in g_questions if str(x.get("number")) == number), None)
        group_bids = [str(x) for x in (gq or {}).get("block_ids", [])]

        rec_pair = vlm_by_qi.get(qi) or vlm_by_number.get(number)
        rec, rec_rel = rec_pair if rec_pair else ({}, None)
        clean_info: dict[str, Any] = {}
        if rec:
            clean_img_rel = rec.get("clean_view_image")
            rule_img_rel = rec.get("rule_image")
            clean_info = {
                "case_id": rec.get("case_id"),
                "called": rec.get("called"),
                "vis_ids": rec.get("vis_ids") or [],
                "adjacent_ext_ids": rec.get("adjacent_ext_ids") or [],
                "extras": rec.get("extras") or [],
                "extras_surviving": rec.get("extras_surviving") or [],
                "removed": rec.get("removed") or [],
                "adopted": rec.get("adopted") or [],
                "adopt_ignored": rec.get("adopt_ignored") or [],
                "protected_removed": rec.get("protected_removed") or [],
                "error": rec.get("error"),
                "artifact": _artifact(run_id, work, rec_rel, "清洗 VLM 原始记录"),
                "clean_view_url": _file_url(work / "clean" / clean_img_rel) if clean_img_rel and (work / "clean" / clean_img_rel).is_file() else None,
                "rule_image_url": _file_url(work / "clean" / rule_img_rel) if rule_img_rel and (work / "clean" / rule_img_rel).is_file() else None,
            }
        deliv = _delivery_for(qi, number) or {}
        fragments = q.get("fragments") or []
        crop_url = None
        for suffix in (".png", ".jpg", ".jpeg", ".webp"):
            cp = run_dir / "crops" / f"q_{qi:03d}{suffix}"
            if cp.is_file():
                crop_url = _file_url(cp)
                break
        if not crop_url and q.get("full_image"):
            fp = work / "clean" / q["full_image"]
            if fp.is_file():
                crop_url = _file_url(fp)

        # Blocks relevant to this question: grouping + clean view + final + clean removed.
        related_ids: list[str] = []
        seen: set[str] = set()
        for bid in list(group_bids) + list(clean_info.get("vis_ids") or []) + list(q.get("final_block_ids") or []) + list(q.get("clean_vlm_removed") or []):
            s = str(bid)
            if s and s not in seen:
                seen.add(s)
                related_ids.append(s)
        related_ids.sort(key=_bid_key)

        questions_trace.append({
            "qi": qi,
            "number": number,
            "page": (fragments[0].get("page") if fragments else None),
            "grouping_block_ids": group_bids,
            "clean": clean_info,
            "delivery": {
                "initial_bbox_union": deliv.get("initial_bbox_union"),
                "final_bboxes": deliv.get("final_bboxes") or [],
                "final_block_ids": deliv.get("final_block_ids") or q.get("final_block_ids") or [],
                "support_block_ids": deliv.get("support_block_ids") or [],
                "clean_vlm_removed": deliv.get("clean_vlm_removed") or q.get("clean_vlm_removed") or [],
                "erased_in_delivery": deliv.get("erased_in_delivery") or {},
                "fallback_empty": deliv.get("fallback_empty"),
            },
            "final": {
                "fragments": fragments,
                "fragments_count": len(fragments),
                "final_block_ids": q.get("final_block_ids") or [],
                "clean_vlm_removed": q.get("clean_vlm_removed") or [],
                "full_image": q.get("full_image"),
                "rule_image": q.get("rule_image"),
                "vlm_clean_called": q.get("vlm_clean_called"),
                "crop_url": crop_url,
            },
            "related_block_ids": related_ids,
        })

    # ---------- pages ----------
    pages: list[dict[str, Any]] = []
    input_dir = work / "input"
    if input_dir.is_dir():
        for p in sorted(input_dir.glob("page*.*")):
            m = re.search(r"(\d+)", p.stem)
            page_no = int(m.group(1)) if m else len(pages) + 1
            size = _page_size(p)
            pages.append({
                "page": page_no,
                "url": _file_url(p),
                "width": size[0] if size else None,
                "height": size[1] if size else None,
            })

    # ---------- stages ----------
    ocr_summary = _load_json(work / "ocr_qwen35/summary.json", {}) or {}
    ocr_rows = ocr_summary.get("rows") or []
    ocr_lines = sum(int(r.get("lines") or 0) for r in ocr_rows)
    ocr_artifacts = []
    for rel in ["ocr_qwen35/summary.json"] + sorted(
        [p.relative_to(work).as_posix() for p in (work / "ocr_qwen35").glob("t1_p*_loc.json")]
    ):
        art = _artifact(run_id, work, rel)
        if art:
            ocr_artifacts.append(art)

    text_blocks = [b for b in blocks if str(b.get("kind")) == "text"]
    figure_blocks = [b for b in blocks if str(b.get("kind")) == "figure"]
    cand_artifacts = [
        a for a in [
            _artifact(run_id, work, "candidates/t1/blocks.json", "候选块 blocks.json"),
            _artifact(run_id, work, "candidates/t1/blocks_raw.json", "候选块 blocks_raw.json"),
        ] + [
            _artifact(run_id, work, f"candidates/t1/{p.name}", f"候选块标注图 {p.name}")
            for p in sorted((work / "candidates/t1").glob("page*_annot.jpg"))
        ] if a
    ]

    attempts = g_task.get("attempts") or []
    raw_group_files = sorted((work / "group_think/raw").glob("*.json")) if (work / "group_think/raw").is_dir() else []
    prompt_meta: dict[str, Any] = {}
    raw_group_artifacts = []
    for rf in raw_group_files:
        rel = rf.relative_to(work).as_posix()
        art = _artifact(run_id, work, rel, f"分组原始尝试 {rf.name}")
        if art:
            raw_group_artifacts.append(art)
        if not prompt_meta:
            raw0 = _load_json(rf, {}) or {}
            ptext = str(raw0.get("prompt") or "")
            if ptext:
                prompt_meta = {
                    "sha256": hashlib.sha256(ptext.encode("utf-8")).hexdigest(),
                    "chars": len(ptext),
                    "has_option_prior": "选项格式先验" in ptext,
                    "raw_file": rel,
                }
    group_artifacts = [
        a for a in [
            _artifact(run_id, work, "group_think/predictions.json", "分组 predictions.json"),
            _artifact(run_id, work, "group_think/timing.json", "分组 timing.json"),
            _artifact(run_id, work, "group_think/freeze.json", "分组 freeze.json"),
        ] + raw_group_artifacts if a
    ]

    arbiter_results = list((work / "clean/arbiter").glob("group_*/result.json")) if (work / "clean/arbiter").is_dir() else []
    clean_artifacts = [
        a for a in [
            _artifact(run_id, work, "clean/predictions.json", "最终 clean predictions.json"),
        ] if a
    ]
    ownership_artifacts = [
        a for a in [
            _artifact(run_id, work, "clean/ownership_trace.json", "归属账本 ownership_trace.json"),
        ] if a
    ]
    dup_artifacts = [
        a for a in [
            _artifact(run_id, work, "clean/dup_check/audit_only.json", "跨题重复墨迹审计 audit_only.json"),
        ] if a
    ]

    # suspicious signals (generic heuristics, read-only hints)
    suspect_option_labels: list[dict[str, Any]] = []
    suspect_figures: list[dict[str, Any]] = []
    for bid in g_ignored:
        b = blocks_by_id.get(bid)
        if not b:
            continue
        if str(b.get("kind")) == "text" and _OPTION_LABEL_RE.match(str(b.get("text") or "").strip()):
            suspect_option_labels.append({"id": bid, "text": str(b.get("text") or "").strip()})
        if str(b.get("kind")) == "figure":
            w = float(b.get("x1") or 0) - float(b.get("x0") or 0)
            h = float(b.get("y1") or 0) - float(b.get("y0") or 0)
            if w >= 60 and h >= 60:
                suspect_figures.append({
                    "id": bid,
                    "size": [int(round(w)), int(round(h))],
                    "bbox": [b.get("x0"), b.get("y0"), b.get("x1"), b.get("y1")],
                })
    signals: list[dict[str, Any]] = []
    if suspect_option_labels:
        desc = "、".join(f"{x['id']} {x['text']}" for x in suspect_option_labels[:6])
        signals.append({
            "level": "warn",
            "stage": "grouping",
            "message": f"ignored_blocks 中含括号选项标签：{desc}",
            "blocks": [x["id"] for x in suspect_option_labels],
        })
    if suspect_figures:
        desc = "、".join(f"{x['id']} ({x['size'][0]}×{x['size'][1]})" for x in suspect_figures[:6])
        signals.append({
            "level": "warn",
            "stage": "grouping",
            "message": f"ignored_blocks 中含非小块图示：{desc}",
            "blocks": [x["id"] for x in suspect_figures],
        })
    if g_missing:
        signals.append({
            "level": "warn",
            "stage": "grouping",
            "message": f"分组结果存在 missing_blocks（{len(g_missing)} 块）：{'、'.join(g_missing[:8])}",
            "blocks": g_missing,
        })
    if clean_errors:
        signals.append({
            "level": "error",
            "stage": "clean",
            "message": f"清洗阶段有 {len(clean_errors)} 个错误：{'; '.join(clean_errors[:3])}",
        })
    if int(own_summary.get("final_unassigned_blocks") or 0) > 0:
        unassigned_ids = [bid for bid, bt in blocks_trace.items() if bt["ownership"].get("final_owner_qi") is None]
        signals.append({
            "level": "info",
            "stage": "ownership",
            "message": f"最终有 {int(own_summary.get('final_unassigned_blocks') or 0)} 个候选块未归属（见「未归属 / ignored 块」）",
            "blocks": unassigned_ids,
        })

    stages = [
        {
            "id": "ocr",
            "label": "1. OCR 行识别（qwen3.5-ocr）",
            "status": "ok" if ocr_rows else "warn",
            "summary": (
                f"{len(ocr_rows)} 页 · {ocr_lines} 行"
                + (f" · 缓存模式 {', '.join(f'p{k}:{v}' for k, v in (ocr_summary.get('cache_modes') or {}).items())}" if ocr_summary.get("cache_modes") else "")
                if ocr_rows else "未找到 OCR 摘要"
            ),
            "metrics": {"pages": len(ocr_rows), "lines": ocr_lines, "cache_modes": ocr_summary.get("cache_modes") or {}},
            "artifacts": ocr_artifacts,
        },
        {
            "id": "candidates",
            "label": "2. 候选块生成（OCR 文字行 + 残余墨迹连通域 figure）",
            "status": "ok" if blocks else "warn",
            "summary": (
                f"{len(blocks)} 块（text {len(text_blocks)} / figure {len(figure_blocks)}）"
                f" · 原始 {len(raw_blocks)} · 伪图示过滤 {len(filtered_out_ids)}"
            ),
            "metrics": {
                "blocks": len(blocks),
                "text_blocks": len(text_blocks),
                "figure_blocks": len(figure_blocks),
                "raw_blocks": len(raw_blocks),
                "filtered_pseudo_figures": len(filtered_out_ids),
                "filtered_ids": filtered_out_ids,
            },
            "artifacts": cand_artifacts,
        },
        {
            "id": "grouping",
            "label": "3. 语义分组（deepseek-flash）",
            "status": "ok" if not g_missing and not g_task.get("error") else "warn",
            "summary": (
                f"{len(g_questions)} 题 · 调用 {len(attempts)} 次 · ignored {len(g_ignored)} · missing {len(g_missing)}"
                + (f" · 错误 {g_task.get('error')}" if g_task.get("error") else "")
            ),
            "metrics": {
                "model": group_pred.get("model") or group_pred.get("reported_models"),
                "reported_models": group_pred.get("reported_models"),
                "attempts": len(attempts),
                "ignored_blocks": g_ignored,
                "missing_blocks": g_missing,
                "validation_errors": [a.get("validation_errors") for a in attempts if a.get("validation_errors")],
                "prompt": prompt_meta,
                "thinking": (run_meta.get("config") or {}).get("deepseek_thinking") if isinstance(run_meta.get("config"), dict) else None,
            },
            "artifacts": group_artifacts,
        },
        {
            "id": "clean",
            "label": "4. 逐题 VLM 清洗（deepseek-flash）",
            "status": "ok" if not clean_errors else "error",
            "summary": (
                f"{clean_called} 题调用 · removed {clean_removed_total} 块 · adopted {clean_adopted_total} 块"
                + (f" · errors {len(clean_errors)}" if clean_errors else "")
            ),
            "metrics": {
                "called_questions": clean_called,
                "removed_blocks": clean_removed_total,
                "adopted_blocks": clean_adopted_total,
                "errors": clean_errors,
                "arbiter_groups": len(arbiter_results),
                "reliability": clean_reliability,
            },
            "artifacts": clean_artifacts,
        },
        {
            "id": "ownership",
            "label": "5. 唯一归属解析（ownership ledger）",
            "status": "ok" if not (own_summary.get("failed_groups") or own_summary.get("conflict_blocks")) else "warn",
            "summary": (
                f"最终归属 {own_summary.get('final_assigned_blocks', '?')} 块 · "
                f"未归属 {own_summary.get('final_unassigned_blocks', '?')} 块 · "
                f"冲突 {own_summary.get('conflict_blocks', 0)} · "
                f"选项行规则命中 {sum(int(option_row_stats.get(k) or 0) for k in ('rule_a_excluded_qi_hits', 'rule_b_coherence_hits', 'rule_c_unclaimed_assigned_hits'))}"
            ),
            "metrics": {"summary": own_summary, "option_row_rule_stats": option_row_stats},
            "artifacts": ownership_artifacts,
        },
        {
            "id": "delivery",
            "label": "6. 最终交付（片段 / 裁图）",
            "status": "ok" if c_questions else "fail",
            "summary": (
                f"{len(c_questions)} 题 · "
                f"{sum(len(q.get('fragments') or []) for q in c_questions)} 个片段"
            ),
            "metrics": {
                "questions": len(c_questions),
                "fragments": sum(len(q.get("fragments") or []) for q in c_questions),
                "dup_check": run_meta.get("dup_check"),
            },
            "artifacts": dup_artifacts + ownership_artifacts + clean_artifacts,
        },
    ]

    # ---------- visual state graph metadata (per page) ----------
    surface_map = {
        "input": "原始输入页",
        "ocr": "原始 OCR 行框",
        "candidates": "候选块（text + 残余墨迹 figure）",
        "grouping": "分组结果（按题着色，ignored 标红）",
        "ownership": "清洗 + 唯一归属（未归属标红）",
        "delivery": "最终交付片段",
    }
    final_owner_fallback: dict[str, str] = {}
    for q in c_questions:
        number = str(q.get("number") or q.get("id"))
        for bid in q.get("final_block_ids") or []:
            final_owner_fallback[str(bid)] = number
    state_pages: list[dict[str, Any]] = []
    for p in pages:
        pno = int(p.get("page") or 1)
        page_blocks = [b for b in blocks if int(b.get("page") or 1) == pno]
        page_text_n = sum(1 for b in page_blocks if str(b.get("kind")) == "text")
        page_fig_n = sum(1 for b in page_blocks if str(b.get("kind")) == "figure")
        page_ignored = [bid for bid in g_ignored if blocks_by_id.get(bid) and int(blocks_by_id[bid].get("page") or 1) == pno]
        page_ignored.sort(key=_bid_key)
        page_assigned = 0
        page_unassigned: list[str] = []
        for b in page_blocks:
            bid = str(b.get("id"))
            o = own_blocks.get(bid) or {}
            owner_no = o.get("final_owner_number")
            if owner_no is None:
                owner_no = final_owner_fallback.get(bid)
            if owner_no is not None and str(owner_no) != "":
                page_assigned += 1
            else:
                page_unassigned.append(bid)
        page_unassigned.sort(key=_bid_key)
        ocr_lines_on_page = len((_load_json(work / f"ocr_qwen35/t1_p{pno}_loc.json", {}) or {}).get("lines") or [])
        page_frag_q: set[str] = set()
        page_frag_n = 0
        for q in c_questions:
            for frag in q.get("fragments") or []:
                if isinstance(frag, dict) and int(frag.get("page") or 1) == pno:
                    page_frag_n += 1
                    page_frag_q.add(str(q.get("number") or q.get("id")))
        page_surface_states = [
            {
                "id": "input",
                "index": 1,
                "label": "输入原页",
                "subtitle": "原始输入（未处理 · 无标注）",
                "summary": f"{p.get('width') or '?'}×{p.get('height') or '?'} 原图，无任何标注",
                "badge": "原图",
                "tone": "ok",
                "image_url": p.get("url"),
            },
            {
                "id": "ocr",
                "index": 2,
                "label": "OCR 原始行",
                "subtitle": "qwen3.5-ocr 原始输出（未后处理）",
                "summary": f"{ocr_lines_on_page} 行原始 OCR 行框（L1…L{ocr_lines_on_page}）",
                "badge": f"{ocr_lines_on_page} 行",
                "tone": "ok" if ocr_lines_on_page else "warn",
                "image_url": f"/api/runs/{run_id}/trace/state?page={pno}&stage=ocr",
            },
            {
                "id": "candidates",
                "index": 3,
                "label": "候选块",
                "subtitle": "模型实际输入：candidates/t1/pageN_annot.jpg（原页 + 候选框 + B 编号）",
                "summary": f"{len(page_blocks)} 块（text {page_text_n} / figure {page_fig_n}）",
                "badge": f"{len(page_blocks)} 块",
                "tone": "ok" if page_blocks else "warn",
                "image_url": f"/api/runs/{run_id}/trace/state?page={pno}&stage=candidates&src=model_input",
            },
            {
                "id": "grouping",
                "index": 4,
                "label": "VLM 语义分组",
                "subtitle": "deepseek-flash：块按题目分组，未归属写入 ignored_blocks",
                "summary": (
                    f"{len(g_questions)} 题 · ignored {len(page_ignored)} 块"
                    + (f"：{' '.join(page_ignored[:14])}" + (" …" if len(page_ignored) > 14 else "") if page_ignored else "")
                ),
                "badge": f"ignored {len(page_ignored)}" if page_ignored else f"{len(g_questions)} 题",
                "tone": "warn" if page_ignored or g_missing else "ok",
                "image_url": f"/api/runs/{run_id}/trace/state?page={pno}&stage=grouping",
            },
            {
                "id": "ownership",
                "index": 5,
                "label": "清洗 + 归属",
                "subtitle": "逐题 VLM 清洗 → 唯一归属解析（ownership ledger）",
                "summary": (
                    f"清洗 removed {clean_removed_total} / adopted {clean_adopted_total}（全卷） · "
                    f"本页归属 {page_assigned}/{len(page_blocks)} 块 · 未归属 {len(page_unassigned)} 块"
                    + (f"：{' '.join(page_unassigned[:14])}" + (" …" if len(page_unassigned) > 14 else "") if page_unassigned else "")
                ),
                "badge": f"未归属 {len(page_unassigned)}" if page_unassigned else "已归属",
                "tone": "warn" if page_unassigned else "ok",
                "image_url": f"/api/runs/{run_id}/trace/state?page={pno}&stage=ownership",
            },
            {
                "id": "delivery",
                "index": 6,
                "label": "最终切题结果",
                "subtitle": "交付片段框（clean/predictions.json）",
                "summary": f"{len(page_frag_q)} 题 · {page_frag_n} 个片段（第 {pno} 页）；各题裁图见下方",
                "badge": f"{page_frag_n} 片段",
                "tone": "ok" if page_frag_n else "fail",
                "image_url": f"/api/runs/{run_id}/trace/state?page={pno}&stage=delivery",
            },
        ]
        state_pages.append({
            "page": pno,
            "width": p.get("width"),
            "height": p.get("height"),
            "states": page_surface_states,
        })
    crops = []
    for qt in sorted(questions_trace, key=lambda x: (int(x.get("qi") or 0), str(x.get("number") or ""))):
        url = (qt.get("final") or {}).get("crop_url")
        if url:
            crops.append({
                "qi": qt.get("qi"),
                "number": qt.get("number"),
                "url": url,
                "fragments": (qt.get("final") or {}).get("fragments") or [],
            })
    state_graph = {
        "stage_ids": list(surface_map.keys()),
        "stages": [{"id": k, "label": v} for k, v in surface_map.items()],
        "pages": state_pages,
        "crops": crops,
    }

    # blocks that are ignored or unassigned, for quick digging
    ignored_blocks: list[dict[str, Any]] = []
    for bid in g_ignored:
        bt = blocks_trace.get(bid)
        if bt:
            ignored_blocks.append({
                "id": bid,
                "page": bt.get("page"),
                "kind": bt.get("kind"),
                "text": bt.get("text"),
                "bbox": bt.get("bbox"),
                "size": bt.get("size"),
                "source": bt.get("source"),
                "clean_views": bt["clean"].get("view_questions") or [],
                "removed_by": bt["clean"].get("removed_by") or [],
                "final_status": bt.get("final_status"),
                "reason": bt["ownership"].get("reason"),
            })
    unassigned_blocks: list[dict[str, Any]] = []
    for bid, bt in sorted(blocks_trace.items(), key=lambda kv: _bid_key(kv[0])):
        if bt["ownership"].get("final_owner_qi") is None:
            unassigned_blocks.append({
                "id": bid,
                "page": bt.get("page"),
                "kind": bt.get("kind"),
                "text": bt.get("text"),
                "bbox": bt.get("bbox"),
                "size": bt.get("size"),
                "source": bt.get("source"),
                "grouping": bt.get("grouping"),
                "clean_views": bt["clean"].get("view_questions") or [],
                "removed_by": bt["clean"].get("removed_by") or [],
                "reason": bt["ownership"].get("reason"),
            })

    return {
        "available": True,
        "schema_version": SCHEMA_VERSION,
        "run": {
            "id": run_id,
            "task_id": row.get("task_id"),
            "task_name": row.get("task_name"),
            "strategy": strategy,
            "strategy_label": row.get("strategy_label"),
            "status": row.get("status"),
            "started_at": row.get("started_at"),
            "finished_at": row.get("finished_at"),
            "duration_ms": row.get("duration_ms"),
            "question_count": row.get("question_count"),
            "grouping_prompt": prompt_meta,
        },
        "stages": stages,
        "signals": signals,
        "state_graph": state_graph,
        "pages": pages,
        "questions": questions_trace,
        "blocks": blocks_trace,
        "ignored_blocks": ignored_blocks,
        "unassigned_blocks": unassigned_blocks,
    }


if __name__ == "__main__":  # pragma: no cover - manual debugging helper
    import sys

    rid = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    print(json.dumps(build_run_trace(rid), ensure_ascii=False, indent=2)[:4000])