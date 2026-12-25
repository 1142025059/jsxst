"""A1-11: OCR/image candidate blocks + VLM semantic grouping (no VLM coordinates).

VLM receives annotated page images (block IDs) and block list; returns
  {"questions":[{"number":"1","block_ids":["B.."]}], "ignored_blocks":[..]}
Program deterministically builds fragments from block bboxes (group by page/column),
pads, crops and saves predictions compatible with A1-03 scoring.
Validation set only: 3 Task / 4 pages / 35 questions / 37 reference fragments.
"""
import argparse
import base64
import copy
import hashlib
import http.client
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
DATA = PROJ / "data/A1-36"
INPUT = DATA / "input"
CANDS = DATA / "candidates"
PROMPT_FILE = HERE / "frozen/prompt_v3_2.txt"
SCHEMA_FILE = HERE / "frozen/schema.json"
OUT_DIR = DATA / "group_prompt_v3_2"
HOST = "api.deepseek.com"
PATH = "/chat/completions"
MODEL = "deepseek-flash"
PARAMS = {"thinking": {"type": "disabled"}}
TEMPERATURE = 0
MAX_TOKENS = 65536
MAX_ATTEMPTS = 2
TASKS = {int(k): v for k, v in json.loads((PROJ / "data/A1-36/tasks.json").read_text(encoding="utf8")).items()}
PAD = (4, 3, 5, 4)
# Service workflow enables this: retry grouping only when a *substantial* block
# (real text line or large figure) is omitted from every question/ignored list.
# Small residual fragments are recovered deterministically later, avoiding an
# extra paid call for every tiny brace/superscript omission.
SIGNIFICANT_MISSING_RETRY = False


def sha256_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def save_new(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def table_text(blocks):
    lines = []
    for b in blocks:
        txt = re.sub(r"\s+", " ", b["text"]).strip()
        if len(txt) > 90:
            txt = txt[:88] + "…"
        kind = "图(请查看图中内容)" if b["kind"] == "figure" else "文"
        lines.append(f"{b['id']} | p{b['page']} c{b['column']} | {kind} | [{b['x0']},{b['y0']},{b['x1']},{b['y1']}] | {txt}")
    return "\n".join(lines)


def build_prompt(ti, blocks, images):
    schema_text = json.dumps(json.loads(SCHEMA_FILE.read_text(encoding="utf8")), ensure_ascii=False, separators=(",", ":"))
    text = PROMPT_FILE.read_text(encoding="utf8")
    return (text.replace("{{N}}", str(len(images)))
                .replace("{{SCHEMA}}", schema_text)
                .replace("{{TABLE}}", table_text(blocks)))


def call_api(prompt, annotated_paths, key, params=None, response_format=None, max_tokens=None, temperature=None):
    content = [dict(type="text", text=prompt)]
    for p in annotated_paths:
        url = "data:image/jpeg;base64," + base64.b64encode(Path(p).read_bytes()).decode("ascii")
        content.append(dict(type="image_url", image_url=dict(url=url)))
    body = dict(model=MODEL, messages=[dict(role="user", content=content)],
                temperature=TEMPERATURE if temperature is None else temperature,
                max_tokens=MAX_TOKENS if max_tokens is None else max_tokens, stream=False,
                **(PARAMS if params is None else params))
    body["response_format"] = response_format if response_format is not None else {"type": "json_object"}
    meta = json.loads(json.dumps(body))
    for part in meta["messages"][0]["content"]:
        if part.get("type") == "image_url":
            part["image_url"]["url"] = "<image-base64-omitted>"
    result = dict(request_meta=dict(model=MODEL, host=HOST, path=PATH, body=meta))
    conn = http.client.HTTPSConnection(HOST, timeout=180)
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
            result["content"] = choice["message"]["content"]
            return result, choice["message"]["content"]
        except (KeyError, IndexError, TypeError):
            result["error"] = "unexpected_response_shape"
            return result, None
    except Exception as e:
        result["seconds"] = round(time.perf_counter() - t0, 3)
        result["error"] = type(e).__name__
        return result, None
    finally:
        conn.close()


def parse_grouping(content_text, block_ids):
    if not isinstance(content_text, str) or not content_text.strip():
        return None, ["empty content"], None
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
        return None, [f"JSON parse error: {str(e)[:120]}"], None
    if not isinstance(obj, dict) or "questions" not in obj or not set(obj).issubset({"questions", "ignored_blocks"}):
        return None, ["top-level must have questions (and optional ignored_blocks) only"], None
    qs = obj["questions"]
    ign = obj.get("ignored_blocks", [])
    if not isinstance(qs, list) or len(qs) == 0:
        return None, ["questions must be non-empty array"], None
    if not isinstance(ign, list):
        return None, ["ignored_blocks must be array"], None
    errors, seen = [], {}
    parsed = []
    for i, q in enumerate(qs):
        if not isinstance(q, dict) or set(q.keys()) != {"number", "block_ids"}:
            errors.append(f"q{i+1}: keys must be exactly number,block_ids")
            continue
        num = q["number"]
        if not isinstance(num, str) or not re.fullmatch(r"[0-9]{1,2}", num):
            errors.append(f"q{i+1}: number must be 1-2 digit string")
            continue
        ids = q["block_ids"]
        if not isinstance(ids, list) or len(ids) == 0 or not all(isinstance(x, str) for x in ids):
            errors.append(f"q{i+1}: block_ids must be non-empty string array")
            continue
        bad = [x for x in ids if x not in block_ids]
        if bad:
            errors.append(f"q{i+1}: unknown block ids {bad[:5]}")
            continue
        for x in ids:
            if x in seen:
                errors.append(f"duplicate block id {x} (q{seen[x]} and q{i+1})")
            seen[x] = i + 1
        parsed.append(dict(number=num, block_ids=ids, idx=i + 1))
    for x in ign:
        if not isinstance(x, str) or x not in block_ids:
            errors.append(f"unknown ignored block id {x}")
            continue
        if x in seen:
            errors.append(f"duplicate block id {x} (q{seen[x]} and ignored)")
        seen[x] = "ignored"
    if errors:
        return None, errors[:12], None
    missing = [x for x in block_ids if x not in seen]
    return dict(questions=parsed, ignored_blocks=list(ign), missing_blocks=missing), [], missing


def _font_by_page(blocks):
    """Fallback median text-line height for significance checks (no image I/O)."""
    hs = {}
    for b in blocks:
        if b.get("kind") != "text":
            continue
        h = float(b.get("y1", 0)) - float(b.get("y0", 0))
        if h > 0:
            hs.setdefault(b.get("page"), []).append(h)
    out = {}
    for page, vals in hs.items():
        vals.sort()
        out[page] = vals[len(vals) // 2]
    return out


def _is_significant_missing(block, font):
    """A missing candidate is worth a grouping retry only if it carries content.

    Pure answer brackets like ``( )`` and tiny residual figure pieces can be
    recovered deterministically (envelope rescue) or are harmless at业务口径; a
    real text line or a large diagram/figure missing from every question is a
    likely recall defect.
    """
    if not isinstance(block, dict):
        return False
    if block.get("kind") == "text":
        txt = re.sub(r"[\s()（）\[\]【】.。,，、:：;；?？!！\-—_]+", "", str(block.get("text") or ""))
        return len(txt) >= 2
    w = float(block.get("x1", 0)) - float(block.get("x0", 0))
    h = float(block.get("y1", 0)) - float(block.get("y0", 0))
    return bool(font) and (w > 10.0 * font or h > 3.0 * font)


_OPT_BLANK_RE = re.compile(r"[（(]\s*[）)]")
_OPT_LABEL_RE = re.compile(r"[（(]\s*([ABCD])\s*[）)]")


def _option_label(block):
    m = _OPT_LABEL_RE.search(str(block.get("text") or ""))
    return m.group(1) if m else None


def repair_grouping(grouping, blocks):
    """Deterministically repair common no-thinking grouping slips.

    1) Stem has an answer blank `( )` but no A-D options: recover one complete
       ignored/unowned A-D option group on the same page (cross-column options),
       including tiny figure fragments inside the option band.
    2) A tiny figure block assigned to the previous question but sitting below
       its option row and inside the next question's first text line is moved to
       the next question (e.g. a superscript exponent clipped at the boundary).
    """
    if not grouping:
        return grouping, []
    fixed = copy.deepcopy(grouping)
    by_id = {b["id"]: b for b in blocks}
    questions = fixed.get("questions") or []
    ignored = list(fixed.get("ignored_blocks") or [])
    repairs = []
    owned = {bid for q in questions for bid in q.get("block_ids", [])}

    # ---- 1) recover ignored/unowned cross-column A-D options ----
    targets_by_page = {}
    for q in questions:
        qbs = [by_id[bid] for bid in q.get("block_ids", []) if bid in by_id]
        txt = " ".join(str(b.get("text") or "") for b in qbs)
        if not _OPT_BLANK_RE.search(txt):
            continue
        if any(_option_label(b) == "A" for b in qbs):
            continue
        pages = [int(b["page"]) for b in qbs if b.get("page") is not None]
        if pages:
            targets_by_page.setdefault(max(pages), []).append(q)

    pool = [b for b in blocks if b["id"] in ignored or b["id"] not in owned]
    groups_by_page = {}
    for pg in sorted({int(b["page"]) for b in pool if b.get("page") is not None}):
        ps = [b for b in pool if int(b.get("page") or 0) == pg]
        seen_groups = set()
        for a in [b for b in ps if _option_label(b) == "A"]:
            cy = (a["y0"] + a["y1"]) / 2
            chosen = [a]
            for lab in "BCD":
                cand = [b for b in ps if _option_label(b) == lab
                        and abs(((b["y0"] + b["y1"]) / 2) - cy) <= 30]
                if not cand:
                    break
                chosen.append(min(cand, key=lambda b: abs(((b["y0"] + b["y1"]) / 2) - cy)))
            if len(chosen) != 4 or {_option_label(b) for b in chosen} != {"A", "B", "C", "D"}:
                continue
            key = frozenset(b["id"] for b in chosen)
            if key in seen_groups:
                continue
            seen_groups.add(key)
            groups_by_page.setdefault(pg, []).append(chosen)

    for pg, tlist in targets_by_page.items():
        glist = groups_by_page.get(pg, [])
        # Conservative: only repair when the page has one target and one option group.
        if len(tlist) != 1 or len(glist) != 1:
            continue
        q, grp = tlist[0], glist[0]
        x0, x1 = min(b["x0"] for b in grp) - 10, max(b["x1"] for b in grp) + 10
        y0, y1 = min(b["y0"] for b in grp) - 10, max(b["y1"] for b in grp) + 12
        extras = [b for b in blocks
                  if b["id"] in ignored and int(b.get("page") or 0) == pg
                  and b.get("kind") == "figure"
                  and x0 <= b["x0"] and b["x1"] <= x1 and y0 <= b["y0"] and b["y1"] <= y1]
        ids = [b["id"] for b in grp + extras]
        for bid in ids:
            if bid in ignored:
                ignored.remove(bid)
            if bid not in q["block_ids"]:
                q["block_ids"].append(bid)
        owned.update(ids)
        repairs.append(dict(type="orphan_options", question_no=q.get("number"),
                            page=pg, block_ids=ids))

    # ---- 2) move boundary tiny figure blocks to the next question ----
    for i in range(len(questions) - 1):
        q, nq = questions[i], questions[i + 1]
        qbs = [by_id[bid] for bid in q.get("block_ids", []) if bid in by_id]
        qtexts = [b for b in qbs if b.get("kind") == "text"]
        if not qtexts or not any(_option_label(b) == "A" for b in qtexts):
            continue
        ntexts = [by_id[bid] for bid in nq.get("block_ids", [])
                  if bid in by_id and by_id[bid].get("kind") == "text"]
        if not ntexts:
            continue
        qbottom = max(b["y1"] for b in qtexts)
        ntop = min(b["y0"] for b in ntexts)
        first_line = [b for b in ntexts if b["y0"] <= ntop + 5]
        nx0 = min(b["x0"] for b in first_line)
        nx1 = max(b["x1"] for b in first_line)
        ny1 = max(b["y1"] for b in first_line)
        moved = []
        for b in qbs:
            if b.get("kind") != "figure":
                continue
            if b["x1"] - b["x0"] > 30 or b["y1"] - b["y0"] > 20:
                continue
            gap_prev = b["y0"] - qbottom
            if gap_prev < 2:
                continue
            if b["y0"] > ntop + 3 or b["y1"] > ny1:
                continue
            if b["x0"] < nx0 or b["x1"] > nx1:
                continue
            gap_next = max(0, ntop - b["y1"])
            if gap_prev <= gap_next:
                continue
            moved.append(b["id"])
        if moved:
            for bid in moved:
                if bid in q["block_ids"]:
                    q["block_ids"].remove(bid)
                if bid not in nq["block_ids"]:
                    nq["block_ids"].append(bid)
            repairs.append(dict(type="boundary_figure_to_next",
                                from_question_no=q.get("number"),
                                to_question_no=nq.get("number"),
                                block_ids=moved))

    # ---- 3) generalized boundary fragment repair (all adjacent questions) ----
    # Superscripts / formula bars often become tiny residual figure blocks that
    # sit above the next question's first text line.  The old rule above only
    # handled questions with visible A-D options; dense fill-in pages (Task18)
    # have no options, so apply the geometric rule to every adjacent pair.
    t_heights = sorted(float(b["y1"]) - float(b["y0"]) for b in blocks
                       if b.get("kind") == "text" and (float(b["y1"]) - float(b["y0"])) > 3)
    font = t_heights[len(t_heights) // 2] if t_heights else 24.0
    gap_limit = max(6.0, 0.5 * font)
    max_frag_h = max(16.0, 0.85 * font)
    ignored_set = set(ignored)
    owned_after = {bid for q in questions for bid in q.get("block_ids", [])}
    ignored_pool = [b for b in blocks if b["id"] in ignored_set and b["id"] not in owned_after]
    for i in range(len(questions) - 1):
        q, nq = questions[i], questions[i + 1]
        nq_texts = [by_id[bid] for bid in nq.get("block_ids", [])
                    if bid in by_id and by_id[bid].get("kind") == "text"]
        q_texts = [by_id[bid] for bid in q.get("block_ids", [])
                   if bid in by_id and by_id[bid].get("kind") == "text"]
        if not nq_texts or not q_texts:
            continue
        nq_pages = sorted({int(b["page"]) for b in nq_texts})
        for pg in nq_pages:
            p_ntexts = [b for b in nq_texts if int(b["page"]) == pg]
            p_qtexts = [b for b in q_texts if int(b["page"]) == pg]
            if not p_ntexts or not p_qtexts:
                continue
            ntop = min(float(b["y0"]) for b in p_ntexts)
            first_line = [b for b in p_ntexts if float(b["y0"]) <= ntop + 5]
            nx0 = min(float(b["x0"]) for b in first_line)
            nx1 = max(float(b["x1"]) for b in first_line)
            nline_w = max(1.0, nx1 - nx0)
            qbottom = max(float(b["y1"]) for b in p_qtexts)
            fig_candidates = []
            for bid in list(q.get("block_ids", [])):
                b = by_id.get(bid)
                if b is not None and b.get("kind") == "figure" and int(b.get("page") or 0) == pg:
                    fig_candidates.append((b, "from_prev"))
            for b in ignored_pool:
                if b.get("kind") == "figure" and int(b.get("page") or 0) == pg:
                    fig_candidates.append((b, "ignored"))
            moved_prev, moved_ign = [], []
            for b, origin in fig_candidates:
                bh = float(b["y1"]) - float(b["y0"])
                bw = float(b["x1"]) - float(b["x0"])
                if bh <= 0 or bh > max_frag_h or bw > max(60.0, 0.90 * nline_w):
                    continue
                cx = (float(b["x0"]) + float(b["x1"])) / 2.0
                if cx < nx0 - 2 or cx > nx1 + 2:
                    continue
                if float(b["y1"]) > ntop + 3.0 or float(b["y0"]) < qbottom - 3.0:
                    continue
                gap_next = max(0.0, ntop - float(b["y1"]))
                if gap_next > gap_limit:
                    continue
                gap_prev = max(0.0, float(b["y0"]) - qbottom)
                if gap_prev <= gap_next:
                    continue
                if origin == "ignored":
                    moved_ign.append(b["id"])
                else:
                    moved_prev.append(b["id"])
            for bid in moved_prev:
                if bid in q["block_ids"]:
                    q["block_ids"].remove(bid)
                if bid not in nq["block_ids"]:
                    nq["block_ids"].append(bid)
            for bid in moved_ign:
                if bid in ignored:
                    ignored.remove(bid)
                if bid not in nq["block_ids"]:
                    nq["block_ids"].append(bid)
            if moved_prev or moved_ign:
                repairs.append(dict(type="boundary_figure_to_next",
                                    from_question_no=q.get("number"),
                                    to_question_no=nq.get("number"),
                                    block_ids=moved_prev + moved_ign,
                                    from_ignored=moved_ign, page=pg))
                for bid in moved_ign:
                    ignored_set.discard(bid)
                ignored_pool = [b for b in ignored_pool if b["id"] not in moved_ign]
    fixed["ignored_blocks"] = ignored
    return fixed, repairs


def build_predictions(ti, images, blocks, grouping):
    by_id = {b["id"]: b for b in blocks}
    pages = [Image.open(INPUT / n).convert("RGB") for n in images]
    crops = OUT_DIR / "crops/predicted"
    crops.mkdir(parents=True, exist_ok=True)
    qs_out = []
    for qi, g in enumerate(grouping["questions"], 1):
        ids = sorted(g["block_ids"], key=lambda x: int(x[1:]))
        # split into contiguous runs of same (page,column), preserving reading order
        runs = []
        for bid in ids:
            b = by_id[bid]
            key = (b["page"], b["column"])
            if runs and runs[-1][0] == key:
                runs[-1][1].append(b)
            else:
                runs.append((key, [b]))
        frags = []
        for (page, column), bs in runs:
            W, H = pages[page - 1].size
            x0 = min(b["x0"] for b in bs) - PAD[0]
            y0 = min(b["y0"] for b in bs) - PAD[1]
            x1 = max(b["x1"] for b in bs) + PAD[2]
            y1 = max(b["y1"] for b in bs) + PAD[3]
            x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
            frags.append(dict(page=page, column=column, bbox=[int(x0), int(y0), int(x1), int(y1)]))
        q = dict(id=qi, number=g["number"], fragments=frags)
        qs_out.append(q)
    return qs_out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--live", action="store_true")
    args = ap.parse_args(argv)
    if not args.live:
        raise SystemExit("pass --live")
    if (OUT_DIR / "predictions.json").exists() or (OUT_DIR / "freeze.json").exists():
        raise FileExistsError("vlm_group first run exists")
    key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if not key:
        raise SystemExit("DEEPSEEK_API_KEY not set")
    freeze = dict(experiment="A1-36", variant="group_prompt_v3_2", created_at=datetime.now().astimezone().isoformat(timespec="seconds"),
                  model=MODEL, host=HOST, path=PATH, params=PARAMS, temperature=TEMPERATURE, max_tokens=MAX_TOKENS,
                  response_format={"type": "json_object"}, max_attempts=MAX_ATTEMPTS, pad=PAD,
                  prompt_file=str(PROMPT_FILE), prompt_sha256=sha256_file(PROMPT_FILE),
                  schema_sha256=sha256_file(SCHEMA_FILE),
                  prompt_template=PROMPT_FILE.read_text(encoding="utf8"),
                  schema=json.loads(SCHEMA_FILE.read_text(encoding="utf8")))
    save_new(OUT_DIR / "freeze.json", freeze)
    raw_dir = OUT_DIR / "raw"
    tasks_out, timing = [], []
    total_usage = {}
    calls = 0
    t_all = time.perf_counter()
    for ti, images in TASKS.items():
        blocks = json.loads((CANDS / f"t{ti}/blocks.json").read_text(encoding="utf8"))["blocks"]
        block_ids = {b["id"] for b in blocks}
        by_block = {b["id"]: b for b in blocks}
        font_by_page = _font_by_page(blocks)
        annotated = [CANDS / f"t{ti}/page{pi}_annot.jpg" for pi in range(1, len(images) + 1)]
        base_prompt = build_prompt(ti, blocks, images)
        t0 = time.perf_counter()
        attempts, grouping, err_final = [], None, None
        group_repairs = []
        fallback = None
        prompt_used = base_prompt
        api_s = 0.0
        usage_total = {}
        for k in range(1, MAX_ATTEMPTS + 1):
            res, text = call_api(prompt_used, annotated, key)
            calls += 1
            api_s += res.get("seconds", 0.0)
            usage = res.get("usage") or {}
            for kk, vv in usage.items():
                if isinstance(vv, (int, float)) and not isinstance(vv, bool):
                    usage_total[kk] = usage_total.get(kk, 0) + vv
                    total_usage[kk] = total_usage.get(kk, 0) + vv
            entry = dict(attempt=k, task=ti, images=[p.name for p in annotated], prompt=prompt_used, response=res)
            if res.get("error"):
                entry["validation_errors"] = None
                save_new(raw_dir / f"t{ti}-attempt{k}.json", entry)
                attempts.append(dict(attempt=k, status=res.get("status"), error=res.get("error"),
                                     seconds=res.get("seconds"), usage=usage, validation=False))
                err_final = res.get("error")
                if res.get("status") in (401, 402, 403):
                    break
                time.sleep(1.0)
                continue
            parsed, errs, missing = parse_grouping(text, block_ids)
            repairs = []
            sig_missing = []
            if not errs and parsed is not None:
                parsed, repairs = repair_grouping(parsed, blocks)
                sig_missing = [mid for mid in (missing or [])
                               if _is_significant_missing(
                                   by_block.get(mid),
                                   font_by_page.get((by_block.get(mid) or {}).get("page"), 0))]
            entry["validation_errors"] = errs
            entry["missing_blocks"] = missing
            entry["significant_missing_blocks"] = sig_missing
            entry["group_repairs"] = repairs
            save_new(raw_dir / f"t{ti}-attempt{k}.json", entry)
            attempts.append(dict(attempt=k, status=res.get("status"), error=None,
                                 reported_model=res.get("reported_model"), finish=res.get("finish"),
                                 seconds=res.get("seconds"), usage=usage,
                                 validation=(len(errs) == 0), validation_errors=errs,
                                 missing_blocks=len(missing or []),
                                 significant_missing_blocks=len(sig_missing),
                                 group_repairs=len(repairs),
                                 grouping_questions=len(parsed["questions"]) if parsed else 0))
            if not errs and parsed is not None:
                # Keep the latest valid result as a fallback so a failed repair
                # retry never discards an otherwise usable grouping.
                fallback = (parsed, repairs)
                should_retry_missing = bool(SIGNIFICANT_MISSING_RETRY and sig_missing
                                            and k < MAX_ATTEMPTS)
                if not should_retry_missing:
                    grouping, err_final = parsed, None
                    group_repairs = repairs
                    break
                miss_txt = "、".join((missing or [])[:12])
                prompt_used = base_prompt + (
                    f"\n\n上一次输出遗漏了候选块：{miss_txt}。每个候选块必须归入某个题目的 block_ids 或 ignored_blocks，"
                    "不能遗漏；请重新只输出符合 JSON Schema 的完整分组结果，覆盖全部候选 ID 且不重复。")
                time.sleep(1.0)
                continue
            err_final = "; ".join(errs[:8]) if errs else "validation failed"
            if k < MAX_ATTEMPTS:
                prompt_used = base_prompt + ("\n\n上一次输出未通过校验：" + "；".join(errs[:8]) +
                                             "。请重新只输出符合 JSON Schema 的完整分组结果，覆盖全部候选 ID 且不重复。")
                time.sleep(1.0)
        if grouping is None and fallback is not None:
            # Retry for missing blocks failed schema validation / API; keep the
            # valid previous grouping (recall-safe: clean + envelope rescue run).
            grouping, group_repairs = fallback
            err_final = None
        if grouping is None:
            qs = []
        else:
            qs = build_predictions(ti, images, blocks, grouping)
            pages_pil = [Image.open(INPUT / n).convert("RGB") for n in images]
            for q in qs:
                parts = []
                for f in q["fragments"]:
                    parts.append(pages_pil[f["page"] - 1].crop(tuple(f["bbox"])))
                canvas = Image.new("RGB", (max(p.width for p in parts) + 20, sum(p.height + 12 for p in parts) + 8), "white")
                yy = 10
                for p in parts:
                    canvas.paste(p, (10, yy))
                    yy += p.height + 12
                op = OUT_DIR / f"crops/predicted/t{ti}-grp-{q['id']:02d}.png"
                canvas.save(op)
                q["full_image"] = f"crops/predicted/{op.name}"
        wall = round(time.perf_counter() - t0, 3)
        tasks_out.append(dict(task=ti, images=images, questions=qs, seconds=wall,
                              api_seconds=round(api_s, 3), attempts=attempts,
                              usage=usage_total, error=err_final,
                              grouping=grouping if grouping else None,
                              group_repairs=group_repairs,
                              block_count=len(blocks)))
        timing.append(dict(task=ti, blocks=len(blocks), calls=len(attempts), seconds=wall,
                           api_seconds=round(api_s, 3), usage=usage_total, error=err_final,
                           predicted_questions=len(qs),
                           predicted_fragments=sum(len(q["fragments"]) for q in qs)))
        print(f"A1-36 group_prompt_v3_1 task {ti}: blocks={len(blocks)} q={len(qs)} frags={sum(len(q['fragments']) for q in qs)} "
              f"attempts={len(attempts)} api_s={api_s:.2f} err={err_final} missing={attempts[-1].get('missing_blocks') if attempts else None}", flush=True)
    summary = dict(experiment="A1-36", variant="group_prompt_v3_2",
                   created_at=datetime.now().astimezone().isoformat(timespec="seconds"),
                   model=MODEL,
                   reported_models=sorted({a.get("reported_model") for t in tasks_out for a in t["attempts"] if a.get("reported_model")}),
                   method="candidate blocks (OCR lines + residual figure regions) -> VLM block grouping (no coords) -> deterministic bbox union/pad -> crop",
                   tasks=tasks_out,
                   total=dict(tasks=len(tasks_out), calls=calls,
                              predicted_questions=sum(len(t["questions"]) for t in tasks_out),
                              predicted_fragments=sum(len(q["fragments"]) for t in tasks_out for q in t["questions"]),
                              seconds=round(time.perf_counter() - t_all, 3),
                              api_seconds=round(sum(t["api_seconds"] for t in tasks_out), 3),
                              usage=total_usage))
    save_new(OUT_DIR / "predictions.json", summary)
    save_new(OUT_DIR / "timing.json", dict(experiment="A1-36", variant="group_prompt_v3_2", tasks=timing, total=summary["total"]))
    print("TOTAL", json.dumps(summary["total"], ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()


