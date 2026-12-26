"""Unified block-ownership resolution and delivery building for the workflow.

Architecture principle (general, single source of truth):
  1. Clean reports two distinct signals per visible block:
     - remove_block_ids : blocks that do NOT belong to this question and should
       be erased from its canvas;
     - adopt_block_ids  : blocks NOT originally assigned to this question whose
       content clearly belongs to THIS question's body (explicit claim).
     "Not removed" alone is passive tolerance, NOT an ownership claim.
  2. resolve_ownership folds these intentions into ONE final owner per block
     (1-based question index qi, or None when no question claims it):
       - 0 claimants            -> unassigned (None)
       - 1 claimant             -> direct ownership (includes clean A-removes /
                                   B-adopts transfer at zero extra API cost)
       - >=2 claimants          -> ownership conflict resolved by a lightweight
                                   context VLM arbiter (only conflicting blocks
                                   are sent, on continuous original-page crops).
  3. build_final_delivery rebuilds every question's fragments/bbox from its
     FINAL owned block set (no owned-vs-extras discrimination, so claimed blocks
     are always inside the box, and removed edge blocks never inflate the box),
     and paints white on a clean page canvas only the ink of blocks excluded from
     this question (clean-removed blocks and blocks owned by other questions),
     strictly protecting all retained blocks' strokes.
"""
from __future__ import annotations

import json
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw


def _bid_sort_key(bid: str) -> int:
    s = str(bid)
    return int(s[1:]) if len(s) > 1 and s[1:].isdigit() else 0


def _block_reading_key(b: dict) -> tuple:
    return (int(b.get("page") or 1), float(b["y0"]), float(b["x0"]), _bid_sort_key(b["id"]))


def _extract_json_obj(text: str | None) -> dict | None:
    if not isinstance(text, str) or not text.strip():
        return None
    t = text.strip()
    if t.startswith("```"):
        lines = t.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        t = "\n".join(lines).strip()
    m = re.search(r"\{[\s\S]*\}", t)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
    except Exception:
        return None
    return obj if isinstance(obj, dict) else None


def _parse_arbiter_response(content: str | None, label_set: set[str],
                            valid_options: set[str]) -> tuple[dict[str, str] | None, str | None]:
    obj = _extract_json_obj(content)
    if obj is None:
        return None, "parse_fail_not_json_object"
    arr = obj.get("assignments")
    if not isinstance(arr, list) or not arr:
        return None, "missing_assignments_array"
    out: dict[str, str] = {}
    for item in arr:
        if not isinstance(item, dict):
            return None, "assignment_not_object"
        lab = item.get("label")
        opt = item.get("owner_option")
        if not isinstance(lab, str) or lab not in label_set:
            return None, f"unknown_label:{lab}"
        if not isinstance(opt, str) or opt not in valid_options:
            return None, f"invalid_owner_option:{opt}"
        if lab in out:
            return None, f"duplicate_label:{lab}"
        out[lab] = opt
    missing = label_set - set(out)
    if missing:
        return None, f"missing_labels:{sorted(missing)[:5]}"
    return out, None


def _arbiter_call_with_retries(group_mod, prompt: str, images: list[str], key: str | None,
                               label_set: set[str], valid_options: set[str],
                               thinking: bool, max_attempts: int = 3):
    schema_str = json.dumps({
        "type": "object",
        "properties": {
            "assignments": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "label": {"type": "string"},
                        "owner_option": {"type": "string"},
                    },
                    "required": ["label", "owner_option"],
                },
            }
        },
        "required": ["assignments"],
    }, ensure_ascii=False, separators=(",", ":"))
    strict_suffix = (
        "\n\n【输出格式强约束】只输出一个严格合法的 JSON 对象，不要 Markdown，不要解释。"
        "必须覆盖全部争议标签且 owner_option 只能取给定选项字母或 none。JSON Schema：\n" + schema_str
    )
    obj = None
    err = None
    attempts: list[dict] = []
    last_res = None
    last_cont = None
    for ai in range(max_attempts):
        if ai == 0:
            p = prompt
            params = {"thinking": {"type": "enabled" if thinking else "disabled"}}
        elif last_cont and last_cont.strip():
            p = ("下面是一次不合法的 JSON 输出，请只修复 JSON 语法与格式要求，保持归属判断语义不变，"
                 "输出严格合法的 JSON 对象（label 与 owner_option 取值范围不变）：\n" + strict_suffix
                 + "\n原输出：\n" + last_cont[:6000])
            params = {"thinking": {"type": "disabled"}}
        else:
            p = prompt + strict_suffix
            params = {"thinking": {"type": "disabled"}}
        res = None
        cont = None
        try:
            res, cont = group_mod.call_api(
                p, images, key, params=params,
                response_format={"type": "json_object"}, max_tokens=32768,
            )
            obj, perr = _parse_arbiter_response(cont, label_set, valid_options)
            if obj is not None:
                err = None
            else:
                err = f"{perr} finish={(res or {}).get('finish')} len={len(cont or '')}"
        except Exception as e:
            err = f"{type(e).__name__}: {e}"
        attempts.append({
            "attempt": ai + 1, "error": err,
            "finish": (res or {}).get("finish"),
            "content_len": len(cont or ""),
            "usage": (res or {}).get("usage"),
            "seconds": (res or {}).get("seconds"),
            "reported_model": (res or {}).get("reported_model"),
        })
        if obj is not None:
            last_res, last_cont = res, cont
            break
        last_res, last_cont = res, cont
        if ai < max_attempts - 1:
            time.sleep(1.0)
    return obj, last_res, last_cont, err, attempts


def _render_context_panel(base_img: np.ndarray, conflict_items: list[dict],
                          page_idx: int, font_px: float, out_jpg: Path) -> str | None:
    """Render an un-whitened original-page ROI covering conflict blocks on one page,
    with thin blue frames + compact C-labels placed outside the text strokes."""
    page_items = [it for it in conflict_items if int(it["block"]["page"]) == page_idx]
    if not page_items:
        return None
    H, W = base_img.shape[:2]
    x0 = min(b["block"]["x0"] for b in page_items)
    y0 = min(b["block"]["y0"] for b in page_items)
    x1 = max(b["block"]["x1"] for b in page_items)
    y1 = max(b["block"]["y1"] for b in page_items)
    # Context margin: enough to see neighbouring question numbers / brace rows, but stay local.
    mx = max(40.0, 8.0 * font_px)
    my_top = max(60.0, 9.0 * font_px)
    my_bot = max(60.0, 10.0 * font_px)
    rx0 = max(0, int(x0 - mx))
    ry0 = max(0, int(y0 - my_top))
    rx1 = min(W, int(x1 + mx))
    ry1 = min(H, int(y1 + my_bot))
    # Guard extreme oversized context (cap height around conflict region centre).
    max_h = int(max(480, 55 * font_px))
    if ry1 - ry0 > max_h:
        cy = int((y0 + y1) / 2)
        ry0 = max(0, cy - max_h // 2)
        ry1 = min(H, cy + max_h // 2)
    rgb = Image.fromarray(base_img[ry0:ry1, rx0:rx1].astype(np.uint8)).convert("RGB")
    scale = 2 if (rx1 - rx0) < 900 else 1
    if scale != 1:
        rgb = rgb.resize((rgb.width * scale, rgb.height * scale), Image.Resampling.LANCZOS)
    draw = ImageDraw.Draw(rgb)
    for it in page_items:
        b = it["block"]
        bx0 = int((b["x0"] - rx0) * scale)
        by0 = int((b["y0"] - ry0) * scale)
        bx1 = int((b["x1"] - rx0) * scale)
        by1 = int((b["y1"] - ry0) * scale)
        color = (0, 110, 230)
        draw.rectangle([bx0 - 2, by0 - 2, bx1 + 2, by1 + 2], outline=color, width=3)
        label = it["label"]
        # Place label tag directly above the box (or below if near image top); never over strokes.
        tw = 14 * len(label) + 12
        th = 28
        ty = by0 - th - 4
        if ty < 0:
            ty = min(rgb.height - th, by1 + 4)
        tx = max(0, min(rgb.width - tw, bx0))
        draw.rectangle([tx, ty, tx + tw, ty + th], fill=(0, 110, 230))
        draw.text((tx + 6, ty + 3), label, fill=(255, 255, 255))
    out_jpg.parent.mkdir(parents=True, exist_ok=True)
    rgb.save(out_jpg, format="JPEG", quality=92)
    return str(out_jpg)


def _group_conflicts(conflicts: list[tuple[str, set[int]]]) -> list[tuple[list[str], list[int]]]:
    """Union-find grouping of conflicting block ids that share interested questions."""
    parent = list(range(len(conflicts)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    q_to_indices: dict[int, list[int]] = {}
    for idx, (_bid, qs) in enumerate(conflicts):
        for q in qs:
            q_to_indices.setdefault(q, []).append(idx)
    for inds in q_to_indices.values():
        root = find(inds[0])
        for j in inds[1:]:
            rj = find(j)
            if rj != root:
                parent[rj] = root
    groups: dict[int, list[int]] = {}
    for i in range(len(conflicts)):
        groups.setdefault(find(i), []).append(i)
    out = []
    for inds in groups.values():
        bset = {conflicts[i][0] for i in inds}
        qset = sorted({q for i in inds for q in conflicts[i][1]})
        out.append((sorted(bset, key=_bid_sort_key), qset))
    return out


_OPTION_LABEL_RE = re.compile(r"^\s*(?:[（(]\s*([A-Ha-h])\s*[）)]|([A-Ha-h])\s*[\.、．])(?![A-Za-z])")
_SECTION_HEADING_RE = re.compile(r"^\s*[一二三四五六七八九十]+\s*[、．.]")


def _option_letter(txt: str) -> str | None:
    m = _OPTION_LABEL_RE.match(str(txt or ""))
    if not m:
        return None
    return (m.group(1) or m.group(2) or "").upper() or None


def _find_option_row_groups(by_id: dict, page_number_ids: set, font_of) -> list[dict]:
    """Find horizontal option-label groups with consecutive letters (e.g. A,B,C,D).

    General typography rules only: same page & baseline band, letters strictly
    consecutive (ord step +1 so distinct questions' A-D groups never merge), gap
    bounded by line typography. Also collects tiny formula/figure bits embedded
    inside the option row envelope so symbols stay attached to their option line.
    """
    per_page: dict[int, list[dict]] = {}
    for bid, b in by_id.items():
        if bid in page_number_ids or b.get("kind") != "text":
            continue
        L = _option_letter(b.get("text") or "")
        if L:
            per_page.setdefault(int(b.get("page") or 1), []).append(dict(bid=bid, L=L, b=b))

    groups: list[dict] = []
    for pg, items in per_page.items():
        items.sort(key=lambda it: ((it["b"]["y0"] + it["b"]["y1"]) / 2.0, it["b"]["x0"]))
        bands: list[list[dict]] = []
        for it in items:
            b = it["b"]
            yc = (b["y0"] + b["y1"]) / 2.0
            placed = False
            if bands:
                last = bands[-1]
                ly0 = min(x["b"]["y0"] for x in last)
                ly1 = max(x["b"]["y1"] for x in last)
                lyc = sum((x["b"]["y0"] + x["b"]["y1"]) / 2.0 for x in last) / len(last)
                fnt = float(font_of(pg))
                min_h = max(1.0, min(b["y1"] - b["y0"], ly1 - ly0))
                v_ov = min(b["y1"], ly1) - max(b["y0"], ly0)
                if v_ov >= 0.5 * min_h or abs(yc - lyc) <= max(4.0, 0.45 * fnt):
                    last.append(it)
                    placed = True
            if not placed:
                bands.append([it])

        for band in bands:
            band.sort(key=lambda it: (it["b"]["x0"], it["b"]["y0"]))
            # Build consecutive-letter sequences where same-letter duplicate blocks
            # (OCR double-detection of the same option) merge into ONE letter slot.
            slot_seqs: list[list[dict]] = []
            cur_slots: list[dict] = []
            prev = None
            for it in band:
                fnt = float(font_of(pg))
                if prev is None:
                    cur_slots = [{"L": it["L"], "items": [it]}]
                else:
                    step = ord(it["L"]) - ord(prev["L"])
                    gap = it["b"]["x0"] - prev["b"]["x1"]
                    bw = max(1.0, it["b"]["x1"] - it["b"]["x0"])
                    h_ov = min(it["b"]["x1"], prev["b"]["x1"]) - max(it["b"]["x0"], prev["b"]["x0"])
                    w_min = max(1.0, min(bw, prev["b"]["x1"] - prev["b"]["x0"]))
                    if step == 0 and (h_ov >= 0.4 * w_min or -0.3 * bw <= gap <= max(140.0, 9.0 * fnt)):
                        # Same option letter duplicated/overlapping nearby -> same slot.
                        cur_slots[-1]["items"].append(it)
                    elif step == 1 and -0.3 * fnt <= gap <= max(140.0, 9.0 * fnt):
                        cur_slots.append({"L": it["L"], "items": [it]})
                    else:
                        if len(cur_slots) >= 2:
                            slot_seqs.append(cur_slots)
                        cur_slots = [{"L": it["L"], "items": [it]}]
                prev = it
            if len(cur_slots) >= 2:
                slot_seqs.append(cur_slots)

            for slot_seq in slot_seqs:
                slots = [{"L": s["L"], "bids": sorted([it["bid"] for it in s["items"]], key=_bid_sort_key)}
                         for s in slot_seq]
                sq = [it for s in slot_seq for it in s["items"]]
                label_bids = sorted([it["bid"] for it in sq], key=_bid_sort_key)
                gx0 = min(it["b"]["x0"] for it in sq)
                gx1 = max(it["b"]["x1"] for it in sq)
                gy0 = min(it["b"]["y0"] for it in sq)
                gy1 = max(it["b"]["y1"] for it in sq)
                fnt = float(font_of(pg))
                members = set(label_bids)
                for cbid, cb in by_id.items():
                    if cbid in page_number_ids or cbid in members or int(cb.get("page") or 1) != pg:
                        continue
                    cx = (cb["x0"] + cb["x1"]) / 2.0
                    cw, ch = cb["x1"] - cb["x0"], cb["y1"] - cb["y0"]
                    if cw > max(36.0, 2.8 * fnt) or ch > max(30.0, 2.2 * fnt) or cw <= 0 or ch <= 0:
                        continue
                    if not (gx0 <= cx <= gx1):
                        continue
                    v_ov = min(cb["y1"], gy1) - max(cb["y0"], gy0)
                    if v_ov >= 0.5 * min(ch, gy1 - gy0):
                        members.add(cbid)
                groups.append(dict(page=pg, label_bids=label_bids, slots=slots,
                                   member_bids=sorted(members, key=_bid_sort_key),
                                   gx0=gx0, gx1=gx1, gy0=gy0, gy1=gy1, font=fnt))
    return groups


def _apply_option_row_rules(*, states: list[dict], rec_by_qi: dict[int, dict], by_id: dict,
                            page_number_ids: set, group_owner_qi: dict[str, int], num_by_qi: dict[int, str],
                            retainers_by_b: dict[str, set[int]], adopt_by_b: dict[str, set[int]],
                            remove_by_b: dict[str, set[int]], font_of) -> tuple[dict[int, set[str]], dict[str, str], dict]:
    """Deterministic, general option-row ownership rules (0 API calls).

    Applied after Pass-1 retainers are computed and before conflict arbitration:
      (A) An option row located ABOVE question Q's own stem-number anchor on the same
          column/page flow cannot belong to Q -> remove Q's passive group retention
          (cross-column continuation is untouched because horizontal ranges don't overlap).
      (B) Partial option-row removal coherence: if Q's clean removed part of Q's own
          consecutive option row but kept the rest (half-deleted options), align the
          remainder of the row with the removal, guarded against deleting a question bare.
      (C) Unclaimed option row nearest-upper-owner fallback: if an entire option row is
          left with zero retainers after (A)/(B), assign its unclaimed members to the
          closest question content directly above it (unless that question explicitly
          removed them in clean).
    """
    extra_removed: dict[int, set[str]] = {qi: set() for qi in rec_by_qi}
    rule_tag: dict[str, str] = {}

    # Build per-question stem-number anchor block (matches own question number + '.'/'、').
    stem_anchor: dict[int, dict | None] = {}
    for qi, rec in rec_by_qi.items():
        nstr = re.sub(r"\D", "", str(num_by_qi.get(qi) or rec.get("number") or ""))
        stem_anchor[qi] = None
        if not nstr:
            continue
        pat = re.compile(rf"^\s*{re.escape(nstr)}\s*[\.、．](?!\d)")
        cands = []
        for bid, b in by_id.items():
            if bid in page_number_ids or b.get("kind") != "text":
                continue
            if group_owner_qi.get(bid) != qi:
                continue
            if pat.match(str(b.get("text") or "")):
                cands.append(b)
        if cands:
            cands.sort(key=lambda b: (int(b["page"]), float(b["y0"]), float(b["x0"])))
            stem_anchor[qi] = cands[0]

    groups = _find_option_row_groups(by_id, page_number_ids, font_of)
    stats = {"groups_detected": len(groups), "rule_a_excluded_qi_hits": 0,
             "rule_b_coherence_hits": 0, "rule_c_unclaimed_assigned_hits": 0}

    for grp in groups:
        label_bids, member_bids = grp["label_bids"], grp["member_bids"]
        pg, fnt = grp["page"], grp["font"]
        gx0, gx1, gy0, gy1 = grp["gx0"], grp["gx1"], grp["gy0"], grp["gy1"]

        # (A) Exclude lower question whose stem anchor lies BELOW this option group.
        qis_involved = set()
        for bid in member_bids:
            if group_owner_qi.get(bid) is not None:
                qis_involved.add(group_owner_qi[bid])
            qis_involved.update(retainers_by_b.get(bid, ()))
        for qi in sorted(qis_involved):
            sa = stem_anchor.get(qi)
            if not sa or int(sa["page"]) != pg:
                continue
            h_ov = min(sa["x1"], gx1) - max(sa["x0"], gx0)
            if h_ov <= 0:
                continue  # different column -> cross-column continuation is valid
            if gy1 <= sa["y0"] + 0.45 * fnt:
                for bid in member_bids:
                    if qi in retainers_by_b.get(bid, ()) and qi not in adopt_by_b.get(bid, ()):
                        retainers_by_b[bid].discard(qi)
                        remove_by_b.setdefault(bid, set()).add(qi)
                        extra_removed[qi].add(bid)
                        rule_tag[bid] = "option_above_stem_excluded"
                        stats["rule_a_excluded_qi_hits"] += 1
                    elif group_owner_qi.get(bid) == qi and qi in remove_by_b.get(bid, ()):
                        extra_removed[qi].add(bid)

        # (B) Partial removal coherence by LETTER SLOT (not individual block_id):
        # An option letter counts as "removed" ONLY when NONE of its slot blocks are
        # retained. Thus clean deleting a duplicate OCR box of D while keeping the
        # other D box is treated as keeping D (de-duplication), never half-removal.
        slots = grp.get("slots") or []
        owners_set = {group_owner_qi.get(bid) for s in slots for bid in s["bids"]}
        if len(owners_set) == 1 and None not in owners_set:
            own_qi = next(iter(owners_set))
            removed_slots = [s for s in slots
                             if not any(own_qi in retainers_by_b.get(bid, ()) for bid in s["bids"])
                             and any(own_qi in remove_by_b.get(bid, ()) for bid in s["bids"])]
            kept_slots = [s for s in slots
                          if any(own_qi in retainers_by_b.get(bid, ()) for bid in s["bids"])]
            if removed_slots and kept_slots:
                # Safety guard: never leave own_qi with fewer than 3 retained text blocks.
                own_text_retained = sum(
                    1 for bid, b in by_id.items()
                    if b.get("kind") == "text" and own_qi in retainers_by_b.get(bid, ())
                )
                kept_bids_to_remove = sorted({bid for s in kept_slots for bid in s["bids"]
                                              if own_qi in retainers_by_b.get(bid, ())}, key=_bid_sort_key)
                if own_text_retained - len(kept_bids_to_remove) >= 3:
                    for bid in kept_bids_to_remove:
                        retainers_by_b[bid].discard(own_qi)
                        remove_by_b.setdefault(bid, set()).add(own_qi)
                        extra_removed[own_qi].add(bid)
                        rule_tag[bid] = "option_partial_remove_coherence"
                        stats["rule_b_coherence_hits"] += 1

        # (C) If whole option row is unclaimed, assign unclaimed members to nearest content above.
        if all(len(retainers_by_b.get(bid, ())) == 0 for bid in label_bids):
            best_ub = None
            best_key = None
            for ubid, ub in by_id.items():
                if ubid in page_number_ids or ubid in member_bids or int(ub.get("page") or 1) != pg:
                    continue
                ub_owner = group_owner_qi.get(ubid)
                if ub_owner is None:
                    continue
                # Never force-assign back to a question whose clean explicitly removed them.
                if any(ub_owner in remove_by_b.get(bid, ()) for bid in label_bids):
                    continue
                utxt = str(ub.get("text") or "").strip()
                if _SECTION_HEADING_RE.match(utxt):
                    continue
                ugap_x = min(ub["x1"], gx1) - max(ub["x0"], gx0)
                min_w = max(1.0, min(ub["x1"] - ub["x0"], gx1 - gx0))
                if ugap_x < max(6.0, 0.25 * min_w):
                    continue
                vg = gy0 - ub["y1"]
                if not (-0.4 * fnt <= vg <= max(32.0, 3.2 * fnt)):
                    continue
                k = (round(max(0.0, vg), 1), -ub["y1"])
                if best_key is None or k < best_key:
                    best_key, best_ub = k, ub_owner
            if best_ub is not None:
                for bid in member_bids:
                    if len(retainers_by_b.get(bid, ())) == 0 and best_ub not in remove_by_b.get(bid, ()):
                        retainers_by_b[bid].add(best_ub)
                        rule_tag[bid] = "unclaimed_option_row_to_near_upper_owner"
                        stats["rule_c_unclaimed_assigned_hits"] += 1

    return extra_removed, rule_tag, stats


def resolve_ownership(*, grouping: dict, states: list[dict], by_id: dict[str, dict],
                      page_number_ids: set[int] | set[str], pages: dict, base_imgs: dict,
                      font_by_page: dict[int, float], fallback_font: float,
                      group_mod=None, key: str | None = None, thinking: bool = True,
                      workers: int = 4, prompt_file: Path, out_dir: Path,
                      allow_api: bool = True) -> tuple[dict[str, int | None], dict[int, list[str]], dict]:
    """Compute unique final_owner (bid -> qi | None) and per-question final block lists.

    qi is the 1-based index into grouping['questions'] (stable even for repeated numbers).
    allow_api=False is used only by offline replay/unit tests with no conflicts; if a
    conflict arises with allow_api=False, fallback keeps group owner deterministically.
    """
    q_entries = grouping.get("questions") or []
    num_by_qi: dict[int, str] = {}
    group_owner_qi: dict[str, int] = {}
    for qi, g in enumerate(q_entries, 1):
        num_by_qi[qi] = str(g.get("number") or qi)
        for bid in g.get("block_ids") or []:
            if bid not in group_owner_qi and bid not in page_number_ids:
                group_owner_qi[bid] = qi

    rec_by_qi: dict[int, dict] = {}
    for qi, st in enumerate(states, 1):
        rec_by_qi[qi] = st["rec"]

    # Pass 1: compute retainers per candidate block.
    all_bids = [bid for bid in by_id if bid not in page_number_ids]
    retainers_by_b: dict[str, set[int]] = {}
    adopt_by_b: dict[str, set[int]] = {}
    remove_by_b: dict[str, set[int]] = {}
    for bid in all_bids:
        own0 = group_owner_qi.get(bid)
        ret: set[int] = set()
        adp: set[int] = set()
        rem: set[int] = set()
        for qi, rec in rec_by_qi.items():
            if bid in (rec.get("removed") or []):
                rem.add(qi)
            if bid in (rec.get("adopted") or []):
                adp.add(qi)
                ret.add(qi)
        if own0 is not None and bid not in rec_by_qi.get(own0, {}).get("removed", []):
            ret.add(own0)
        retainers_by_b[bid] = ret
        adopt_by_b[bid] = adp
        remove_by_b[bid] = rem

    # Deterministic general option-row ownership rules (before conflict arbitration, 0 API).
    def _font_of(pg: int) -> float:
        ctx = pages.get(pg) if isinstance(pages, dict) else None
        fv = getattr(ctx, "font", None) if ctx is not None else None
        if not fv and isinstance(font_by_page, dict):
            fv = font_by_page.get(pg)
        return float(fv or fallback_font or 18.0)

    extra_rule_removed, option_rule_tag, option_rule_stats = _apply_option_row_rules(
        states=states, rec_by_qi=rec_by_qi, by_id=by_id, page_number_ids=page_number_ids,
        group_owner_qi=group_owner_qi, num_by_qi=num_by_qi,
        retainers_by_b=retainers_by_b, adopt_by_b=adopt_by_b, remove_by_b=remove_by_b,
        font_of=_font_of,
    )
    # Persist rule-based removals onto rec["removed"] so build_final_delivery's clean_removed
    # set and pixel erasure automatically include them (never overwriting original clean log).
    for qi, bids in extra_rule_removed.items():
        if not bids:
            continue
        rec = rec_by_qi.get(qi)
        if rec is None:
            continue
        prev_rem = list(rec.get("removed") or [])
        rec["removed_before_ownership_rules"] = prev_rem
        rec["removed"] = sorted(set(prev_rem) | bids, key=_bid_sort_key)
        rec["ownership_rule_removed"] = sorted(bids, key=_bid_sort_key)

    final_owner: dict[str, int | None] = {}
    block_trace: dict[str, dict] = {}
    conflict_bids: list[tuple[str, set[int]]] = []

    for bid in sorted(all_bids, key=_bid_sort_key):
        ret = retainers_by_b[bid]
        own0 = group_owner_qi.get(bid)
        reason = ""
        chosen: int | None = None
        if len(ret) == 0:
            chosen = None
            reason = "unassigned_no_claimant"
        elif len(ret) == 1:
            chosen = next(iter(ret))
            if own0 is not None and own0 != chosen:
                reason = "transfer_owner_removed_adopter_claimed"
            elif own0 is None:
                reason = "adopt_unassigned_block"
            else:
                reason = "group_owner_kept"
        else:
            # Conflict: multiple questions explicitly retain/claim the same block.
            conflict_bids.append((bid, set(ret)))

        final_owner[bid] = chosen
        b = by_id[bid]
        if bid in option_rule_tag and chosen != own0:
            reason = "option_row_coherence_reassigned"
        block_trace[bid] = {
            "block_id": bid, "page": int(b.get("page") or 1),
            "kind": b.get("kind"), "bbox": [b["x0"], b["y0"], b["x1"], b["y1"]],
            "text": str(b.get("text") or "")[:200],
            "group_owner_qi": own0, "group_owner_number": num_by_qi.get(own0) if own0 else None,
            "removed_by_qi": sorted(remove_by_b[bid]),
            "adopted_by_qi": sorted(adopt_by_b[bid]),
            "retainers_qi": sorted(ret), "retainers_numbers": [num_by_qi.get(q) for q in sorted(ret)],
            "final_owner_qi": chosen,
            "final_owner_number": num_by_qi.get(chosen) if chosen else None,
            "reason": reason,
            "option_rule_tag": option_rule_tag.get(bid),
        }

    arbiter_usage_logs: list[dict] = []
    arbiter_stats = {"conflict_blocks": len(conflict_bids), "conflict_groups": 0,
                     "calls": 0, "failed_groups": 0}

    if conflict_bids:
        groups = _group_conflicts(conflict_bids)
        arbiter_stats["conflict_groups"] = len(groups)
        prompt_template = prompt_file.read_text(encoding="utf-8") if prompt_file.exists() else ""

        # Pre-build option mapping per group (option letters A, B, C ... + "none").
        jobs = []
        for gi, (gbids, gqis) in enumerate(groups, 1):
            opts = [chr(ord("A") + k) for k in range(len(gqis))]
            opt_to_qi = {opts[k]: gqis[k] for k in range(len(gqis))}
            opt_to_qi["none"] = None
            valid_options = set(opt_to_qi.keys())
            labels = [f"C{k}" for k in range(1, len(gbids) + 1)]
            label_to_bid = {labels[k]: gbids[k] for k in range(len(gbids))}
            bid_to_label = {gbids[k]: labels[k] for k in range(len(gbids))}

            options_desc_lines = []
            for opt in opts:
                qi = opt_to_qi[opt]
                options_desc_lines.append(f"选项 {opt}：第 {num_by_qi.get(qi, qi)} 题（阅读顺序第 {qi} 道小题）")
            options_desc_lines.append("选项 none：不属于以上任何题目（如大题标题、页眉页脚或无关内容）")

            block_desc_lines = []
            for lab in labels:
                bid = label_to_bid[lab]
                b = by_id[bid]
                tr = block_trace[bid]
                own0 = tr["group_owner_qi"]
                own0_desc = f"第{num_by_qi.get(own0, own0)}题" if own0 is not None else "未分配/忽略"
                # Map interested qi -> option letter
                ret_opts = []
                for q in tr["retainers_qi"]:
                    for opt in opts:
                        if opt_to_qi[opt] == q:
                            role = "原分组归属且清洗保留" if q == own0 else "清洗时主动认领(adopt)"
                            ret_opts.append(f"{opt}（{role}）")
                adp_desc = "、".join(ret_opts)
                txt = str(b.get("text") or "").strip() or "（无OCR文字，请直接看图中的实际墨迹内容）"
                block_desc_lines.append(
                    f"- 标签 {lab}（候选ID {bid}）：页 {b['page']}，类型 "
                    f"{'文字块' if b.get('kind') == 'text' else '图/公式块(figure)'}，"
                    f"原页框=[{b['x0']},{b['y0']},{b['x1']},{b['y1']}]，当前分组归属={own0_desc}，"
                    f"保留/认领方={adp_desc} | OCR文本：{txt}"
                )

            prompt = prompt_template.format(
                options_desc="\n".join(options_desc_lines),
                blocks_desc="\n".join(block_desc_lines),
            ) if prompt_template else ""

            # Render context image(s) grouped by page.
            items_for_render = [{"label": bid_to_label[bid], "block": by_id[bid]} for bid in gbids]
            image_paths: list[str] = []
            page_ids = sorted({int(it["block"]["page"]) for it in items_for_render})
            img_dir = out_dir / "arbiter" / f"group_{gi:03d}"
            for pi in page_ids:
                fp = _render_context_panel(
                    base_imgs[pi], items_for_render, pi,
                    float(font_by_page.get(pi, fallback_font)),
                    img_dir / f"context_p{pi}.jpg",
                )
                if fp:
                    image_paths.append(fp)

            jobs.append(dict(
                gi=gi, gbids=gbids, label_to_bid=label_to_bid, opt_to_qi=opt_to_qi,
                prompt=prompt, images=image_paths, label_set=set(labels), valid_options=valid_options,
                out_json=out_dir / "arbiter" / f"group_{gi:03d}" / "result.json",
            ))

        def run_one(job):
            if allow_api and group_mod is not None and prompt_file is not None and key and job["prompt"]:
                obj, res, cont, err, attempts = _arbiter_call_with_retries(
                    group_mod, job["prompt"], job["images"], key,
                    job["label_set"], job["valid_options"], thinking=thinking,
                )
            else:
                obj, res, cont, err, attempts = None, None, None, "api_disabled_or_missing", []
            return job, obj, res, cont, err, attempts

        with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
            futs = [ex.submit(run_one, j) for j in jobs]
            for fut in as_completed(futs):
                job, obj, res, cont, err, attempts = fut.result()
                arbiter_usage_logs.extend(attempts)
                arbiter_stats["calls"] += len(attempts)
                applied: dict[str, int | None] = {}
                decided_from_api: set[str] = set()
                used_fallback = False
                if obj is not None:
                    for lab, opt in obj.items():
                        bid = job["label_to_bid"].get(lab)
                        if bid is not None:
                            applied[bid] = job["opt_to_qi"][opt]
                            decided_from_api.add(bid)
                # Fill any unresolved labels deterministically (conservative fallback to group owner if retained).
                for bid in job["gbids"]:
                    if bid not in applied:
                        ret = retainers_by_b[bid]
                        own0 = group_owner_qi.get(bid)
                        if own0 is not None and own0 in ret:
                            applied[bid] = own0
                        else:
                            applied[bid] = sorted(ret)[0] if ret else own0
                        used_fallback = True
                if obj is None:
                    arbiter_stats["failed_groups"] += 1
                for bid in job["gbids"]:
                    final_owner[bid] = applied[bid]
                    block_trace[bid]["final_owner_qi"] = applied[bid]
                    block_trace[bid]["final_owner_number"] = (
                        num_by_qi.get(applied[bid]) if applied[bid] is not None else None
                    )
                    if bid in decided_from_api:
                        block_trace[bid]["reason"] = "arbiter_decided"
                    elif obj is None:
                        block_trace[bid]["reason"] = "arbiter_fallback_no_response"
                    else:
                        block_trace[bid]["reason"] = "arbiter_fallback_fill"
                    block_trace[bid]["arbiter_group"] = job["gi"]
                # Persist full auditable record for this arbitration group.
                rec_out = {
                    "group": job["gi"], "block_ids": job["gbids"],
                    "label_to_bid": job["label_to_bid"],
                    "opt_to_qi": {k: v for k, v in job["opt_to_qi"].items()},
                    "images": job["images"], "prompt": job["prompt"],
                    "response_content": cont, "response_raw": res, "error": err,
                    "retry_log": attempts, "assignments_applied": applied,
                    "used_fallback": used_fallback,
                }
                job["out_json"].parent.mkdir(parents=True, exist_ok=True)
                job["out_json"].write_text(json.dumps(rec_out, ensure_ascii=False, indent=2), encoding="utf-8")

    # Build per-question final block lists (reading order inside question).
    final_blocks: dict[int, list[str]] = {}
    for qi in range(1, len(q_entries) + 1):
        bids = [bid for bid, fo in final_owner.items() if fo == qi]
        bids.sort(key=lambda b: _block_reading_key(by_id[b]))
        final_blocks[qi] = bids

    return final_owner, final_blocks, {
        "blocks": block_trace,
        "arbiter_stats": arbiter_stats,
        "option_row_rule_stats": option_rule_stats,
        "summary": {
            "group_owned_blocks": len(group_owner_qi),
            "final_assigned_blocks": sum(1 for v in final_owner.values() if v is not None),
            "final_unassigned_blocks": sum(1 for v in final_owner.values() if v is None),
            "ownership_changed_blocks": sum(
                1 for bid, t in block_trace.items()
                if t["group_owner_qi"] != t["final_owner_qi"] and t["final_owner_qi"] is not None
            ),
        },
    }


def _vband_dist(box: list[float], ref_boxes: list[list[float]], font: float) -> float | None:
    """Line-band distance between two boxes on the same page (general reading-order geometry).

    - Same horizontal line band (vertical overlap > 0 and horizontal gap <= 2.5*font): distance 0.
      (Captures formulas split horizontally by OCR into text block + formula figure block.)
    - Stacked vertically with horizontal overlap: vertical gap.
    - Diagonal / other-column boxes are ignored (return None contribution).
    """
    bx0, by0, bx1, by1 = box
    best = None
    hx_lim = max(12.0, 2.5 * float(font or 16.0))
    for kb in ref_boxes:
        kx0, ky0, kx1, ky1 = kb
        v_ov = min(by1, ky1) - max(by0, ky0)
        h_ov = min(bx1, kx1) - max(bx0, kx0)
        h_gap = max(kx0 - bx1, bx0 - kx1, 0.0)
        if v_ov > 0 and h_gap <= hx_lim:
            g = 0.0
        elif h_ov > 0:
            g = max(ky0 - by1, by0 - ky1, 0.0)
        else:
            continue
        best = g if best is None else min(best, g)
    return best


def _compute_precise_erase_mask(ctx, frags_on_page: list[list[float]],
                                keep_ids: set[str], erase_bids: set[str],
                                clean_remove_ids: set[str], final_owner: dict[str, int | None],
                                by_id: dict[str, dict], pe,
                                other_text_boxes: list[list[float]] | None = None,
                                support_ids: set[str] | None = None,
                                other_owner_block_ids: set[str] | None = None) -> np.ndarray:
    """Pixel mask to paint white on one question's page canvas (clipped to frags).

    Mirrors the proven protection rules of original clean while being strictly
    bounded to this question's retained blocks:
      - Never paint a connected component whose main owner is a kept block, or
        with >=50% pixels inside a kept block bbox;
      - Exempt tiny formula fragments near kept text for figure/unowned erased
        blocks (protects subscripts, ticks, braces from over-erasure);
      - Only paint connected components belonging to erase blocks + tiny unowned
        specks on erased bands + light anti-alias halo right around erased ink,
        protecting all other non-erase connected components (and their 1px edge).
    """
    H, W = ctx.H, ctx.W
    frag_mask = pe.frag_range_mask(frags_on_page, H, W)
    if not frag_mask.any():
        return np.zeros((H, W), dtype=bool)
    if not erase_bids and not other_owner_block_ids:
        return np.zeros((H, W), dtype=bool)
    support_ids = set(support_ids or ())
    lab, st, owners = ctx.owners()
    gray = ctx.img

    keep_boxes = []
    for kid in keep_ids:
        kb = by_id.get(kid)
        if kb and kb.get("page") == ctx.page:
            keep_boxes.append((float(kb["x0"]), float(kb["y0"]), float(kb["x1"]), float(kb["y1"])))
    keep_boxes_for_fn = [list(kb) for kb in keep_boxes]

    # Retained text line-bands: inline glyphs/punctuation sitting just outside a kept
    # text box (e.g. trailing "0," missed by a narrow OCR box) belong to that retained
    # row, not to an overlapping foreign block. Protect them and their halo from erasure.
    font_ctx = float(ctx.font or 16.0)
    bridge_x_tol = max(10.0, 0.85 * font_ctx)
    keep_text_bands = []
    for kid in keep_ids:
        kb = by_id.get(kid)
        if not kb or kb.get("page") != ctx.page or kb.get("kind") != "text":
            continue
        kx0, ky0, kx1, ky1 = [float(kb[k]) for k in ("x0", "y0", "x1", "y1")]
        ix0, iy0 = max(0, int(kx0)), max(0, int(ky0))
        ix1, iy1 = min(W, int(kx1)), min(H, int(ky1))
        rows = np.where((ctx.ink[iy0:iy1, ix0:ix1] > 0).any(axis=1))[0] if (ix1 > ix0 and iy1 > iy0) else np.array([], dtype=int)
        if rows.size:
            kcy0, kcy1 = iy0 + float(rows.min()), iy0 + float(rows.max()) + 1.0
        else:
            kcy0, kcy1 = ky0, ky1
        keep_text_bands.append((kx0, ky0, kx1, ky1, kcy0, kcy1))

    def _is_bridge_protected(x0: int, y0: int, x1: int, y1: int) -> bool:
        ccy = 0.5 * (y0 + y1)
        ch = max(1, y1 - y0)
        for (kx0, ky0, kx1, ky1, kcy0, kcy1) in keep_text_bands:
            band_yc = 0.5 * (kcy0 + kcy1)
            h_core = max(6.0, kcy1 - kcy0)
            v_ov = min(y1, kcy1) - max(y0, kcy0)
            same_band = (v_ov >= 0.3 * ch) or (abs(ccy - band_yc) <= max(5.0, 0.55 * h_core))
            if not same_band:
                continue
            if (-3.0 <= (x0 - kx1) <= bridge_x_tol) or (-3.0 <= (kx0 - x1) <= bridge_x_tol):
                return True
        return False

    bridge_cc_ids: set[int] = set()

    erase_boxes_local = []
    for bid in erase_bids:
        eb = by_id.get(bid)
        if eb and eb.get("page") == ctx.page:
            erase_boxes_local.append((float(eb["x0"]), float(eb["y0"]), float(eb["x1"]), float(eb["y1"])))

    bad_comp_ids: set[int] = set()
    for cid in range(1, len(st)):
        cx, cy, cw, ch, ca = [int(v) for v in st[cid]]
        x0, y0, x1, y1 = cx, cy, cx + cw, cy + ch
        if x1 <= x0 or y1 <= y0:
            continue
        sub_lab = lab[y0:y1, x0:x1]
        sub_frag = frag_mask[y0:y1, x0:x1]
        c_local = (sub_lab == cid)
        if not (c_local & sub_frag).any():
            continue
        comp_area = max(1, int(c_local.sum()))
        ow = owners.get(cid)

        keep_overlap_px = 0
        for kx0, ky0, kx1, ky1 in keep_boxes:
            ax0, ay0 = max(x0, int(kx0)), max(y0, int(ky0))
            ax1, ay1 = min(x1, int(kx1)), min(y1, int(ky1))
            if ax1 > ax0 and ay1 > ay0:
                keep_overlap_px += int((sub_lab[ay0 - y0:ay1 - y0, ax0 - x0:ax1 - x0] == cid).sum())
        if ow in keep_ids or keep_overlap_px * 2 >= comp_area:
            continue  # protected stroke belonging to kept blocks
        if _is_bridge_protected(x0, y0, x1, y1):
            bridge_cc_ids.add(cid)
            continue  # inline glyph hugging a retained text line; never erase

        cb = [x0, y0, x1, y1]
        if ow in erase_bids:
            # Proximity rule: exempt tiny superscript/brace fragments ONLY when they sit on OUR kept
            # line, NOT when the fragment is even closer to another question's retained text line
            # (e.g. top tip of next question's brace cut off by our expanded frame).
            near_other_closer = False
            if other_text_boxes and keep_boxes_for_fn:
                fnt = float(ctx.font or 16.0)
                d_self = _vband_dist(cb, keep_boxes_for_fn, fnt)
                d_oth = _vband_dist(cb, other_text_boxes, fnt)
                if d_oth is not None and (d_self is None or d_oth < d_self - 1.0):
                    near_other_closer = True
            if not near_other_closer and pe._tiny_component_near_kept(ctx, cb, keep_boxes_for_fn):
                continue
            bad_comp_ids.add(cid)
        elif other_owner_block_ids and ow in other_owner_block_ids and ow not in keep_ids and ow not in support_ids:
            # Foreign-owned block (formally retained by another question under unique ownership ledger)
            # whose ink reaches into our frags: remove only unambiguous cross-boundary portions.
            # (Never touches our keep_ids / support blocks; zero effect on that owner's own delivery.)
            if keep_overlap_px * 100 >= comp_area * 15:
                continue
            in_frag_local = c_local & sub_frag
            in_frag_px = int(in_frag_local.sum())
            if in_frag_px <= 0:
                continue
            ys_loc, xs_loc = np.where(in_frag_local)
            seg = [int(x0 + xs_loc.min()), int(y0 + ys_loc.min()),
                   int(x0 + xs_loc.max() + 1), int(y0 + ys_loc.max() + 1)]
            # Only erase unambiguous physical cross-boundary tails (<25% of the stroke inside our
            # fragment). Blocks whose main body lies inside our fragment are NEVER erased by local
            # distance heuristics (semantic ownership mismatches belong to VLM clean adopt/remove
            # and the ownership ledger, not pixel-level guessing).
            is_tail = (in_frag_px < 0.25 * comp_area)
            if is_tail:
                bad_comp_ids.add(cid)
        elif ow is None:
            if cw <= 0.8 * ctx.font and ch <= 1.2 * ctx.font:
                near_other_closer = False
                if other_text_boxes and keep_boxes_for_fn:
                    fnt = float(ctx.font or 16.0)
                    d_self = _vband_dist(cb, keep_boxes_for_fn, fnt)
                    d_oth = _vband_dist(cb, other_text_boxes, fnt)
                    if d_oth is not None and (d_self is None or d_oth < d_self - 1.0):
                        near_other_closer = True
                near_kept_rect = any(kb[0] - 2 <= x1 and kb[2] + 2 >= x0 and kb[1] - 2 <= y1 and kb[3] + 2 >= y0
                                     for kb in keep_boxes)
                if (not near_other_closer) and (near_kept_rect or pe._tiny_component_near_kept(ctx, cb, keep_boxes_for_fn)):
                    continue
                if any(y0 < exb[3] + 2 and y1 > exb[1] - 2 for exb in erase_boxes_local):
                    bad_comp_ids.add(cid)

    if not bad_comp_ids:
        return np.zeros((H, W), dtype=bool)

    raw_bad = np.isin(lab, list(bad_comp_ids))
    # Dilate erased ink by 3px to cover soft edge pixels, then protect all non-bad ink pixels and 1px neighbourhood.
    raw_bad_dil = cv2.dilate(raw_bad.astype(np.uint8),
                             cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))).astype(bool)
    protected_cc = (ctx.ink > 0) & ~raw_bad
    protected_soft = cv2.dilate(protected_cc.astype(np.uint8),
                                cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))).astype(bool)

    bad_mask = raw_bad_dil & ~protected_cc & ~protected_soft

    # Also clear light anti-aliased halo inside erase block bands (like original clean's band clear for
    # disjoint text bands) while never touching protected CCs / kept block interior dark ink.
    erase_band = np.zeros((H, W), dtype=bool)
    for eb in erase_boxes_local:
        y0e = max(0, int(eb[1]) - 2)
        y1e = min(H, int(eb[3]) + 2)
        # Restrict band horizontally to fragment x-ranges
        for fx0, fy0, fx1, fy1 in frags_on_page:
            x0e = max(0, int(fx0))
            x1e = min(W, int(fx1))
            if y1e > y0e and x1e > x0e:
                erase_band[y0e:y1e, x0e:x1e] = True
    keep_dark = keep_overlap_rect_mask(keep_boxes, H, W, gray)
    halo = erase_band & (gray < 250) & ~protected_soft & ~keep_dark

    out = (bad_mask | halo) & frag_mask
    # Final hard guard: never overwrite dark ink belonging to kept components (connected component exact).
    keep_cc_mask = np.zeros((H, W), dtype=bool)
    for cid in range(1, len(st)):
        if owners.get(cid) in keep_ids or cid in bridge_cc_ids:
            x0, y0, w0, h0 = int(st[cid][0]), int(st[cid][1]), int(st[cid][2]), int(st[cid][3])
            keep_cc_mask[y0:y0+h0, x0:x0+w0] |= (lab[y0:y0+h0, x0:x0+w0] == cid)
    out &= ~cv2.dilate(keep_cc_mask.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))).astype(bool)
    return out


def keep_overlap_rect_mask(keep_boxes, H: int, W: int, gray: np.ndarray) -> np.ndarray:
    """Dark ink pixels inside kept block boxes are never painted over (protects text cores)."""
    m = np.zeros((H, W), dtype=bool)
    for kx0, ky0, kx1, ky1 in keep_boxes:
        x0, y0 = max(0, int(kx0)), max(0, int(ky0))
        x1, y1 = min(W, int(kx1)), min(H, int(ky1))
        if x1 > x0 and y1 > y0:
            m[y0:y1, x0:x1] = gray[y0:y1, x0:x1] < 200
    return m


def _assign_orphan_answer_brackets(*, final_blocks: dict[int, list[str]], by_id: dict[str, dict],
                                   page_number_ids: set[str], final_owner: dict[str, int | None],
                                   pages: dict) -> dict[int, set[str]]:
    """Deterministic assignment for answer-blank brackets missed by grouping.

    In many papers the trailing answer bracket "(   )" is skipped by OCR text lines
    and split into two thin narrow figure components (left arc and right arc).
    Grouping models often ignore them as stray line segments, leaving them unowned
    (final_owner is None) and outside the delivered frame. We detect such orphan
    bracket pairs by geometry (two thin tall arcs facing each other with an empty
    interior gap) and attach them to the question owning the nearest retained text
    line on their left. Only unowned blocks participate (zero override of VLM claims).
    """
    out: dict[int, set[str]] = {}
    # Retained text blocks by page for anchor lookup
    text_by_qi_page: dict[int, dict[int, list[dict]]] = {}
    for qi, bids in final_blocks.items():
        for bid in bids:
            b = by_id.get(bid)
            if b and b.get("kind") == "text" and bid not in page_number_ids:
                text_by_qi_page.setdefault(qi, {}).setdefault(int(b["page"]), []).append(b)

    pages_to_scan = set()
    for mp in text_by_qi_page.values():
        pages_to_scan.update(mp.keys())

    for pg in sorted(pages_to_scan):
        ctx = pages.get(pg)
        if ctx is None:
            continue
        fnt = float(getattr(ctx, "font", None) or 16.0)
        gray = ctx.img
        H, W = gray.shape
        strips = []
        for bid, b in by_id.items():
            if int(b.get("page") or 0) != pg or bid in page_number_ids or final_owner.get(bid) is not None:
                continue
            txt = str(b.get("text") or "").strip()
            if b.get("kind") != "figure" and txt not in ("(", ")", "（", "）"):
                continue
            x0, y0, x1, y1 = [float(b[k]) for k in ("x0", "y0", "x1", "y1")]
            bw, bh = x1 - x0, y1 - y0
            if bw < 1 or bw > max(7.0, 0.5 * fnt):
                continue
            if bh < max(6.0, 0.45 * fnt) or bh > max(26.0, 1.7 * fnt):
                continue
            if bh / max(1.0, bw) < 2.2:
                continue
            strips.append(dict(bid=bid, x0=x0, y0=y0, x1=x1, y1=y1, h=bh, yc=0.5 * (y0 + y1)))
        if len(strips) < 2:
            continue

        # Candidate pairs scored by alignment quality (lower is better)
        pair_cands = []
        for i in range(len(strips)):
            L = strips[i]
            for j in range(len(strips)):
                if i == j:
                    continue
                R = strips[j]
                if R["x0"] < L["x1"]:
                    continue
                igap = R["x0"] - L["x1"]
                if igap < max(4.0, 0.35 * fnt) or igap > max(32.0, 2.8 * fnt):
                    continue
                if abs(L["yc"] - R["yc"]) > 0.45 * fnt:
                    continue
                if abs(L["h"] - R["h"]) > 0.45 * max(L["h"], R["h"]):
                    continue
                # Interior must be predominantly blank (the answer-fill space).
                ix0, ix1 = int(L["x1"]), int(R["x0"])
                iy0, iy1 = max(0, int(min(L["y0"], R["y0"]))), min(H, int(max(L["y1"], R["y1"])))
                if ix1 > ix0 and iy1 > iy0:
                    inner = gray[iy0:iy1, ix0:ix1] < 170
                    if float(inner.mean()) > 0.08:
                        continue
                p_box = [min(L["x0"], R["x0"]), min(L["y0"], R["y0"]),
                         max(L["x1"], R["x1"]), max(L["y1"], R["y1"])]
                pyc = 0.5 * (p_box[1] + p_box[3])
                # Pair quality: prefer tighter vertical alignment and typical bracket spacing
                q_score = abs(L["yc"] - R["yc"]) + 0.1 * abs(igap - 1.2 * fnt)
                pair_cands.append((q_score, L, R, p_box, pyc))

        pair_cands.sort(key=lambda x: x[0])
        used_s: set[str] = set()
        pairs = []
        for (_qs, L, R, p_box, pyc) in pair_cands:
            if L["bid"] in used_s or R["bid"] in used_s:
                continue
            used_s.add(L["bid"])
            used_s.add(R["bid"])
            pairs.append((L, R, p_box, pyc))

        # For each pair find its best left-side retained text anchor among all questions.
        # Filter eligibility BEFORE minimizing cost so a closer-in-x lower row (e.g. an option
        # line below the stem) cannot steal best_cost and then fail the vertical gate.
        max_dy = max(18.0, 1.3 * fnt)
        max_dx = max(300.0, 20.0 * fnt)
        anchor_cands = []
        for L, R, p_box, pyc in pairs:
            px0 = p_box[0]
            for qi, mp in text_by_qi_page.items():
                tbs = mp.get(pg) or []
                best_cost = None
                for kb in tbs:
                    if kb["x1"] > px0 + max(4.0, 0.3 * fnt):
                        continue  # anchor must lie on the left of the bracket
                    dy = max(0.0, float(kb["y0"]) - pyc, pyc - float(kb["y1"]))
                    dx = max(0.0, px0 - float(kb["x1"]))
                    if dy > max_dy or dx > max_dx:
                        continue
                    cost = 2.0 * dy + 0.25 * dx
                    if best_cost is None or cost < best_cost:
                        best_cost = cost
                if best_cost is not None:
                    anchor_cands.append((best_cost, qi, L["bid"], R["bid"], pyc))

        anchor_cands.sort(key=lambda x: (x[0], x[2]))
        claimed_pairs: set[tuple[str, str]] = set()
        claimed_qi_yc: dict[int, list[float]] = {}
        for (_cost, qi, bid_l, bid_r, pyc) in anchor_cands:
            key = (bid_l, bid_r)
            if key in claimed_pairs:
                continue
            # One location per question: never give a question two distinct vertical bracket pairs.
            prev_ycs = claimed_qi_yc.get(qi, [])
            if any(abs(prev_y - pyc) > max(12.0, 1.2 * fnt) for prev_y in prev_ycs):
                continue
            claimed_pairs.add(key)
            claimed_qi_yc.setdefault(qi, []).append(pyc)
            out.setdefault(qi, set()).update((bid_l, bid_r))
    return out


def _rehome_cross_column_orphan_options(*, final_owner: dict[str, int | None],
                                        final_blocks: dict[int, list[str]],
                                        by_id: dict[str, dict], page_number_ids: set[str],
                                        pages: dict) -> tuple[dict[int, list[str]], dict[str, int], int]:
    """Deterministic rehoming for cross-column option rows left unowned after clean rejection.

    General physical-layout axiom (0 API):
      A single-choice question has ONE option group. When an option group ``grp`` is left
      completely unowned (e.g. grouping attached it to the next question Q_below which
      correctly rejected it in VLM clean), and:
        1) ``grp`` sits near the top of its column flow and Q_below (the question whose stem
           immediately follows ``grp`` in the same column) already owns ANOTHER option group
           below its own stem -> ``grp`` cannot belong to Q_below;
        2) tracing backwards in physical reading order (page -> column left-to-right -> y),
           the immediately preceding question Q_prev ends near the bottom of the previous
           column and currently owns NO option group;
      then ``grp`` is the cross-column continuation of Q_prev's options, and is returned to Q_prev.
    """
    if not final_blocks:
        return final_blocks, {}, 0
    font_of = lambda pg: float(pages[int(pg)].font) if int(pg) in pages else 16.0
    groups = _find_option_row_groups(by_id, page_number_ids, font_of)
    if not groups:
        return final_blocks, {}, 0

    # Identify all option-group ids owned by each question from current final_owner.
    owned_groups_by_qi: dict[int, list[dict]] = {qi: [] for qi in final_blocks}
    for grp in groups:
        owners_here = {final_owner.get(bid) for bid in grp["label_bids"]}
        owners_here.discard(None)
        if len(owners_here) == 1:
            oq = next(iter(owners_here))
            owned_groups_by_qi.setdefault(oq, []).append(grp)

    # Build column bands per page via vertical whitespace corridor projection on ink
    # (standard layout analysis: true column gutters are tall, narrow-free vertical white
    # corridors; option-to-option horizontal gaps only span one line height so they never
    # qualify as full-height gutters). Columns are ordered left-to-right.
    col_bands_by_page: dict[int, list[list[float]]] = {}
    for pg, pctx in pages.items():
        Hp, Wp = int(pctx.H), int(pctx.W)
        y0m, y1m = int(0.10 * Hp), int(0.90 * Hp)
        if y1m <= y0m:
            col_bands_by_page[int(pg)] = [[0.0, float(Wp)]]
            continue
        band_ink = (pctx.ink[y0m:y1m, :] > 0).sum(axis=0)
        max_col_ink = max(3.0, 0.015 * (y1m - y0m))
        min_gutter_w = max(16.0, 1.0 * float(pctx.font))
        gutters = []
        run_s = None
        for x in range(Wp):
            if band_ink[x] <= max_col_ink:
                if run_s is None:
                    run_s = x
            else:
                if run_s is not None and (x - run_s) >= min_gutter_w:
                    gutters.append((run_s, x))
                run_s = None
        if run_s is not None and (Wp - run_s) >= min_gutter_w:
            gutters.append((run_s, Wp))
        # Keep only interior gutters (not page margins) and non-overlapping separated corridors
        interior_gutters = [g for g in gutters if g[0] > 0.04 * Wp and g[1] < 0.96 * Wp]
        bands = []
        cur_x = 0.0
        for g0, g1 in interior_gutters:
            if g0 - cur_x >= 0.08 * Wp:
                bands.append([cur_x, float(g0)])
                cur_x = float(g1)
        if float(Wp) - cur_x >= 0.08 * Wp or not bands:
            bands.append([cur_x, float(Wp)])
        col_bands_by_page[int(pg)] = bands

    def col_index(pg: int, xmid: float) -> int:
        bands = col_bands_by_page.get(pg) or [[0.0, 1000.0]]
        for i, (bx0, bx1) in enumerate(bands):
            if bx0 <= xmid <= bx1:
                return i
        # Fallback: nearest band by center distance
        best_i, best_d = 0, 1e18
        for i, (bx0, bx1) in enumerate(bands):
            d = abs(xmid - 0.5 * (bx0 + bx1))
            if d < best_d:
                best_d, best_i = d, i
        return best_i

    # Reading-order positions for each question's owned blocks (excluding answer brackets only).
    q_blocks_pos: dict[int, list[tuple[int, int, float, str]]] = {}
    for qi, bl in final_blocks.items():
        pos = []
        for bid in bl:
            b = by_id.get(bid)
            if not b or bid in page_number_ids or b.get("kind") != "text":
                continue
            pg = int(b["page"])
            cx = 0.5 * (b["x0"] + b["x1"])
            cy = 0.5 * (b["y0"] + b["y1"])
            pos.append((pg, col_index(pg, cx), cy, bid))
        q_blocks_pos[qi] = pos

    def q_last_reading_pos(qi: int):
        if not q_blocks_pos.get(qi):
            return None
        return max((pg, c, y) for pg, c, y, _ in q_blocks_pos[qi])

    updated_blocks = {qi: list(bl) for qi, bl in final_blocks.items()}
    moved_owner: dict[str, int] = {}
    n_rehomed = 0

    # Find stem anchor block per question among currently owned text blocks (for below-question detection).
    for grp in groups:
        lbls = grp["label_bids"]
        if not lbls:
            continue
        if any(final_owner.get(bid) is not None or bid in moved_owner for bid in lbls):
            continue  # only fully unclaimed option rows
        pg = grp["page"]
        gx0, gy0, gx1, gy1 = grp["gx0"], grp["gy0"], grp["gx1"], grp["gy1"]
        gcx, gcy = 0.5 * (gx0 + gx1), 0.5 * (gy0 + gy1)
        gci = col_index(pg, gcx)
        grp_pos = (pg, gci, gcy)

        # Condition 4: the question whose stem anchor is immediately BELOW grp in the SAME column
        # must already own another option group below its own stem (so grp is NOT its options).
        below_qi, below_qi_top = None, None
        for qi, pos_list in q_blocks_pos.items():
            for (bpg, bc, by_, bid) in pos_list:
                if bpg != pg or bc != gci:
                    continue
                b = by_id.get(bid)
                if not b:
                    continue
                t = str(b.get("text") or "")
                if not _STEM_NUM_LINE_RE.match(t):
                    continue
                # Stem must be below grp (allow tiny vertical overlap <= 0.3*font) and horizontally overlapping
                h_ov = min(b["x1"], gx1) - max(b["x0"], gx0)
                if h_ov <= 0:
                    continue
                v_below = b["y0"] - gy1
                if v_below >= -0.3 * grp["font"]:
                    if below_qi_top is None or b["y0"] < below_qi_top:
                        below_qi_top = b["y0"]
                        below_qi = qi
        if below_qi is None:
            continue
        # below_qi owns another option group located below its own stem anchor
        other_groups = [g for g in owned_groups_by_qi.get(below_qi, []) if g is not grp]
        has_own_other_option = False
        for og in other_groups:
            if og["page"] != pg:
                continue
            h_ov2 = min(og["gx1"], by_id[grp["label_bids"][0]]["x1"] + 500) - max(og["gx0"], gx0 - 100)
            # Must be below grp and horizontally overlapping below_qi stem area (same column flow)
            if og["gy0"] >= grp["gy1"] - 0.3 * grp["font"] and col_index(pg, 0.5 * (og["gx0"] + og["gx1"])) == gci:
                has_own_other_option = True
                break
        if not has_own_other_option:
            continue

        # Condition 2: immediate preceding question in reading order (ends on previous column, near bottom)
        cand_qi, cand_pos = None, None
        for qi, lp in ((q, q_last_reading_pos(q)) for q in final_blocks):
            if lp is None:
                continue
            if lp < grp_pos:
                if cand_pos is None or lp > cand_pos:
                    cand_pos, cand_qi = lp, qi
        if cand_qi is None or cand_pos is None:
            continue
        # Must not already own options
        if owned_groups_by_qi.get(cand_qi):
            continue
        # Must be on a strictly earlier column on the same page (classic cross-column option spillover)
        # or last column of previous page, and in the lower half of its column.
        if cand_pos[0] == pg and cand_pos[1] >= gci:
            continue
        if cand_pos[0] == pg - 1:
            nbands_prev = len(col_bands_by_page.get(cand_pos[0]) or [[0]])
            if cand_pos[1] < nbands_prev - 1:
                continue
        elif cand_pos[0] != pg:
            continue
        pctx = pages.get(pg)
        page_h = float(pctx.H) if pctx is not None else 1132.0
        if cand_pos[2] < 0.45 * page_h:
            continue

        # All 4 geometric/reading-order axioms satisfied -> return unowned members of grp to Q_prev.
        target_bids = [bid for bid in grp["member_bids"]
                       if final_owner.get(bid) is None and bid not in moved_owner]
        for bid in target_bids:
            final_owner[bid] = cand_qi
            moved_owner[bid] = cand_qi
            if bid not in updated_blocks.setdefault(cand_qi, []):
                updated_blocks[cand_qi].append(bid)
            q_blocks_pos.setdefault(cand_qi, []).append((
                int(by_id[bid]["page"]), col_index(int(by_id[bid]["page"]), 0.5 * (by_id[bid]["x0"] + by_id[bid]["x1"])),
                0.5 * (by_id[bid]["y0"] + by_id[bid]["y1"]), bid))
        owned_groups_by_qi.setdefault(cand_qi, []).append(grp)
        n_rehomed += len(target_bids)

    return updated_blocks, moved_owner, n_rehomed


_STEM_NUM_LINE_RE = re.compile(r"^\s*\d{1,3}\s*[\.、．](?!\d)")


def build_final_delivery(*, states: list[dict], blocks: list[dict], by_id: dict[str, dict],
                         page_number_ids: set[str], pages: dict, base_imgs: dict,
                         final_owner: dict[str, int | None], final_blocks: dict[int, list[str]],
                         pe, cc, make_fragments, block_trace: dict[str, dict] | None = None,
                         rescue_owner: dict[str, int] | None = None) -> tuple[list[dict], list[dict], dict]:
    """Rebuild per-question fragments and crops from unique final ownership."""
    block_trace = dict(block_trace or {})
    # General cross-column orphan option rehoming (pure geometry, 0 API; mutates a local copy).
    final_owner = dict(final_owner)
    final_blocks, rehomed_bids, n_rehomed_opt = _rehome_cross_column_orphan_options(
        final_owner=final_owner, final_blocks=final_blocks, by_id=by_id,
        page_number_ids=page_number_ids, pages=pages,
    )
    for bid, tqi in rehomed_bids.items():
        bt = dict(block_trace.get(bid) or {})
        bt["final_owner_qi"] = tqi
        bt["rehome_reason"] = "cross_column_unclaimed_option_returned"
        block_trace[bid] = bt

    # Cross-column / far-body stray figure ownership reassignment (general geometry, 0 API):
    # When a figure block owned by qi in the ledger is horizontally far from qi's main text lines
    # (width >= 6*font), yet horizontally overlaps and vertically hugs another question qj's kept
    # text line (and qj's clean did NOT explicitly delete this figure block), it physically belongs
    # to qj's local line band (misassigned by grouping, unseen by qj's clean). Reassign its ledger
    # ownership to qj so neither question loses or gains foreign frame span.
    clean_removed_by_qi: dict[int, set[str]] = {}
    for _st in states:
        _qobj = _st.get("q") or {}
        _qid = _qobj.get("id")
        if isinstance(_qid, int):
            clean_removed_by_qi[_qid] = set((_st.get("rec") or {}).get("removed") or [])
    tboxes_map_init: dict[int, dict[int, list[list[float]]]] = {}
    for qj, bl in final_blocks.items():
        for bid in bl:
            bb = by_id.get(bid)
            if bb and bb.get("kind") == "text" and bid not in page_number_ids:
                tboxes_map_init.setdefault(qj, {}).setdefault(int(bb["page"]), []).append(
                    [float(bb["x0"]), float(bb["y0"]), float(bb["x1"]), float(bb["y1"])])
    main_tboxes_by_qi_pg: dict[int, dict[int, list[list[float]]]] = {}
    for qj, mp in tboxes_map_init.items():
        for pg, blist in mp.items():
            fnt_p = float(pages[pg].font)
            ml = [t for t in blist if (t[2] - t[0]) >= 6.0 * fnt_p]
            main_tboxes_by_qi_pg.setdefault(qj, {})[pg] = ml or blist

    fig_reassigned: dict[str, int] = {}
    for fb_bid in sorted(list(final_owner.keys()), key=_bid_sort_key):
        qi_own = final_owner.get(fb_bid)
        fb = by_id.get(fb_bid)
        if qi_own is None or not fb or fb.get("kind") != "figure" or fb_bid in page_number_ids:
            continue
        pg_f = int(fb["page"])
        own_main = main_tboxes_by_qi_pg.get(qi_own, {}).get(pg_f, [])
        if not own_main:
            continue
        font_f = float(pages[pg_f].font)
        # Keep a figure that sits in the same physical line band as ANY retained text block of its
        # owner (e.g. option rows / short formula lines spilled into a neighbouring column). Using
        # only the wide main-stem lines made denominators hugging those option lines look "far from
        # own body" and let the question right below steal them.
        own_text_all = tboxes_map_init.get(qi_own, {}).get(pg_f, [])
        hugs_own_text = False
        for t in own_text_all:
            xov_t = min(fb["x1"], t[2]) - max(fb["x0"], t[0])
            if xov_t <= 0:
                continue
            vgap_t = max(0.0, max(t[1] - fb["y1"], fb["y0"] - t[3]))
            if vgap_t <= max(24.0, 1.6 * font_f):
                hugs_own_text = True
                break
        if hugs_own_text:
            continue
        h_ov_own = max(min(fb["x1"], t[2]) - max(fb["x0"], t[0]) for t in own_main)
        h_gap_own = min(max(0.0, max(t[0] - fb["x1"], fb["x0"] - t[2])) for t in own_main)
        if h_ov_own > 0 or h_gap_own <= max(36.0, 2.4 * font_f):
            continue  # close to / overlapping own main body -> keep
        # Find a single best other-question text line it horizontally overlaps & hugs.
        best_qj, best_vgap = None, None
        for qj, mp in tboxes_map_init.items():
            if qj == qi_own or fb_bid in clean_removed_by_qi.get(qj, set()):
                continue
            for tb in mp.get(pg_f, []):
                xov = min(fb["x1"], tb[2]) - max(fb["x0"], tb[0])
                if xov < 0.5 * min(fb["x1"] - fb["x0"], tb[2] - tb[0]):
                    continue
                vgap = max(0.0, max(tb[1] - fb["y1"], fb["y0"] - tb[3]))
                if vgap <= max(24.0, 1.6 * font_f):
                    if best_vgap is None or vgap < best_vgap:
                        best_vgap, best_qj = vgap, qj
        if best_qj is not None:
            final_owner[fb_bid] = best_qj
            fig_reassigned[fb_bid] = best_qj
            final_blocks[qi_own] = [x for x in final_blocks.get(qi_own, []) if x != fb_bid]
            final_blocks.setdefault(best_qj, [])
            if fb_bid not in final_blocks[best_qj]:
                final_blocks[best_qj].append(fb_bid)
            bt_f = dict(block_trace.get(fb_bid) or {})
            bt_f["final_owner_qi"] = best_qj
            bt_f["rehome_reason"] = f"stray_figure_reassigned_from_q{qi_own}_to_q{best_qj}"
            block_trace[fb_bid] = bt_f

    # Shell-text / displaced-ink binding (general geometry, 0 API):
    # Sometimes OCR returns a text block whose bbox is vertically shifted off its own glyph ink
    # (leaving an almost empty box with <4.5% ink density), while its real stroke ink right next to
    # it (vertically adjacent, horizontally center-aligned) is emitted as separate dense figure
    # fragments. Grouping/clean then keep the empty text label for question A but assign the actual
    # glyph-carrying figure fragments to neighbor B -- causing A's strokes to be erased as B's.
    # Bind such ink-carrying figure blocks to the text block's owner when B has no own retained text
    # line overlapping that physical ink band.
    shell_bound_keep: dict[int, set[str]] = {}
    for tb in blocks:
        if tb.get("kind") != "text" or tb["id"] in page_number_ids:
            continue
        tid = tb["id"]
        qi_t = final_owner.get(tid)
        if qi_t is None or tid in clean_removed_by_qi.get(qi_t, set()):
            continue
        pg_t = int(tb["page"])
        ctx_t = pages.get(pg_t)
        if ctx_t is None:
            continue
        font_t = float(ctx_t.font)
        ink_mat = ctx_t.ink
        Ht, Wt = ink_mat.shape

        def _dens(bx0: int, by0: int, bx1: int, by1: int) -> float:
            ix0, iy0 = max(0, min(Wt, int(bx0))), max(0, min(Ht, int(by0)))
            ix1, iy1 = max(0, min(Wt, int(bx1))), max(0, min(Ht, int(by1)))
            if ix1 <= ix0 or iy1 <= iy0:
                return 0.0
            return float(ink_mat[iy0:iy1, ix0:ix1].mean())

        w_t = tb["x1"] - tb["x0"]
        d_t = _dens(tb["x0"], tb["y0"], tb["x1"], tb["y1"])
        if d_t >= 0.045 or w_t < 0.8 * font_t:
            continue
        cx_t = 0.5 * (tb["x0"] + tb["x1"])
        for fb in blocks:
            if fb.get("kind") != "figure" or fb["id"] in page_number_ids:
                continue
            if int(fb["page"]) != pg_t:
                continue
            fid = fb["id"]
            w_f = fb["x1"] - fb["x0"]
            h_f = fb["y1"] - fb["y0"]
            if w_f < 1.0 * font_t or h_f > 1.8 * font_t:
                continue
            xov = min(tb["x1"], fb["x1"]) - max(tb["x0"], fb["x0"])
            if xov < 0.6 * min(w_t, w_f):
                continue
            cx_f = 0.5 * (fb["x0"] + fb["x1"])
            if abs(cx_f - cx_t) > 0.25 * w_t:
                continue
            vgap_down = fb["y0"] - tb["y1"]
            vgap_up = tb["y0"] - fb["y1"]
            vgap = min(vgap_down if vgap_down >= -0.2 * font_t else 1e9,
                       vgap_up if vgap_up >= -0.2 * font_t else 1e9)
            if vgap > max(12.0, 0.65 * font_t):
                continue
            d_f = _dens(fb["x0"], fb["y0"], fb["x1"], fb["y1"])
            if d_f < max(0.08, 3.0 * d_t):
                continue
            qj = final_owner.get(fid)
            if qj is not None and qj != qi_t:
                # Refuse to steal if the current owner qj has its own retained text line sitting
                # inside this same physical ink band (overlapping both vertically and horizontally).
                qj_has_text_here = False
                for cbid in final_blocks.get(qj, []):
                    cb = by_id.get(cbid)
                    if not cb or cb.get("kind") != "text" or int(cb["page"]) != pg_t:
                        continue
                    if cbid in clean_removed_by_qi.get(qj, set()):
                        continue
                    yov_c = min(cb["y1"], fb["y1"]) - max(cb["y0"], fb["y0"])
                    xov_c = min(cb["x1"], fb["x1"]) - max(cb["x0"], fb["x0"])
                    if yov_c >= 0.5 * max(1, h_f) and xov_c >= 0.3 * max(1, w_f):
                        qj_has_text_here = True
                        break
                if qj_has_text_here:
                    continue
            # Bind fid to qi_t
            qj_old = final_owner.get(fid)
            if qj_old is not None and fid in final_blocks.get(qj_old, []):
                final_blocks[qj_old] = [x for x in final_blocks[qj_old] if x != fid]
            final_owner[fid] = qi_t
            lst_t = final_blocks.setdefault(qi_t, [])
            if fid not in lst_t:
                lst_t.append(fid)
            shell_bound_keep.setdefault(qi_t, set()).add(fid)
            bt_s = dict(block_trace.get(fid) or {})
            bt_s["final_owner_qi"] = qi_t
            bt_s["rehome_reason"] = f"shell_text_ink_partner_bound_from_q{qj_old}"
            block_trace[fid] = bt_s

    # G1: Narrow bracket-stroke figure fragments (e.g. detached '(' or ')' strokes emitted as
    # column corridor. If such a narrow fragment is separated by a blank corridor from its current
    # owner qi's retained text blocks, hand it to the nearest question on its OWN corridor side
    # whose text line overlaps (or sits immediately next to) the bracket's vertical band.
    n_qs_total = len(states)
    for pg_g1, ctx_g1 in pages.items():
        ink_g = ctx_g1.ink
        Hg, Wg = ink_g.shape
        font_g = float(ctx_g1.font)
        y_lo_g, y_hi_g = int(0.12 * Hg), int(0.92 * Hg)
        if y_hi_g <= y_lo_g:
            continue
        col_cnt = ink_g[y_lo_g:y_hi_g].sum(axis=0)
        is_blank_col = col_cnt <= 2
        corridors: list[tuple[int, int]] = []
        c_start = None
        min_corr_w = max(8.0, 0.45 * font_g)
        for xx in range(Wg):
            if is_blank_col[xx] and c_start is None:
                c_start = xx
            elif not is_blank_col[xx] and c_start is not None:
                if xx - c_start >= min_corr_w:
                    corridors.append((c_start, xx))
                c_start = None
        if c_start is not None and Wg - c_start >= min_corr_w:
            corridors.append((c_start, Wg))
        if not corridors:
            continue

        for fb in blocks:
            if fb.get("kind") != "figure" or fb["id"] in page_number_ids or int(fb["page"]) != int(pg_g1):
                continue
            fid = fb["id"]
            fw = fb["x1"] - fb["x0"]
            fh = fb["y1"] - fb["y0"]
            if fw > max(6.0, 0.35 * font_g) or fh < 0.35 * font_g or fh > 1.6 * font_g:
                continue
            qi_cur = final_owner.get(fid)
            if qi_cur is None:
                continue
            cur_txts = [
                by_id[x] for x in final_blocks.get(qi_cur, [])
                if x in by_id and by_id[x].get("kind") == "text" and int(by_id[x].get("page")) == int(pg_g1)
            ]
            if not cur_txts:
                continue
            for gx0, gx1 in corridors:
                fb_left_side = (fb["x1"] <= gx0 + 2) and all(t["x0"] >= gx1 - 2 for t in cur_txts)
                fb_right_side = (fb["x0"] >= gx1 - 2) and all(t["x1"] <= gx0 + 2 for t in cur_txts)
                if not (fb_left_side or fb_right_side):
                    continue
                best_qj, best_score = None, 1e18
                for qj in range(1, n_qs_total + 1):
                    if qj == qi_cur:
                        continue
                    cand_t = []
                    for cbid in final_blocks.get(qj, []):
                        cb = by_id.get(cbid)
                        if not cb or cb.get("kind") != "text" or int(cb.get("page")) != int(pg_g1):
                            continue
                        if cbid in clean_removed_by_qi.get(qj, set()):
                            continue
                        if fb_left_side and cb["x1"] > gx0 + 4:
                            continue
                        if fb_right_side and cb["x0"] < gx1 - 4:
                            continue
                        yov = min(cb["y1"], fb["y1"]) - max(cb["y0"], fb["y0"])
                        vg = max(0.0, max(fb["y0"] - cb["y1"], cb["y0"] - fb["y1"]))
                        if yov <= 0 and vg > max(12.0, 0.7 * font_g):
                            continue
                        if fb_left_side:
                            hdist = max(0.0, fb["x0"] - cb["x1"])
                        else:
                            hdist = max(0.0, cb["x0"] - fb["x1"])
                        score = hdist + (0.0 if yov > 0 else 60.0 + 2.0 * vg)
                        cand_t.append(score)
                    if cand_t and min(cand_t) < best_score:
                        best_score = min(cand_t)
                        best_qj = qj
                if best_qj is not None:
                    if fid in final_blocks.get(qi_cur, []):
                        final_blocks[qi_cur] = [x for x in final_blocks[qi_cur] if x != fid]
                    lst_b = final_blocks.setdefault(best_qj, [])
                    if fid not in lst_b:
                        lst_b.append(fid)
                    final_owner[fid] = best_qj
                    shell_bound_keep.setdefault(best_qj, set()).add(fid)
                    bt_g = dict(block_trace.get(fid) or {})
                    bt_g["final_owner_qi"] = best_qj
                    bt_g["rehome_reason"] = f"bracket_stroke_corridor_reassigned_from_q{qi_cur}_to_q{best_qj}"
                    block_trace[fid] = bt_g
                break

    num_pages = len(base_imgs)
    shell_text_ids_global: set[str] = set()
    for b in blocks:
        if b.get("kind") != "text" or b["id"] in page_number_ids:
            continue
        ctx_s = pages.get(int(b["page"]))
        if ctx_s is None:
            continue
        iw_s, ih_s = ctx_s.ink.shape[1], ctx_s.ink.shape[0]
        ix0, iy0 = max(0, min(iw_s, int(b["x0"]))), max(0, min(ih_s, int(b["y0"])))
        ix1, iy1 = max(0, min(iw_s, int(b["x1"]))), max(0, min(ih_s, int(b["y1"])))
        if ix1 > ix0 and iy1 > iy0 and (b["x1"] - b["x0"]) >= 0.8 * float(ctx_s.font):
            area_s = max(1, (ix1 - ix0) * (iy1 - iy0))
            if float(ctx_s.ink[iy0:iy1, ix0:ix1].sum()) / float(area_s) < 0.045:
                shell_text_ids_global.add(b["id"])

    qs_out: list[dict] = []
    states_out: list[dict] = []
    delivery_trace: dict[str, dict] = {}
    # Retained text boxes per question for proximity-based ownership decisions (general geometry only).
    text_boxes_by_qi_page: dict[int, dict[int, list[list[float]]]] = {}
    for qj, bl in final_blocks.items():
        for bid in bl:
            bb = by_id.get(bid)
            if bb and bb.get("kind") == "text" and bid not in page_number_ids:
                m = text_boxes_by_qi_page.setdefault(qj, {}).setdefault(int(bb["page"]), [])
                m.append([float(bb["x0"]), float(bb["y0"]), float(bb["x1"]), float(bb["y1"])])

    block_trace = block_trace or {}
    rescue_owner = rescue_owner or {}
    bracket_extra_by_qi = _assign_orphan_answer_brackets(
        final_blocks=final_blocks, by_id=by_id, page_number_ids=page_number_ids,
        final_owner=final_owner, pages=pages,
    )

    for qi, st in enumerate(states, 1):
        q = st["q"]
        rec = st["rec"]
        S = list(final_blocks.get(qi, []))
        S_set = set(S)
        clean_removed = set(rec.get("removed") or []) - shell_bound_keep.get(qi, set())

        # Rule-grouping rescue blocks assigned to other questions (same semantics as pre-clean frags).
        foreign_ids = {mid for mid, oqi in rescue_owner.items() if oqi != qi}
        rescue_ids_this = set(st.get("rescue_ids") or ()) & S_set

        # Build support_blocks for bbox geometry:
        #   S (final owned blocks) + unremoved figure fragments sitting in the SAME physical
        #   line band as S (vertical overlap or tiny gap <= max(6, 0.45*font)), so shrinking
        #   the box never cuts off fractions / radicals / braces hugging kept text lines.
        bracket_extra_ids = bracket_extra_by_qi.get(qi, set())
        support_set = set(S_set) | bracket_extra_ids
        min_sy0 = min((by_id[bid]["y0"] for bid in S if bid in by_id), default=None)
        max_sy1 = max((by_id[bid]["y1"] for bid in S if bid in by_id), default=None)
        max_band_gap_ratio = 0.45
        own_text_boxes_map = text_boxes_by_qi_page.get(qi, {})
        other_text_boxes_map: dict[int, list[list[float]]] = {}
        for qj, mp in text_boxes_by_qi_page.items():
            if qj == qi:
                continue
            for pg, blist in mp.items():
                other_text_boxes_map.setdefault(pg, []).extend(blist)

        # Cross-column stray figure guard (support anchors only): a figure block wrongly grouped
        # into S that is horizontally far outside this question's text body AND sits horizontally
        # inside / right next to ANOTHER question's text line must not stretch this question's frame
        # across columns. Never removes real figures adjacent to our own text.
        dropped_stray_figs: list[str] = []
        for sid in list(support_set):
            sb = by_id.get(sid)
            if not sb or sb.get("kind") != "figure" or sid in bracket_extra_ids:
                continue
            pg_s = int(sb["page"])
            font_s = float(pages[pg_s].font)
            # Measure main horizontal text body using line-level blocks (width >= 6*font) so a
            # single far-right answer bracket "( )" near the gutter does not mask cross-column drift.
            own_t_all = own_text_boxes_map.get(pg_s, [])
            own_t = [t for t in own_t_all if (t[2] - t[0]) >= 6.0 * font_s] or own_t_all
            if not own_t:
                continue
            # Zero horizontal overlap with main body AND clear separation from main body right/left edges.
            h_ov_any = max(min(sb["x1"], t[2]) - max(sb["x0"], t[0]) for t in own_t)
            h_gap_min = min(max(0.0, max(t[0] - sb["x1"], sb["x0"] - t[2])) for t in own_t)
            if h_ov_any > 0 or h_gap_min <= max(36.0, 2.4 * font_s):
                continue  # horizontally overlapping/adjacent to our main text -> keep
            # Check whether it hugs another question's retained text line horizontally and vertically.
            hug_other = False
            for qj, mp in text_boxes_by_qi_page.items():
                if qj == qi:
                    continue
                for tb in mp.get(pg_s, []):
                    xov = min(sb["x1"], tb[2]) - max(sb["x0"], tb[0])
                    if xov < 0.3 * min(sb["x1"] - sb["x0"], tb[2] - tb[0]):
                        continue
                    vgap = max(0.0, max(tb[1] - sb["y1"], sb["y0"] - tb[3]))
                    if vgap <= max(24.0, 1.6 * font_s):
                        hug_other = True
                        break
                if hug_other:
                    break
            if hug_other:
                support_set.discard(sid)
                dropped_stray_figs.append(sid)

        def _min_vgap(box, boxes_on_page, pg):
            return _vband_dist(box, boxes_on_page, pages[pg].font)

        for b in blocks:
            bid = b["id"]
            if bid in page_number_ids or bid in support_set or b.get("kind") != "figure":
                continue
            if bid in clean_removed:
                continue
            # Only attach blocks owned by this question (formula part retained) or unowned orphans.
            # Never pull a block owned by another question into this question's frame envelope.
            if final_owner.get(bid) not in (None, qi):
                continue
            font_b = pages[b["page"]].font
            # Only small formula-row components (numerator/denominator/radical/brace segment).
            if (b["y1"] - b["y0"]) > max(30.0, 2.5 * font_b) or (b["x1"] - b["x0"]) > 30.0 * font_b:
                continue
            in_initial_view = False
            for f in st["frags"]:
                fb = f["bbox"]
                if b["page"] == f["page"] and not (b["x1"] <= fb[0] or b["x0"] >= fb[2] or b["y1"] <= fb[1] or b["y0"] >= fb[3]):
                    in_initial_view = True
                    break
            # Orphan unowned formula fragments may lie outside initial clean view (missed by grouping);
            # allow them if they hug our S line-band and are closer to us than to other questions' text.
            if not in_initial_view and final_owner.get(bid) is not None:
                continue
            pg_b = b["page"]
            s_boxes_pg = []
            for sid in S:
                sb = by_id.get(sid)
                if sb and sb.get("page") == pg_b:
                    s_boxes_pg.append([float(sb["x0"]), float(sb["y0"]), float(sb["x1"]), float(sb["y1"])])
            own_t_pg = own_text_boxes_map.get(pg_b, [])
            other_t_pg = other_text_boxes_map.get(pg_b, [])
            b_box = [float(b["x0"]), float(b["y0"]), float(b["x1"]), float(b["y1"])]
            d_self_text = _min_vgap(b_box, own_t_pg, pg_b) if own_t_pg else _min_vgap(b_box, s_boxes_pg, pg_b)
            d_other_text = _min_vgap(b_box, other_t_pg, pg_b)
            if d_self_text is None or (d_other_text is not None and d_other_text < d_self_text - 1.0):
                continue
            for sid in S:
                sb = by_id.get(sid)
                if not sb or sb.get("page") != b["page"]:
                    continue
                font_ref = pages[b["page"]].font
                gap_tol = max(6.0, max_band_gap_ratio * font_ref)
                v_overlap_or_gap = (min(b["y1"], sb["y1"]) - max(b["y0"], sb["y0"]) >= -gap_tol)
                h_overlap = (min(b["x1"], sb["x1"]) - max(b["x0"], sb["x0"]) > 0)
                if v_overlap_or_gap and h_overlap:
                    support_set.add(bid)
                    break

        # Ensure union envelope of S is respected (compute global S y-band per page for dangling check).
        s_band_by_page: dict[int, list[float]] = {}
        for bid in S:
            sb = by_id.get(bid)
            if sb:
                pg = int(sb["page"])
                r = s_band_by_page.setdefault(pg, [float(sb["y0"]), float(sb["y1"])])
                r[0] = min(r[0], float(sb["y0"]))
                r[1] = max(r[1], float(sb["y1"]))

        # Decide explicit erase set BEFORE computing frags (used to filter any support noise).
        # A block belongs to erase_set ONLY with clear exclusion evidence:
        #  (a) clean explicitly removed it on this question;
        #  (b) formal ownership resolution moved it to another question (transfer/adopt/arbiter decision);
        #  (c) it is a dangling non-body figure block outside S's vertical band with clear separation
        #      (never a text block -> never overrides clean's decision to keep text).
        cand_erase: set[str] = set()
        erase_reason_map: dict[str, str] = {}
        for b in blocks:
            bid = b["id"]
            if bid in page_number_ids or bid in support_set:
                continue
            # Must intersect initial frags to be relevant to this canvas at all.
            if not any(b["page"] == f["page"] and not (b["x1"] <= f["bbox"][0] or b["x0"] >= f["bbox"][2]
                        or b["y1"] <= f["bbox"][1] or b["y0"] >= f["bbox"][3]) for f in st["frags"]):
                continue
            if bid in clean_removed:
                cand_erase.add(bid)
                erase_reason_map[bid] = "clean_remove"
                continue
            bt = block_trace.get(bid) or {}
            chg_reason = bt.get("reason", "")
            fo = final_owner.get(bid)
            if fo is not None and fo != qi and chg_reason in (
                "transfer_owner_removed_adopter_claimed", "adopt_unassigned_block",
                "option_row_coherence_reassigned",
                "arbiter_decided", "arbiter_decided_fallback_fill", "arbiter_fallback_no_response",
            ):
                cand_erase.add(bid)
                erase_reason_map[bid] = "ownership_reassigned"
                continue
            font_d = pages[b["page"]].font
            is_small_fig = (b.get("kind") == "figure") and ((b["y1"] - b["y0"]) <= max(30.0, 2.5 * font_d))
            if is_small_fig and b.get("page") in s_band_by_page:
                band = s_band_by_page[b["page"]]
                font_ref = font_d
                sep_tol = max(6.0, 0.45 * font_ref)
                above_gap = band[0] - float(b["y1"])
                below_gap = float(b["y0"]) - band[1]
                # Completely outside S vertical band on this page and separated by clear whitespace.
                # Do NOT treat blocks that are still claimed by this question (adopted) as dangling.
                if bid not in (rec.get("adopted") or []) and (above_gap > sep_tol or below_gap > sep_tol):
                    cand_erase.add(bid)
                    erase_reason_map[bid] = "dangling_figure_outside_body"

        def _compute_frags(sset):
            sel = [by_id[bid] for bid in sorted(sset, key=lambda x: _bid_sort_key(x))]
            if not sel:
                return [dict(page=f["page"], column=f["column"], bbox=list(f["bbox"])) for f in st["frags"]]
            # Figure blocks bound to another question via shell-text/ink partner binding must act as
            # physical ink fences so this question's envelope cannot expand across them just because
            # their paired text label's OCR box was vertically displaced.
            shell_fence_ids = {
                fid for fid_set in shell_bound_keep.values() for fid in fid_set
            }
            # Diagram-scale figure blocks owned by OTHER questions are physical ink walls: the
            # expansion envelope must stop at their ink bounds instead of cutting into a neighbour's
            # diagram annotations (e.g. a vertex label sitting at the bottom edge of its graph).
            # Small formula fragments (braces / fraction bars) stay non-blocking for recall.
            diagram_fence_ids: set[str] = set()
            for fbid_f, fo_f in final_owner.items():
                if fo_f is None or fo_f == qi or fbid_f in sset:
                    continue
                fbb = by_id.get(fbid_f)
                if not fbb or fbb.get("kind") != "figure" or fbid_f in page_number_ids:
                    continue
                fpg = int(fbb["page"])
                if fpg not in pages:
                    continue
                fnt_f = float(getattr(pages[fpg], "font", None) or 16.0)
                if ((fbb["x1"] - fbb["x0"]) >= 3.0 * fnt_f
                        and (fbb["y1"] - fbb["y0"]) >= 1.2 * fnt_f):
                    diagram_fence_ids.add(fbid_f)
            fm = make_fragments(
                sel, pages, pe, page_number_ids, all_blocks=blocks,
                rescue_ids=rescue_ids_this - cand_erase,
                foreign_ids=(foreign_ids - sset) | ((shell_fence_ids - sset) & set(final_owner.keys()))
                             | (diagram_fence_ids - sset),
            )
            return [dict(page=f["page"], column=f["column"], bbox=f["bbox"]) for f in fm]

        # Frame-anchor filter (only affects bounding-box geometry input to _compute_frags; leaves
        # support_set / keep_ids / erase bookkeeping untouched):
        # exclude narrow stray figure specks hanging diagonally above/below our text with negligible
        # (<0.25*font) horizontal overlap and clear vertical separation (>0.55*font) -- these are
        # residual specks in a neighbor's line, not our figure/formula, and drag cluster bounds down.
        frag_anchor_set = set(support_set)
        own_s_text = [by_id[x] for x in support_set if x in by_id and by_id[x].get("kind") == "text"]
        if own_s_text:
            for x in list(frag_anchor_set):
                b = by_id.get(x)
                if not b or b.get("kind") != "figure" or x in bracket_extra_ids:
                    continue
                font_b = pages[int(b["page"])].font
                same_pg_t = [t for t in own_s_text if int(t["page"]) == int(b["page"])]
                if not same_pg_t:
                    continue
                bw = b["x1"] - b["x0"]
                if bw > max(12.0, 0.7 * font_b):
                    continue
                diagonal_speck = True
                for t in same_pg_t:
                    xov = min(b["x1"], t["x1"]) - max(b["x0"], t["x0"])
                    vg = max(0.0, max(b["y0"] - t["y1"], t["y0"] - b["y1"]))
                    if xov > max(4.0, 0.25 * font_b) or vg <= max(10.0, 0.55 * font_b):
                        diagonal_speck = False
                        break
                if diagonal_speck:
                    frag_anchor_set.discard(x)

        frags = _compute_frags(frag_anchor_set)
        if bracket_extra_ids:
            # Safety invariant: attaching answer brackets may widen the box horizontally to
            # include the brackets, but must NOT push its top/bottom edge down/up into a
            # neighbouring question. Revert to non-bracket geometry if vertical growth is large.
            base_frags = _compute_frags(frag_anchor_set - bracket_extra_ids)

            def _page_y_bounds(fl):
                by_p = {}
                for f in fl:
                    pg_f = int(f["page"])
                    y0f, y1f = float(f["bbox"][1]), float(f["bbox"][3])
                    if pg_f not in by_p:
                        by_p[pg_f] = [y0f, y1f]
                    else:
                        by_p[pg_f][0] = min(by_p[pg_f][0], y0f)
                        by_p[pg_f][1] = max(by_p[pg_f][1], y1f)
                return by_p

            b_yb = _page_y_bounds(base_frags)
            n_yb = _page_y_bounds(frags)
            vertical_violation = False
            for pg_f, (by0f, by1f) in b_yb.items():
                if pg_f in n_yb:
                    fnt_f = float(getattr(pages.get(pg_f), "font", None) or 16.0)
                    tol_y = max(8.0, 0.6 * fnt_f)
                    ny0f, ny1f = n_yb[pg_f]
                    if ny0f < by0f - tol_y or ny1f > by1f + tol_y:
                        vertical_violation = True
                        break
            if vertical_violation:
                support_set -= bracket_extra_ids
                bracket_extra_ids = set()
                frags = base_frags

        # Cut-line stroke continuity guard (runs after bracket safety guard, before erase masks):
        # never slice through the bottom/top 1-4px tail of a stroke whose majority (>=50%) already lies
        # inside this fragment AND is not a neighbor-owned text block / VLM-removed block. Only nudge
        # the cut line by the tiny overhang of that already-included stroke, never across open gaps
        # into new objects and never past any neighbor text block's box edge.
        _owners_cache: dict[int, tuple[Any, Any, Any]] = {}
        for f in frags:
            pg_f = int(f["page"])
            ctx_f = pages[pg_f]
            if pg_f not in _owners_cache:
                _lab_f, _st_f, _own_map_f = ctx_f.owners()
                _owners_cache[pg_f] = (_lab_f, _st_f, _own_map_f)
            _lab_f, _st_f, _own_map_f = _owners_cache[pg_f]
            font_f = float(ctx_f.font)
            max_over = max(5, int(round(0.3 * font_f)))
            x0, y0, x1, y1 = [int(v) for v in f["bbox"]]
            fx0 = max(0, x0)
            fx1 = min(ctx_f.W, x1)
            # Neighbor text block vertical fences overlapping this fragment's x span
            below_fence = float(ctx_f.H)
            above_fence = 0.0
            for bid_n, b_n in by_id.items():
                if int(b_n["page"]) != pg_f or b_n.get("kind") != "text":
                    continue
                is_own_n = bid_n in support_set and bid_n not in clean_removed
                if is_own_n:
                    continue
                xov_n = min(fx1, b_n["x1"]) - max(fx0, b_n["x0"])
                if xov_n <= 0.2 * min(fx1 - fx0, b_n["x1"] - b_n["x0"]):
                    continue
                if b_n["y0"] >= y1 - 1:
                    below_fence = min(below_fence, float(b_n["y0"]))
                if b_n["y1"] <= y0 + 1:
                    above_fence = max(above_fence, float(b_n["y1"]))

            def _stroke_ok(cid_n: int) -> bool:
                if cid_n == 0:
                    return False
                ow_n = _own_map_f.get(cid_n)
                if ow_n is not None:
                    if ow_n in clean_removed:
                        return False
                    if ow_n not in support_set and by_id.get(ow_n, {}).get("kind") == "text":
                        return False
                return True

            # Bottom overhang completion
            yb_start = max(y0 + 1, y1 - 2)
            yb_end = min(ctx_f.H, y1 + max_over + 1)
            if yb_end > yb_start and fx1 > fx0:
                sub = _lab_f[yb_start:yb_end, fx0:fx1]
                cand_ids = set(np.unique(sub[sub > 0]).tolist())
                best_b = y1
                for cid_n in cand_ids:
                    if not _stroke_ok(cid_n):
                        continue
                    bx, by, bw, bh, barea = [int(v) for v in _st_f[cid_n]]
                    if by >= y1 or by + bh <= y1:
                        continue
                    over_bot = (by + bh) - y1
                    if over_bot > max_over or (by + bh) > below_fence:
                        continue
                    comp_mask = (_lab_f[max(0, by):min(ctx_f.H, by + bh), max(0, bx):min(ctx_f.W, bx + bw)] == cid_n)
                    inside_mask = np.zeros_like(comp_mask)
                    iy0 = max(0, y0 - by)
                    iy1 = max(iy0, min(bh, y1 - by))
                    ix0 = max(0, fx0 - bx)
                    ix1 = max(ix0, min(bw, fx1 - bx))
                    inside_mask[iy0:iy1, ix0:ix1] = True
                    in_area = int(np.count_nonzero(comp_mask & inside_mask))
                    if barea > 0 and in_area >= 0.5 * barea:
                        best_b = max(best_b, by + bh)
                y1 = max(y1, min(best_b, int(below_fence)))

            # Top overhang completion
            yt_start = max(0, y0 - max_over - 1)
            yt_end = min(y1, y0 + 2)
            if yt_end > yt_start and fx1 > fx0:
                sub = _lab_f[yt_start:yt_end, fx0:fx1]
                cand_ids = set(np.unique(sub[sub > 0]).tolist())
                best_t = y0
                for cid_n in cand_ids:
                    if not _stroke_ok(cid_n):
                        continue
                    bx, by, bw, bh, barea = [int(v) for v in _st_f[cid_n]]
                    if by >= y0 or by + bh <= y0:
                        continue
                    over_top = y0 - by
                    if over_top > max_over or by < above_fence:
                        continue
                    comp_mask = (_lab_f[max(0, by):min(ctx_f.H, by + bh), max(0, bx):min(ctx_f.W, bx + bw)] == cid_n)
                    inside_mask = np.zeros_like(comp_mask)
                    iy0 = max(0, y0 - by)
                    iy1 = max(iy0, min(bh, y1 - by))
                    ix0 = max(0, fx0 - bx)
                    ix1 = max(ix0, min(bw, fx1 - bx))
                    inside_mask[iy0:iy1, ix0:ix1] = True
                    in_area = int(np.count_nonzero(comp_mask & inside_mask))
                    if barea > 0 and in_area >= 0.5 * barea:
                        best_t = min(best_t, by)
                y0 = min(y0, max(best_t, int(above_fence)))

            # Symmetric exclusion of shallow protrusions from OUTSIDE strokes (stroke center lies
            # outside this fragment, non-owned by us, and only dips <=max_over px into our box):
            # retract the cut line to that stroke's edge so we neither keep a severed neighbor tail
            # nor push the boundary into our own content.
            # Bottom shallow foreign protrusion -> pull y1 UP to its top row.
            ys_a, ys_b = max(y0, y1 - max_over), min(ctx_f.H, y1 + 1)
            if ys_b > ys_a and fx1 > fx0:
                sub = _lab_f[ys_a:ys_b, fx0:fx1]
                new_y1 = y1
                for cid_n in set(np.unique(sub[sub > 0]).tolist()):
                    ow_n = _own_map_f.get(cid_n)
                    if ow_n is not None and ow_n in support_set and ow_n not in clean_removed:
                        continue  # own retained stroke: never cut it away
                    bx, by, bw, bh, barea = [int(v) for v in _st_f[cid_n]]
                    if by <= y0 or by >= y1:
                        continue  # must start INSIDE our vertical span and dip below y1
                    cy_center = by + 0.5 * bh
                    dip = y1 - by
                    if cy_center > y1 and 0 < dip <= max_over and by >= max(0, y0 + 2):
                        new_y1 = min(new_y1, by)
                if new_y1 < y1:
                    y1 = max(y0 + 1, new_y1)

            # Top shallow foreign protrusion -> push y0 DOWN to its bottom row (exclusive end).
            ys_a, ys_b = max(0, y0 - 1), min(y1, y0 + max_over)
            if ys_b > ys_a and fx1 > fx0:
                sub = _lab_f[ys_a:ys_b, fx0:fx1]
                new_y0 = y0
                for cid_n in set(np.unique(sub[sub > 0]).tolist()):
                    ow_n = _own_map_f.get(cid_n)
                    if ow_n is not None and ow_n in support_set and ow_n not in clean_removed:
                        continue
                    bx, by, bw, bh, barea = [int(v) for v in _st_f[cid_n]]
                    cy_bot = by + bh
                    if cy_bot <= y0 or cy_bot >= y1:
                        continue  # must end INSIDE our vertical span and start above y0
                    cy_center = by + 0.5 * bh
                    dip = cy_bot - y0
                    if cy_center < y0 and 0 < dip <= max_over and cy_bot <= y1 - 2:
                        new_y0 = max(new_y0, cy_bot)
                if new_y0 > y0:
                    y0 = min(y1 - 1, new_y0)

            f["bbox"] = [x0, y0, x1, y1]

        # Pass all cand_erase blocks on pages present in frags to the mask builder;
        # _compute_precise_erase_mask intersects EACH CONNECTED COMPONENT (not the coarse
        # block bbox) with frags and clips final painting to frag_mask. This catches stroke
        # tails / shifted boxes belonging to erased blocks that reach inside final frags.
        frags_pages_set = {f["page"] for f in frags}
        erase_bids_all: set[str] = {bid for bid in cand_erase if by_id[bid]["page"] in frags_pages_set}

        cleaned_pages = {pi: pages[pi].img.copy() for pi in range(1, num_pages + 1)}
        used_pages = sorted({f["page"] for f in frags})
        protected_ids_for_canvas = set(support_set)
        for pi in used_pages:
            fp_boxes = [f["bbox"] for f in frags if f["page"] == pi]
            keep_ids_page = {bid for bid in protected_ids_for_canvas if by_id[bid]["page"] == pi}
            erase_ids_page = {bid for bid in erase_bids_all if by_id[bid]["page"] == pi}
            other_owner_bids_page = {
                bid for bid, oq in final_owner.items()
                if oq is not None and oq != qi and bid in by_id and by_id[bid].get("page") == pi
            } if final_owner else set()
            if erase_ids_page or other_owner_bids_page:
                mask = _compute_precise_erase_mask(
                    pages[pi], fp_boxes, keep_ids_page, erase_ids_page,
                    clean_removed, final_owner, by_id, pe,
                    other_text_boxes=other_text_boxes_map.get(pi, []),
                    support_ids=support_set,
                    other_owner_block_ids=other_owner_bids_page,
                )
            else:
                mask = np.zeros((pages[pi].H, pages[pi].W), dtype=bool)

            # G3: Voronoi boundary spillover cleanup (pixel-level, never changes frame geometry).
            # Remove a small glyph-scale fragment ONLY when ALL hold:
            #   (1) solid glyph dimensions (height >= 0.38*font, width >= 3, area >= 10, <= 3*font x 1.6*font)
            #       so tiny 1-3px anti-aliasing specks are never touched;
            #   (2) main owner is either a block of ANOTHER question OR one of our own shell (empty)
            #       text boxes -- never unowned ink (None) and never our solid retained blocks;
            #   (3) not part of a paired slender "( )" answer-bracket stroke pair;
            #   (4) <50% of its area lies inside our solid retained support block boxes;
            #   (5) sits with ANOTHER question's retained text line in reading-band geometry
            #       (_vband_dist: d_other is not None) while being outside our non-shell text line
            #       bands (d_self is None) or clearly closer to theirs (d_other + 3 < d_self).
            # Paint ONLY the exact component ink pixels (no dilation -> zero collateral to our strokes).
            ctx_g3 = pages[pi]
            fnt_g3 = float(ctx_g3.font or 16.0)
            oth_txts_g3 = other_text_boxes_map.get(pi, [])
            own_nonshell_txts_g3 = [
                [by_id[b]["x0"], by_id[b]["y0"], by_id[b]["x1"], by_id[b]["y1"]]
                for b in support_set
                if b in by_id and by_id[b].get("page") == pi and by_id[b].get("kind") == "text"
                and b not in shell_text_ids_global
            ]
            own_support_boxes_g3 = [
                [by_id[b]["x0"], by_id[b]["y0"], by_id[b]["x1"], by_id[b]["y1"]]
                for b in support_set
                if b in by_id and by_id[b].get("page") == pi and b not in shell_text_ids_global
            ]
            non_shell_keep_ids_g3 = {b for b in support_set if b not in shell_text_ids_global}
            if oth_txts_g3 and own_nonshell_txts_g3 and ctx_g3.ink.any():
                frag_mask_g3 = pe.frag_range_mask(fp_boxes, ctx_g3.H, ctx_g3.W)
                lab_g3, st_g3, owners_g3 = ctx_g3.owners()
                extra_ccs: list[int] = []
                for cid in range(1, len(st_g3)):
                    cx, cy, cw, ch, ca = [int(v) for v in st_g3[cid]]
                    x0c, y0c, x1c, y1c = cx, cy, cx + cw, cy + ch
                    if x1c <= x0c or y1c <= y0c:
                        continue
                    c_local = (lab_g3[y0c:y1c, x0c:x1c] == cid)
                    if not (c_local & frag_mask_g3[y0c:y1c, x0c:x1c]).any():
                        continue
                    if cw > 3.0 * fnt_g3 or ch > 1.6 * fnt_g3:
                        continue
                    if ch < 0.38 * fnt_g3 or cw < 3 or int(ca) < 10:
                        continue
                    ow_g3 = owners_g3.get(cid)
                    # Only clean fragments owned by ANOTHER question, or small glyphs swallowed
                    # inside our OWN shell/misplaced text box (empty OCR box with virtually no ink).
                    # Never touch unowned residual ink (ow is None) or solid retained blocks.
                    if not isinstance(ow_g3, str) or ow_g3 in non_shell_keep_ids_g3:
                        continue
                    ow_q3 = final_owner.get(ow_g3)
                    if ow_q3 in (None, qi) and ow_g3 not in shell_text_ids_global:
                        continue
                    # Answer-bracket pair protection: narrow slender strokes (aspect >= 3) paired
                    # with another slender stroke 0.6~2.5*font apart on the same band form "( )".
                    if cw <= 0.3 * fnt_g3 and ch >= 3.0 * cw and ch >= 0.5 * fnt_g3:
                        paired = False
                        for cj in range(1, len(st_g3)):
                            if cj == cid:
                                continue
                            ox, oy, ow2, oh2, _ = [int(v) for v in st_g3[cj]]
                            if ow2 <= 0 or ow2 > 0.3 * fnt_g3 or oh2 < 3.0 * ow2 or oh2 < 0.5 * fnt_g3:
                                continue
                            hgap_c = max(ox - x1c, x0c - (ox + ow2), 0)
                            vov_c = min(y1c, oy + oh2) - max(y0c, oy)
                            if 0.6 * fnt_g3 <= hgap_c <= 2.5 * fnt_g3 and vov_c >= 0.5 * min(ch, oh2):
                                paired = True
                                break
                        if paired:
                            continue
                    comp_area_g3 = max(1, int(c_local.sum()))
                    in_own_px = 0
                    for kx0, ky0, kx1, ky1 in own_support_boxes_g3:
                        ax0, ay0 = max(x0c, int(kx0)), max(y0c, int(ky0))
                        ax1, ay1 = min(x1c, int(kx1)), min(y1c, int(ky1))
                        if ax1 > ax0 and ay1 > ay0:
                            in_own_px += int((lab_g3[ay0:ay1, ax0:ax1] == cid).sum())
                    if in_own_px * 2 >= comp_area_g3:
                        continue
                    cb_g3 = [x0c, y0c, x1c, y1c]
                    d_oth = _vband_dist(cb_g3, oth_txts_g3, fnt_g3)
                    d_self = _vband_dist(cb_g3, own_nonshell_txts_g3, fnt_g3)
                    if d_oth is not None and (d_self is None or d_oth + 3.0 < d_self):
                        extra_ccs.append(cid)
                if extra_ccs:
                    g3_cc_mask = np.isin(lab_g3, extra_ccs) & frag_mask_g3 & (ctx_g3.ink > 0)
                    mask = mask | g3_cc_mask

            cleaned_pages[pi][mask] = 255

        erased_by_reason: dict[str, list[str]] = {}
        for bid in sorted(erase_bids_all, key=_bid_sort_key):
            erased_by_reason.setdefault(erase_reason_map.get(bid, "other"), []).append(bid)

        pages_im = [Image.fromarray(cleaned_pages[pi]).convert("RGB") if pi in cleaned_pages
                    else Image.fromarray(base_imgs[pi]).convert("RGB")
                    for pi in range(1, num_pages + 1)]
        final_img = cc.compose_fragments(pages_im, frags)
        tid = int(rec.get("task") or 1)
        out_rel = f"crops/predicted/t{tid}-multi-{int(q['id']):02d}.png"
        frags_meta_out = [dict(page=f["page"], column=f.get("column", 1), bbox=f["bbox"])
                          for f in frags]
        q2 = dict(
            id=q["id"], number=q["number"], fragments=frags_meta_out,
            full_image=out_rel, vlm_clean_called=rec.get("called", False),
            removed=sorted(erase_bids_all, key=_bid_sort_key),
            clean_vlm_removed=sorted(clean_removed, key=_bid_sort_key),
            final_block_ids=S, rule_image=rec.get("rule_image"),
        )
        qs_out.append(q2)
        states_out.append(dict(qi=qi, frags=frags, full_image=out_rel, final_img=final_img,
                               erased=erased_by_reason, fallback_empty=not bool(support_set)))
        delivery_trace[str(q["number"])] = delivery_trace.get(str(q["number"]), [])
        delivery_trace[str(q["number"])].append({
            "qi": qi,
            "initial_bbox_union": [min(f["bbox"][0] for f in st["frags"]), min(f["bbox"][1] for f in st["frags"]),
                                   max(f["bbox"][2] for f in st["frags"]), max(f["bbox"][3] for f in st["frags"])] if st["frags"] else None,
            "final_bboxes": [f["bbox"] for f in frags],
            "final_block_ids": S,
            "support_block_ids": sorted(support_set, key=_bid_sort_key),
            "answer_bracket_attached_ids": sorted(bracket_extra_ids, key=_bid_sort_key),
            "clean_vlm_removed": sorted(clean_removed, key=_bid_sort_key),
            "erased_in_delivery": erased_by_reason,
            "fallback_empty": not bool(support_set),
        })

    return qs_out, states_out, delivery_trace
