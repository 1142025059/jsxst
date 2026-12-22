"""A1-56: A1-55 pipeline with cleanup prompt simplified (no visible_content field).

Pipeline:
  1) OCR + rule candidate blocks (A1-36 inputs)
  2) thinking VLM grouping (original prompt, run_group.py)
  3) rule cleaning + rule expanded question box (postprocess_expand default:
     bounded blanking + residual protection enabled). This removes obvious foreign
     text/title blocks while protecting tiny residual/figure fragments near kept text.
  4) only if the rule-cleaned question box still contains an extra candidate block
     with surviving ink, call thinking VLM on the rule-cleaned crop + visible block list;
     VLM decides which visible blocks to remove.
  5) blank only connected components owned by VLM-removed block ids inside fragment box.
API calls for step 4 run in parallel.
"""
import argparse
import importlib.util
import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
PROJ = HERE.parents[1]
D36 = PROJ / "data/A1-36"
D57 = PROJ / "data/A1-57" / "base"
D61 = PROJ / "data/A1-61" / "base"
D61B = PROJ / "data/A1-61" / "base_new20"


def load(p, n):
    s = importlib.util.spec_from_file_location(n, p)
    m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m


CLEAN_SCHEMA = {
    "type": "object",
    "properties": {
        "checks": {"type": "array", "items": {
            "type": "object",
            "properties": {
                "block_id": {"type": "string"},
                "decision": {"type": "string", "enum": ["keep", "remove"]},
                "belongs_to": {"type": "string"},
                "reason": {"type": "string"},
            },
            "required": ["block_id", "decision", "belongs_to", "reason"],
        }},
        "remove_block_ids": {"type": "array", "items": {"type": "string"}},
        "summary": {"type": "string"},
    },
    "required": ["checks", "remove_block_ids", "summary"],
}


def parse_obj(s):
    if not isinstance(s, str) or not s.strip():
        return None
    text = s.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    m = re.search(r"\{[\s\S]*\}", text)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
    except Exception:
        return None
    if not isinstance(obj, dict):
        return None
    checks = obj.get("checks")
    rem = obj.get("remove_block_ids")
    if not isinstance(checks, list) or not isinstance(rem, list) or not isinstance(obj.get("summary"), str):
        return None
    for c in checks:
        if not isinstance(c, dict):
            return None
        if not isinstance(c.get("block_id"), str) or c.get("decision") not in ("keep", "remove"):
            return None
        if not isinstance(c.get("belongs_to"), str) or not isinstance(c.get("reason"), str):
            return None
    if not all(isinstance(x, str) for x in rem):
        return None
    return obj


STRICT_SUFFIX = (
    "\n\n【输出格式强约束】只输出一个严格合法的 JSON 对象，不要 Markdown，不要解释。"
    "必须符合以下 JSON Schema：\n" + json.dumps(CLEAN_SCHEMA, ensure_ascii=False, separators=(",", ":")) +
    "\n所有字符串值内严禁出现未转义的英文双引号，引用内容请用中文引号「」或单引号。"
    "最终输出不能为空，必须包含 checks、remove_block_ids、summary 三个字段。"
)


def build_repair_prompt(prev_content):
    return (
        "下面是一次不合法的 JSON 输出。请只修复 JSON 语法，保持 checks / remove_block_ids / summary 的语义不变，"
        "输出一个严格合法的 JSON 对象，不要 Markdown，不要解释。\n"
        "必须符合以下 JSON Schema：\n" + json.dumps(CLEAN_SCHEMA, ensure_ascii=False, separators=(",", ":")) +
        "\n所有字符串值内严禁出现未转义的英文双引号，引用内容请用中文引号「」。\n"
        "原输出：\n" + (prev_content or "")[:8000]
    )


def clean_call_with_retries(rg, base_prompt, image, key, max_attempts=3):
    """JSON schema validation + failure-type-aware retries.

    attempt 1: original prompt, thinking enabled
    attempt 2+: if previous content non-empty -> JSON repair prompt (thinking disabled);
                 if previous content empty -> strict-schema fresh prompt (thinking disabled)
    """
    obj = None; cont = None; res = None; err = None; attempts = []
    prev_content = None
    for ai in range(max_attempts):
        if ai == 0:
            prompt = base_prompt
            params = {"thinking": {"type": "enabled"}}
        elif prev_content and prev_content.strip():
            prompt = build_repair_prompt(prev_content)
            params = {"thinking": {"type": "disabled"}}
        else:
            prompt = base_prompt + STRICT_SUFFIX
            params = {"thinking": {"type": "disabled"}}
        try:
            res, cont = rg.call_api(
                prompt, [image], key, params=params,
                response_format={"type": "json_object"}, max_tokens=8192,
            )
            obj = parse_obj(cont)
            if obj is not None:
                err = None
                break
            err = f"parse_fail finish={(res or {}).get('finish')} content_len={len(cont or '')}"
        except Exception as e:
            res = None; cont = None
            err = repr(e)
        attempts.append(dict(attempt=ai + 1, error=err, finish=(res or {}).get("finish"),
                             content_len=len(cont or ""),
                             usage=(res or {}).get("usage"), seconds=(res or {}).get("seconds")))
        prev_content = cont if cont else None
        time.sleep(1.0)
    return obj, cont, res, err, attempts


PROMPT = """下面这张图是当前第 {num} 题经过规则清洗和扩框后的候选裁图（可能由多栏片段按栏拼接；题干在当前栏底部、选项或后续小问在下一栏顶部是正常续题）。
以下是裁图范围内的全部候选块（不区分先前归属，必须逐块核对，不因它先前被分到当前题就跳过检查）：
{lines}

请逐块查看图中实际位置与内容并判断去留，严格遵守：
1. 第 {num} 题自身的题号、题干、选项(A)(B)(C)(D)、小问、配图、公式、约束条件的每一行、上下标、分子、分母、根号、符号、图形标注都属于原题，禁止移除。
2. 特别注意多栏续题：下一栏顶部的选项、小问或公式续行仍然是本题内容，不能因为它在原页坐标靠上、位于另一栏顶部、或视觉上在题干上方就判成“上一题残留”。选项(A)-(D)必须成组保留。
3. 特别注意小 figure 块和 OCR 无文字的块：必须核对实际像素；若它是本题方程/不等式组缺少的上沿、分子、分母、空白横线或公式碎片，即使位于题干上方或题号附近也必须保留。
4. 只有能够明确证明属于其他题目的完整内容才移除：例如完整出现上一题题号后的题干/选项，或本题题号之后才开始的明确下一题题号行及以下内容；不要仅凭“靠上”“靠边”“与上一行不连”“无需配图”就删除。
5. 大题/题型标题（如“二、填空题”“一、选择题”）不是具体题目正文，属于无关内容，应移除；但不要移除当前题题号行。
6. 逐块先写 checks（decision 为 keep 或 remove，belongs_to 写第几题或其他/无关，reason 写简要依据），然后列出 remove_block_ids；不确定时一律保留。

只输出一个 JSON 对象，不要 Markdown，不要输出 LaTeX 源码：
{{"checks":[{{"block_id":"B..","decision":"keep或remove","belongs_to":"第{num}题/其他题/无关","reason":"依据"}}],"remove_block_ids":["B.."],"summary":"一句话结论"}}"""


def has_ink_in_block(arr, b, frags, page_no):
    h, w = arr.shape[:2]
    for f in frags:
        if f["page"] != page_no:
            continue
        fb = f["bbox"]
        ix0 = max(0, int(b["x0"]), int(fb[0])); iy0 = max(0, int(b["y0"]), int(fb[1]))
        ix1 = min(w, int(b["x1"]), int(fb[2])); iy1 = min(h, int(b["y1"]), int(fb[3]))
        if ix1 > ix0 and iy1 > iy0 and (arr[iy0:iy1, ix0:ix1] < 200).any():
            return True
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", choices=["reg", "test", "v6", "new10", "new20"], required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    base = D36 / "regression49" if args.base == "reg" else (D36 if args.base == "test" else (D57 if args.base == "v6" else (D61B if args.base == "new20" else D61)))
    stage = PROJ / "data/A1-64" / args.tag
    group_file = stage / "group_think/predictions.json"
    rule = stage / "rule_post"
    clean = stage / "clean"

    # Step 3: DEFAULT rule cleaning + expanded question box (residual protection ON).
    pe = load(HERE / "postprocess_expand.py", f"pe54_{args.tag}")
    pe.SRC = base; pe.INPUT = base / "input"; pe.CANDS = base / "candidates"
    pe.GROUP = group_file; pe.OUT = rule
    print("=== RULE CLEAN (default bounded blanking + residual protection)", flush=True)
    pe.main()
    rule_doc = json.loads((rule / "predictions.json").read_text(encoding="utf8"))

    rg = load(HERE / "run_grouping_v32.py", f"rg54_{args.tag}")
    rg.PARAMS = {"thinking": {"type": "enabled"}}
    rg.MAX_TOKENS = 8192
    key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    clean.mkdir(parents=True, exist_ok=True)
    (clean / "crops/predicted").mkdir(parents=True, exist_ok=True)
    (clean / "vlm").mkdir(exist_ok=True)
    cc = load(HERE / "crop_compose.py", f"cc54_{args.tag}")
    cf = load(HERE / "candidate_filter.py", f"cf55_clean_{args.tag}")

    out_tasks = []
    n_questions = 0; n_rule_cleaned_extra = 0; n_calls = 0; errors = []
    for rt in rule_doc["tasks"]:
        ti = rt["task"]; images = rt["images"]
        doc, dropped = cf.load_filtered_blocks(base / "candidates", ti, base / "input", images)
        if dropped:
            print(f"[filter] T{ti} dropped {[(d['id'], d['area_ratio'], d['text_blocks'], d['text_chars']) for d in dropped]}", flush=True)
        blocks = doc["blocks"]; furniture = doc.get("furniture", [])
        by_id = {b["id"]: b for b in blocks}
        pages, page_number_ids, base_imgs = pe.prepare_task_pages(images, blocks, furniture, base / "input")
        grouping = rt["grouping"]
        block_qowner = {}
        for _qi, _g in enumerate(grouping["questions"], 1):
            for _bid in _g["block_ids"]:
                block_qowner.setdefault(_bid, _qi)

        jobs = []
        qstates = []
        for q in rt["questions"]:
            n_questions += 1
            qi = q["id"]; num = q["number"]
            frags = q["fragments"]
            gq = grouping["questions"][qi - 1]
            kept = set(gq["block_ids"]) & {b["id"] for b in blocks} - page_number_ids
            # rebuild the rule-cleaned page for this question (same as rule_post)
            used_pages = sorted({f["page"] for f in frags})
            rule_pages = {}
            for pi in used_pages:
                ctx = pages[pi]
                kept_pi = {bid for bid in kept if by_id[bid]["page"] == pi}
                fbs = [f["bbox"] for f in frags if f["page"] == pi]
                rule_pages[pi] = pe.blank_question_page(ctx, by_id, block_qowner, qi, kept_pi, fbs, set())
            # candidate blocks intersecting any fragment box
            cands = []
            for b in blocks:
                if b["id"] in page_number_ids:
                    continue
                for f in frags:
                    fb = f["bbox"]
                    if b["page"] == f["page"] and not (b["x1"] <= fb[0] or b["x0"] >= fb[2] or b["y1"] <= fb[1] or b["y0"] >= fb[3]):
                        cands.append(b); break
            cands.sort(key=lambda z: (z["page"], z["y0"], z["x0"]))
            oi = 0
            for prev in rt["questions"][:qi - 1]:
                if prev["number"] == num:
                    oi += 1
            cid = f"T{ti}-Q{num}-{oi}"
            extras = [b for b in cands if b["id"] not in kept]
            survivors = [b["id"] for b in extras if has_ink_in_block(rule_pages[b["page"]], b, frags, b["page"])]
            owned_visible = [b["id"] for b in cands if b["id"] in kept and has_ink_in_block(rule_pages[b["page"]], b, frags, b["page"])]
            if survivors:
                n_rule_cleaned_extra += 1
            rec = dict(case_id=cid, task=ti, number=num, occurrence=oi, id=qi,
                       fragments=frags, owned=sorted(kept), owned_visible=owned_visible,
                       extras=[b["id"] for b in extras], extras_surviving=survivors,
                       called=False, removed=[], checks=None,
                       rule_image=q["full_image"])
            st = dict(q=q, rec=rec, frags=frags, rule_pages=rule_pages, used_pages=used_pages, kept=kept)
            qstates.append(st)
            # A1-59: always inspect ALL candidate blocks visible inside the expanded question box,
            # including blocks previously assigned to this question by VLM grouping.
            vis_ids = [b["id"] for b in cands if b["id"] in kept and has_ink_in_block(rule_pages[b["page"]], b, frags, b["page"])] + survivors
            vis_ids = list(dict.fromkeys(vis_ids))
            if vis_ids:
                rec["called"] = True
                lines = []
                for bid in vis_ids:
                    b = by_id[bid]
                    txt = re.sub(r"\s+", " ", b.get("text", "")).strip()
                    kind = "图/公式残片(figure)" if b["kind"] == "figure" else "文字"
                    lines.append(f"- {b['id']} | p{b['page']} | {kind} | bbox(原页)=[{b['x0']},{b['y0']},{b['x1']},{b['y1']}] | 内容: {txt or '（无OCR文字，需从图中读取实际像素内容）'}")
                prompt = PROMPT.format(num=num, lines="\n".join(lines))
                jobs.append(dict(st=st, prompt=prompt, image=rule / q["full_image"]))

        # Step 4: parallel VLM cleanup calls for questions that still have surviving extras
        def run_job(job):
            st = job["st"]; rec = st["rec"]
            cache_path = clean / "vlm" / f"{rec['case_id']}.json"
            if cache_path.exists():
                try:
                    cached = json.loads(cache_path.read_text(encoding="utf8"))
                    if (not cached.get("error") and cached.get("fragments") == rec.get("fragments")
                            and cached.get("owned_visible") == rec.get("owned_visible")
                            and cached.get("extras_surviving") == rec.get("extras_surviving")
                            and cached.get("prompt") == job["prompt"]):
                        rec.update({k: cached.get(k) for k in ("removed", "checks", "summary", "prompt", "response", "content", "error", "retry_log")})
                        print(f"[clean-cached] {rec['case_id']} removed={rec.get('removed')}", flush=True)
                        return rec
                except Exception:
                    pass
            obj, cont, res, err, attempts = clean_call_with_retries(rg, job["prompt"], job["image"], key)
            if obj is None:
                errors.append(dict(case_id=rec["case_id"], error=err))
                removed = set()
            else:
                removed = set(x for x in obj.get("remove_block_ids", []) if isinstance(x, str) and x in {b["id"] for b in blocks})
            rec.update(removed=sorted(removed), checks=(obj or {}).get("checks"), summary=(obj or {}).get("summary"),
                       prompt=job["prompt"], response=res, content=cont, error=err, retry_log=attempts)
            print(f"[clean] {rec['case_id']} survivors={rec['extras_surviving']} removed={sorted(removed)} retries={len(attempts)} err={err}", flush=True)
            return rec

        if jobs:
            n_calls += len(jobs)
            with ThreadPoolExecutor(max_workers=args.workers) as ex:
                futs = [ex.submit(run_job, j) for j in jobs]
                for f in as_completed(futs):
                    f.result()

        # Step 5: apply VLM removals on rule-cleaned page and compose final crop
        qs_out = []
        for st in qstates:
            q = st["q"]; rec = st["rec"]; frags = st["frags"]; qi = q["id"]
            removed = set(rec.get("removed", []))
            cleaned_pages = {pi: arr.copy() for pi, arr in st["rule_pages"].items()}
            if removed:
                kept = st.get("kept", set())
                kept_eff = kept - removed
                for f in frags:
                    pi = f["page"]; ctx = pages[pi]
                    lab, stats, owners = ctx.owners()
                    kept_boxes = [[by_id[k]["x0"], by_id[k]["y0"], by_id[k]["x1"], by_id[k]["y1"]]
                                  for k in kept_eff if k in by_id and by_id[k]["page"] == pi]
                    rem_comps = []
                    for comp_id, ow in owners.items():
                        if ow in removed:
                            x, y, w, h, _a = [int(v) for v in stats[comp_id]]
                            cb = [x, y, x + w, y + h]
                            if not pe._intersects_frag(cb, [f["bbox"]]):
                                continue
                            # A1-55: never erase tiny formula/subscript components near kept text,
                            # even when their bbox-owner was assigned to a removed figure block.
                            if pe._tiny_component_near_kept(ctx, cb, kept_boxes):
                                continue
                            rem_comps.append(comp_id)
                    if rem_comps:
                        raw_bad = np.isin(lab, rem_comps)
                        bad_mask = cv2.dilate(raw_bad.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))).astype(bool)
                        bad_mask &= ~((ctx.ink > 0) & ~raw_bad)
                        bad_mask &= pe.frag_range_mask([f["bbox"]], ctx.H, ctx.W)
                        cleaned_pages[pi][bad_mask] = 255
            pages_im = []
            for pi in range(1, len(images) + 1):
                if pi in cleaned_pages:
                    pages_im.append(Image.fromarray(cleaned_pages[pi]).convert("RGB"))
                else:
                    pages_im.append(Image.fromarray(base_imgs[pi]).convert("RGB"))
            final = cc.compose_fragments(pages_im, frags)
            out_rel = f"crops/predicted/t{ti}-multi-{qi:02d}.png"
            final.save(clean / out_rel)
            q2 = dict(id=qi, number=q["number"], fragments=frags, full_image=out_rel,
                      vlm_clean_called=rec["called"], removed=rec["removed"], rule_image=q["full_image"])
            qs_out.append(q2)
            (clean / "vlm" / f"{rec['case_id']}.json").write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf8")
        out_tasks.append(dict(task=ti, images=images, questions=qs_out, grouping=grouping))

    doc_out = dict(experiment="A1-59", variant="rule_clean_then_all_blocks_vlm_clean_absolute_compose",
                   method="thinking VLM grouping -> rule bounded blanking + residual protection -> rule expanded box -> thinking VLM cleanup inspecting ALL visible blocks in box (parallel) -> absolute-coordinate fragment composition",
                   source_group=str(group_file), tasks=out_tasks,
                   total=dict(tasks=len(out_tasks), questions=n_questions, rule_cleaned_with_extra=n_rule_cleaned_extra,
                              vlm_calls=n_calls, errors=len(errors)))
    (clean / "predictions.json").write_text(json.dumps(doc_out, ensure_ascii=False, indent=2), encoding="utf8")
    (clean / "run_summary.json").write_text(json.dumps(dict(total=doc_out["total"], errors=errors), ensure_ascii=False, indent=2), encoding="utf8")
    print("CLEAN DONE", json.dumps(doc_out["total"], ensure_ascii=False), "errors", errors[:5], flush=True)


if __name__ == "__main__":
    main()







