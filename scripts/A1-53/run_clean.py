"""A1-53: rule expanded question box -> VLM cleanup only when box contains extra blocks.

Pipeline:
  1) OCR + rule candidate blocks (A1-36 inputs)
  2) thinking VLM grouping (run_group.py, original A1-49 prompt)
  3) rule builds expanded question bbox without any rule blanking (raw_post)
  4) if candidate blocks intersecting the question bbox contain blocks not assigned to
     this question, call thinking VLM once on the raw crop + intersecting block list;
     VLM decides which in-box blocks to remove (strictly foreign / irrelevant only)
  5) blank ONLY connected components owned by VLM-removed block ids inside fragment bbox;
     everything else (including tiny formula fragments) is preserved untouched.
"""
import argparse
import importlib.util
import json
import os
import re
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
PROJ = HERE.parents[1]
D36 = PROJ / "data/A1-36"


def load(p, n):
    s = importlib.util.spec_from_file_location(n, p)
    m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m


def parse_obj(s):
    if not s:
        return None
    m = re.search(r"\{[\s\S]*\}", s)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except Exception:
        return None


def occ_map(qs):
    o, c = {}, {}
    for q in qs:
        n = str(q["number"]); i = c.get(n, 0); c[n] = i + 1; o[(n, i)] = q
    return o


PROMPT = """下面这张图是当前第 {num} 题按分组框扩出的候选裁图，尚未做任何规则涂白。
裁图内可能含有本应属于其他题的额外块（例如上一题残留文字、下一题开头/约束公式、大题标题等），也可能含有当前题自身的小公式碎片。

以下是裁图范围内检测到的全部候选块（包含当前题块和额外块，不告诉你哪个属于当前题）：
{lines}

请逐块查看图中实际内容并判断去留，严格遵守：
1. 第 {num} 题自身的题号、题干、选项、小问、配图、公式、约束条件、上下标、分子、分母、根号、符号、图形标注都属于原题，禁止移除。
2. 特别注意小 figure 块和 OCR 无文字的块：必须先看它在图中的实际像素内容/位置。若它是第 {num} 题公式的一部分（例如正是当前题分式的分子、分母、根号、上下标或符号笔画），即使它很小、OCR 无文字、位置靠近上一题，也必须保留。
3. 只有严格确认属于其他题目的内容才移除：例如上一题残留的文字/答案末尾，或下一题题号之后才开始的题干/选项/约束公式/图形；即使它落在当前候选框内也要移除。
4. 大题/题型标题（如“二、填空题”“一、选择题”）不是具体题目正文，属于无关内容，应移除；但不要移除当前题题号行。
5. 逐块先写 checks（visible_content 写图中实际内容，decision 为 keep 或 remove，belongs_to 写第几题或其他/无关，reason 写是否影响当前题完整性），然后列出 remove_block_ids；不确定时保留。

只输出一个 JSON 对象，不要 Markdown：
{{"checks":[{{"block_id":"B..","visible_content":"图中实际内容","decision":"keep或remove","belongs_to":"第{num}题/其他题/无关","reason":"依据"}}],"remove_block_ids":["B.."],"summary":"一句话结论"}}"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", choices=["reg", "test"], required=True)
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()
    base = D36 / "regression49" if args.base == "reg" else D36
    stage = PROJ / "data/A1-53" / args.tag
    group_file = stage / "group_think/predictions.json"
    raw = stage / "raw_post"
    clean = stage / "clean"

    pe = load(HERE / "postprocess_expand.py", f"pe53_{args.tag}")
    pe._tiny_component_near_kept = lambda *a, **k: False
    pe._protected_residual = lambda *a, **k: False
    pe.SRC = base; pe.INPUT = base / "input"; pe.CANDS = base / "candidates"
    pe.GROUP = group_file; pe.OUT = raw
    # Step 3: rule builds question box + expansion only; NO rule blanking at all.
    pe.blank_question_page = lambda ctx, by_id, block_qowner, qi, kept, frag_boxes, excluded=None: ctx.img.copy()
    pe.main()
    raw_doc = json.loads((raw / "predictions.json").read_text(encoding="utf8"))
    tasks_map = json.loads((base / "tasks.json").read_text(encoding="utf8"))
    tasks_blocks = {}
    for t in raw_doc["tasks"]:
        ti = t["task"]
        tasks_blocks[ti] = json.loads((base / f"candidates/t{ti}/blocks.json").read_text(encoding="utf8"))

    rg = load(HERE / "run_grouping_v32.py", f"rg53_{args.tag}")
    rg.PARAMS = {"thinking": {"type": "enabled"}}
    rg.MAX_TOKENS = 8192
    key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    clean.mkdir(parents=True, exist_ok=True)
    (clean / "crops/predicted").mkdir(parents=True, exist_ok=True)
    (clean / "vlm").mkdir(exist_ok=True)
    cc = load(HERE / "crop_compose.py", f"cc53_{args.tag}")

    out_tasks = []
    n_calls = 0; n_questions = 0; n_with_extra = 0; errors = []
    for rt in raw_doc["tasks"]:
        ti = rt["task"]; images = rt["images"]
        doc = tasks_blocks[ti]; blocks = doc["blocks"]; furniture = doc.get("furniture", [])
        by_id = {b["id"]: b for b in blocks}
        pages, page_number_ids, base_imgs = pe.prepare_task_pages(images, blocks, furniture, base / "input")
        qs_out = []
        for q in rt["questions"]:
            n_questions += 1
            qid = q["id"]; num = q["number"]
            frags = q["fragments"]
            owned = set()
            for gq in rt["grouping"]["questions"]:
                if gq["number"] == num:
                    owned.update(gq["block_ids"])
            # authoritative per-question owned ids: locate by id via grouping order
            gq = rt["grouping"]["questions"][qid - 1]
            owned = set(gq["block_ids"])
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
            extras = [b for b in cands if b["id"] not in owned]
            cid = f"T{ti}-Q{num}-{qid}"
            # get occurrence index for reporting
            oi = 0
            for prev in rt["questions"][:qid - 1]:
                if prev["number"] == num:
                    oi += 1
            cid = f"T{ti}-Q{num}-{oi}"
            img = Image.open(raw / q["full_image"]).convert("RGB")
            rec = dict(case_id=cid, task=ti, number=num, occurrence=oi,
                       candidates=[b["id"] for b in cands], owned=sorted(owned), extras=[b["id"] for b in extras],
                       called=bool(extras), removed=[], checks=None, raw_image=q["full_image"])
            if extras:
                n_with_extra += 1; n_calls += 1
                lines = []
                for b in cands:
                    txt = re.sub(r"\s+", " ", b.get("text", "")).strip()
                    kind = "图/公式残片(figure)" if b["kind"] == "figure" else "文字"
                    lines.append(f"- {b['id']} | p{b['page']} | {kind} | bbox(原页)=[{b['x0']},{b['y0']},{b['x1']},{b['y1']}] | 内容: {txt or '（无OCR文字，需从图中读取实际像素内容）'}")
                prompt = PROMPT.format(num=num, lines="\n".join(lines))
                obj = None; cont = None; res = None; err = None
                for attempt in range(2):
                    try:
                        res, cont = rg.call_api(prompt, [raw / q["full_image"]], key)
                        obj = parse_obj(cont)
                        if isinstance(obj, dict) and isinstance(obj.get("remove_block_ids"), list):
                            break
                        err = f"parse_fail finish={res.get('finish')} content_len={len(cont or '')}"
                    except Exception as e:
                        err = repr(e)
                    obj = None
                    time.sleep(1.5)
                if obj is None:
                    errors.append(dict(case_id=cid, error=err))
                    removed = set()
                else:
                    removed = set(x for x in obj.get("remove_block_ids", []) if isinstance(x, str) and x in {b["id"] for b in cands})
                rec.update(removed=sorted(removed), checks=(obj or {}).get("checks"), summary=(obj or {}).get("summary"),
                           prompt=prompt, response=res, content=cont, error=err)
                (clean / "vlm" / f"{cid}.json").write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf8")
                print(f"[clean] {cid} extras={rec['extras']} removed={sorted(removed)}", flush=True)
            else:
                removed = set()
                rec["called"] = False
                (clean / "vlm" / f"{cid}.json").write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf8")
            # apply only VLM-removed block components inside fragment boxes; keep everything else untouched
            cleaned_imgs = {}
            for f in frags:
                pi = f["page"]; ctx = pages[pi]
                if pi not in cleaned_imgs:
                    cleaned_imgs[pi] = ctx.img.copy()
                if removed:
                    lab, st, owners = ctx.owners()
                    rem_comps = []
                    for comp_id, ow in owners.items():
                        if ow in removed:
                            x, y, w, h, _a = [int(v) for v in st[comp_id]]
                            if pe._intersects_frag([x, y, x + w, y + h], [f["bbox"]]):
                                rem_comps.append(comp_id)
                    if rem_comps:
                        raw_bad = np.isin(lab, rem_comps)
                        bad_mask = cv2.dilate(raw_bad.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))).astype(bool)
                        bad_mask &= ~((ctx.ink > 0) & ~raw_bad)
                        bad_mask &= pe.frag_range_mask([f["bbox"]], ctx.H, ctx.W)
                        cleaned_imgs[pi][bad_mask] = 255
            pages_im = []
            for pi in range(1, len(images) + 1):
                if pi in cleaned_imgs:
                    pages_im.append(Image.fromarray(cleaned_imgs[pi]).convert("RGB"))
                else:
                    pages_im.append(Image.fromarray(base_imgs[pi]).convert("RGB"))
            final = cc.compose_fragments(pages_im, frags)
            out_rel = f"crops/predicted/t{ti}-multi-{qid:02d}.png"
            final.save(clean / out_rel)
            q2 = dict(id=qid, number=num, fragments=frags, full_image=out_rel, vlm_clean_called=bool(extras), removed=sorted(removed))
            qs_out.append(q2)
        out_tasks.append(dict(task=ti, images=images, questions=qs_out, grouping=rt["grouping"]))
    doc_out = dict(experiment="A1-53", variant="vlm_clean_only_when_extra",
                   method="rule expanded question box with NO rule blanking; if intersecting candidate blocks contain non-owned extras, thinking VLM decides which blocks to remove; blank only VLM-removed block components",
                   source_group=str(group_file), tasks=out_tasks,
                   total=dict(tasks=len(out_tasks), questions=n_questions, with_extra=n_with_extra, vlm_calls=n_calls,
                              errors=len(errors)))
    (clean / "predictions.json").write_text(json.dumps(doc_out, ensure_ascii=False, indent=2), encoding="utf8")
    (clean / "run_summary.json").write_text(json.dumps(dict(total=doc_out["total"], errors=errors), ensure_ascii=False, indent=2), encoding="utf8")
    print("CLEAN DONE", json.dumps(doc_out["total"], ensure_ascii=False), "errors", errors[:5], flush=True)


if __name__ == "__main__":
    main()