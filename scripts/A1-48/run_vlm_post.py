"""A1-48: replace bounded blanking + residual protection with VLM post-process.

Pipeline tested on T3/T9:
  1. first-pass grouping with thinking (already saved group_think/predictions.json)
  2. raw expanded crop = grouping bbox + expansion, NO rule blanking / residual protection
  3. VLM post-process (thinking) receives the raw candidate crop + intersecting block list,
     decides which blocks do NOT belong to current question
  4. blank ONLY components owned by VLM-removed block ids inside fragment range;
     no rule residual protection, no rule classification/blanking for anything else.
"""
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
OUT = PROJ / "data/A1-48"
TARGETS = [(3, "1", 0, "T3-Q1-0"), (9, "13", 0, "T9-Q13-0")]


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


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    # 1) build raw expanded crops with NO rule blanking / residual protection
    pe = load(HERE / "postprocess_expand.py", "pe48")
    pe.SRC = D36; pe.INPUT = D36 / "input"; pe.CANDS = D36 / "candidates"
    pe.GROUP = OUT / "group_think/predictions.json"
    pe.OUT = OUT / "raw_post"
    # disable bounded blanking + residual protection completely
    pe.blank_question_page = lambda ctx, by_id, block_qowner, qi, kept, frag_boxes, excluded=None: ctx.img.copy()
    pe.main()
    raw_doc = json.loads((OUT / "raw_post/predictions.json").read_text(encoding="utf8"))

    # 2) VLM post-process (thinking) on target questions
    rg = load(HERE / "run_grouping_v32.py", "rg48p")
    rg.PARAMS = {"thinking": {"type": "enabled"}}
    rg.MAX_TOKENS = 8192
    key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    (OUT / "vlm_post").mkdir(exist_ok=True)
    (OUT / "evidence").mkdir(exist_ok=True)
    summary = {}
    for ti, num, oi, cid in TARGETS:
        rec_t = next(t for t in raw_doc["tasks"] if t["task"] == ti)
        q = occ_map(rec_t["questions"])[(num, oi)]
        frag = q["fragments"][0]
        page = frag["page"]; x0, y0, x1, y1 = [int(round(v)) for v in frag["bbox"]]
        blocks = json.loads((D36 / f"candidates/t{ti}/blocks.json").read_text(encoding="utf8"))["blocks"]
        cands = [b for b in blocks if b["page"] == page and
                 not (b["x1"] <= x0 or b["x0"] >= x1 or b["y1"] <= y0 or b["y0"] >= y1)]
        cands = sorted(cands, key=lambda z: (z["y0"], z["x0"]))
        lines = []
        for b in cands:
            txt = re.sub(r"\s+", " ", b.get("text", "")).strip()
            kind = "图/公式残片" if b["kind"] == "figure" else "文字"
            lines.append(f"- {b['id']} | {kind} | bbox(原页)=[{b['x0']},{b['y0']},{b['x1']},{b['y1']}] | 内容: {txt or '（无OCR文字，需从图中读取实际公式/符号）'}")
        raw_img = OUT / "raw_post" / q["full_image"]
        raw_copy = OUT / "vlm_post" / f"{cid}_raw.jpg"
        Image.open(raw_img).convert("RGB").save(raw_copy, quality=95)
        prompt = f"""下面这张图是当前第 {num} 题扩框后的**候选裁图**（尚未做规则涂白，可能带入上一题残留或下一题开头内容）。请结合这张完整候选图，以及裁图范围内的候选块清单，判断哪些候选块不属于第 {num} 题、必须移出。

候选块清单：
""" + "\n".join(lines) + f"""

判定要求（非常重要）：
1. 逐块判断是否属于第 {num} 题：题号、题干、选项、小问、该题配图、该题公式/约束条件/上下标/分子分母/符号，都属于原题，**禁止移除**。
2. 特别注意公式残片和 figure 块：必须看图中的实际公式/符号内容来判断它是哪一题的公式；如果是第 {num} 题公式的一部分必须保留。
3. 只有严格确认属于其他题目的内容才移除：例如上一题残留的文字/答案末尾，或下一题题号之后才开始的题干/约束公式/选项；即使它在当前候选框内，也要移除。
4. 大题/题型标题（如“二、填空题”“一、选择题”）不是具体题目的题干/选项/公式，属于“其他”，必须移除。
5. 不确定时保留，但不要把明显属于下一题约束条件组的公式留在当前题。

只输出 JSON：
{{"checks":[{{"block_id":"B..","visible_content":"图中实际内容","decision":"keep或remove","belongs_to":"第{num}题或其他题","reason":"依据"}}],"remove_block_ids":["B.."],"keep_block_ids":["B.."],"summary":"一句话结论"}}"""
        print(f"=== VLM post {cid} raw_crop={raw_copy} cands={[b['id'] for b in cands]}", flush=True)
        res, cont = rg.call_api(prompt, [raw_copy], key)
        obj = parse_obj(cont)
        print(" status", res.get("status"), "content", str(cont)[:500], flush=True)
        removed = set((obj or {}).get("remove_block_ids", []))
        kept = set((obj or {}).get("keep_block_ids", [])) & {b["id"] for b in cands}
        # 3) VLM post decides final kept blocks; blank all components not owned by
        # kept blocks inside fragment range. NO rule residual protection, NO rule
        # ownership-based protection; unowned residual ink is blanked too.
        page_path = D36 / "input" / json.loads((D36 / "tasks.json").read_text(encoding="utf8"))[str(ti)][page - 1]
        ctx = pe.PageCtx(page_path, [b for b in blocks if b["page"] == page], page)
        lab, st, owners = ctx.owners()
        rng = pe.frag_range_mask([frag["bbox"]], ctx.H, ctx.W)
        bad_ids = set()
        for cid_, ow in owners.items():
            x, y, w, h, _a = [int(v) for v in st[cid_]]
            if not pe._intersects_frag([x, y, x + w, y + h], [frag["bbox"]]):
                continue
            if ow is None or ow not in kept:
                bad_ids.add(cid_)
        img = ctx.img.copy()
        if bad_ids:
            raw_bad = np.isin(lab, list(bad_ids))
            bad_mask = cv2.dilate(raw_bad.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))).astype(bool)
            bad_mask &= ~((ctx.ink > 0) & ~raw_bad)  # only avoid eating kept ink
            bad_mask &= rng
            img[bad_mask] = 255
        # compose final crop from page (single fragment here)
        cc = load(HERE / "crop_compose.py", "cc48")
        final = cc.compose_fragments([Image.fromarray(img).convert("RGB")], [dict(page=1, bbox=[0, 0, ctx.W, ctx.H])])
        # crop directly to fragment bbox
        final = Image.fromarray(img).convert("RGB").crop((x0, y0, x1, y1))
        ed = OUT / "evidence" / cid; ed.mkdir(exist_ok=True)
        final.save(ed / "2_pred.jpg", quality=94)
        Image.open(raw_copy).convert("RGB").save(ed / "1_raw.jpg", quality=94)
        rec = dict(case_id=cid, task=ti, number=num, occurrence=oi, fragment=frag,
                   candidates=[b["id"] for b in cands], removed=sorted(removed),
                   prompt=prompt, response=res, content=cont, parsed=obj)
        (OUT / "vlm_post" / f"{cid}.json").write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf8")
        summary[cid] = rec
    (OUT / "vlm_post/summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()