"""A1-45: second-pass VLM check using the CURRENT CLEAN delivered crop
(no annotation boxes) + candidate block id/content list.

Only T3-Q1-0 and T9-Q13-0 (A1-41 bad cases). Prompt strongly protects any
formula/symbol that belongs to the current question; only blocks strictly
belonging to another question may be removed.
"""
import importlib.util
import json
import os
import re
import time
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
PROJ = HERE.parents[1]
D36 = PROJ / "data/A1-36"
D41 = PROJ / "data/A1-41/electronic_v5"
TAG = "group_prompt_v3_2_boundedblank_expand"
OUT = PROJ / "data/A1-47"
TARGETS = [(3, "1", 0), (9, "13", 0)]


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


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


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "clean_check").mkdir(exist_ok=True)
    rg = load(HERE / "run_grouping_v32.py", "rg45")
    rg.PARAMS = {"thinking": {"type": "enabled"}}
    rg.MAX_TOKENS = 8192
    key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    post = json.loads((D41 / TAG / "predictions.json").read_text(encoding="utf8"))

    def occ(qs):
        o, c = {}, {}
        for q in qs:
            n = str(q["number"]); i = c.get(n, 0); c[n] = i + 1; o[(n, i)] = q
        return o

    results = {}
    for ti, num, oi in TARGETS:
        cid = f"T{ti}-Q{num}-{oi}"
        blocks = json.loads((D36 / f"candidates/t{ti}/blocks.json").read_text(encoding="utf8"))["blocks"]
        by_id = {b["id"]: b for b in blocks}
        t = next(x for x in post["tasks"] if x["task"] == ti)
        q = occ(t["questions"])[(num, oi)]
        f = q["fragments"][0]
        page = f["page"]; x0, y0, x1, y1 = [int(round(v)) for v in f["bbox"]]
        clean_src = D41 / TAG / q["full_image"]
        clean_img = OUT / "clean_check" / f"{cid}_clean.jpg"
        Image.open(clean_src).convert("RGB").save(clean_img, quality=95)

        # candidate blocks: blocks on this page intersecting the current delivered crop bbox
        cands = [b for b in blocks if b["page"] == page and
                 not (b["x1"] <= x0 or b["x0"] >= x1 or b["y1"] <= y0 or b["y0"] >= y1)]
        cands = sorted(cands, key=lambda z: (z["y0"], z["x0"]))
        lines = []
        for b in cands:
            txt = re.sub(r"\s+", " ", b.get("text", "")).strip()
            kind = "图/公式残片" if b["kind"] == "figure" else "文字"
            lines.append(f"- {b['id']} | {kind} | bbox(原页)=[{b['x0']},{b['y0']},{b['x1']},{b['y1']}] | 内容: {txt or '（无OCR文字）'}")

        prompt = f"""下面这张图是当前第 {num} 题的**最终输出裁图（干净图，没有画框）**。请结合这张完整裁图，以及裁图范围内的候选块编号和内容，判断哪些候选块不属于第 {num} 题、必须从这个裁图中移出。

当前候选块清单：
""" + "\n".join(lines) + f"""

判定要求（非常重要）：
1. 必须逐块检查，先判断这个块的内容是否属于第 {num} 题：题号、题干、选项、小问、该题的配图、该题的公式/约束条件/上下标/分子分母/符号，都属于原题，**禁止移除**。
2. 特别注意公式残片和 figure 块：OCR 可能把公式拆成图块；如果它是当前题公式的一部分、与当前题公式行连续或构成上下标/分式/约束组，就要保留，绝不能因为“像残片/像噪点”而移除。
3. 只有**严格确认属于其他题目**的整块内容才移除，例如上一题残留的说明/答案末尾文字，或下一题题号之后才开始的题干/约束公式/选项。不能确认归属时必须保留。
4. 请结合完整干净图中的题号位置、排版和公式组关系判断，不要默认裁图里的所有内容都属于当前题，也不要为了干净而删掉当前题的符号。

只输出 JSON：
{{"checks":[{{"block_id":"B..","content":"该块内容","decision":"keep或remove","belongs_to":"第{num}题或其他题","reason":"依据"}}],"remove_block_ids":["B.."],"keep_block_ids":["B.."],"summary":"一句话结论"}}"""
        print(f"=== clean-input second VLM {cid} cands={[b['id'] for b in cands]}", flush=True)
        obj = None; res = None; cont = None
        for attempt in range(2):
            res, cont = rg.call_api(prompt, [clean_img], key)
            obj = parse_obj(cont)
            if obj:
                break
            time.sleep(1.5)
        print("status", (res or {}).get("status"), "content", str(cont)[:600], flush=True)
        rec = dict(case_id=cid, task=ti, number=num, occurrence=oi, clean_image=str(clean_img),
                   source_clean_image=str(clean_src), crop_bbox=[x0, y0, x1, y1],
                   candidates=[b["id"] for b in cands], block_list=lines,
                   prompt=prompt, response=res, content=cont, parsed=obj)
        (OUT / "clean_check" / f"{cid}.json").write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf8")
        results[cid] = rec
    (OUT / "clean_check/summary.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
