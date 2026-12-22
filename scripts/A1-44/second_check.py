"""A1-44: second VLM single-question check on ONLY the two bad cases.

For each bad case, build a local annotated crop (pred bbox in red, candidate
blocks in blue/orange with IDs) and ask the VLM which candidate blocks inside
the current question bbox do NOT belong to this question and should be removed.
No reference annotation is used in the prompt.
"""
import importlib.util
import json
import os
import re
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
PROJ = HERE.parents[1]
X36 = PROJ / "data/A1-36"
D41 = PROJ / "data/A1-41"
D44 = PROJ / "data/A1-44"
TARGETS = [(3, "1"), (9, "13")]


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def font(sz):
    for p in ("C:/Windows/Fonts/msyhbd.ttc", "C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/arialbd.ttf"):
        try:
            return ImageFont.truetype(p, sz)
        except Exception:
            pass
    return ImageFont.load_default()


def main():
    rg = load(HERE / "run_grouping_v32.py", "rg44")
    key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    out = D44 / "second_check"
    out.mkdir(parents=True, exist_ok=True)
    tasks_map = json.loads((X36 / "tasks.json").read_text(encoding="utf8"))
    post = json.loads((D41 / "electronic_v5/group_prompt_v3_2_boundedblank_expand/predictions.json").read_text(encoding="utf8"))
    results = {}
    for ti, qnum in TARGETS:
        blocks = json.loads((X36 / f"candidates/t{ti}/blocks.json").read_text(encoding="utf8"))["blocks"]
        by_id = {b["id"]: b for b in blocks}
        task = next(t for t in post["tasks"] if t["task"] == ti)
        # occurrence 0
        q = next(x for x in task["questions"] if str(x["number"]) == qnum)
        pred_bbox = q["fragments"][0]["bbox"]
        page = q["fragments"][0]["page"]
        img_path = X36 / "input" / tasks_map[str(ti)][page - 1]
        im = Image.open(img_path).convert("RGB")
        W, H = im.size
        x0, y0, x1, y1 = pred_bbox
        mc = 120
        crop = (max(0, x0 - mc), max(0, y0 - mc), min(W, x1 + mc), min(H, y1 + mc))
        arr = im.copy()
        d = ImageDraw.Draw(arr)
        f = font(28)
        cands = []
        for b in blocks:
            if b["page"] != page:
                continue
            if b["x1"] <= x0 or b["x0"] >= x1 or b["y1"] <= y0 or b["y0"] >= y1:
                continue
            cands.append(b)
        # draw all blocks intersecting crop for visual context, but candidates inside red bbox first
        for b in blocks:
            if b["page"] != page:
                continue
            if b["x1"] <= crop[0] or b["x0"] >= crop[2] or b["y1"] <= crop[1] or b["y0"] >= crop[3]:
                continue
            inside = not (b["x1"] <= x0 or b["x0"] >= x1 or b["y1"] <= y0 or b["y0"] >= y1)
            col = (30, 80, 240) if b["kind"] == "text" else (240, 140, 20)
            if not inside:
                col = (170, 170, 170)
            d.rectangle([b["x0"], b["y0"], b["x1"], b["y1"]], outline=col, width=3)
            tw = d.textlength(b["id"], font=f)
            d.rectangle([b["x0"], max(0, b["y0"] - 32), b["x0"] + tw + 10, b["y0"]], fill=(255, 255, 255))
            d.text((b["x0"] + 4, max(0, b["y0"] - 31)), b["id"], fill=col, font=f)
        d.rectangle([x0, y0, x1, y1], outline=(235, 30, 30), width=6)
        ann = arr.crop(crop)
        img_out = out / f"t{ti}q{qnum}_crop_annot.jpg"
        ann.save(img_out, quality=95)

        lines = []
        for b in cands:
            txt = re.sub(r"\s+", " ", b.get("text", "")).strip()
            if len(txt) > 100:
                txt = txt[:98] + "…"
            kind = "图" if b["kind"] == "figure" else "文"
            lines.append(f"{b['id']} | {kind} | [{b['x0']},{b['y0']},{b['x1']},{b['y1']}] | {txt}")
        prompt = f"""下面是一道试卷题目的局部高清标注图。红框是当前第 {qnum} 题的裁图区域；红框内候选块用蓝框（文字）或橙框（图）标出，框上有 ID 标签；红框外的灰色框只是上下文，不属于本题输出范围。

红框内候选块清单：
""" + "\n".join(lines) + f"""

请判断红框内这些候选块中，哪些块不属于第 {qnum} 题、必须从本题裁图中移除（例如上一题残留的说明文字/选项，或下一题开头的公式、约束、文字等）；属于本题题号、题干、选项、小问、对应配图、同一行公式的块请保留。只输出 JSON：
{{"remove_block_ids": ["B.."], "keep_block_ids": ["B.."], "reason": "一句话说明"}}
不确定时保留，不要移除属于本题正文或公式的块。"""
        (out / f"t{ti}q{qnum}_prompt.txt").write_text(prompt, encoding="utf8")
        print(f"=== call T{ti}-Q{qnum} cands={[b['id'] for b in cands]}", flush=True)
        res, cont = rg.call_api(prompt, [img_out], key)
        print("status", res.get("status"), "finish", res.get("finish"), "content", str(cont)[:400], flush=True)
        try:
            obj = json.loads(cont) if cont else None
        except Exception as e:
            obj = None
            print("parse err", e, flush=True)
        results[f"T{ti}-Q{qnum}"] = dict(task=ti, number=qnum, pred_bbox=pred_bbox, page=page,
                                       candidates=[b["id"] for b in cands], prompt=prompt,
                                       image=str(img_out), response=res, content=cont, parsed=obj)
        (out / f"t{ti}q{qnum}_result.json").write_text(json.dumps(results[f"T{ti}-Q{qnum}"], ensure_ascii=False, indent=2), encoding="utf8")
    (out / "summary.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf8")
    print("DONE", flush=True)


if __name__ == "__main__":
    main()