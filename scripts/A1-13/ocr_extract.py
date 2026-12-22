"""A1-13: extract OCR lines/text for all 4 pages (3-Task validation tier) from
qwen3.5-ocr, qwen-vl-ocr-2025-11-20 and local RapidOCR (v6 raw rows via cache).
Outputs canonical line lists with pixel bboxes under data/A1-13/ocr/<engine>/.
No reference labels are used here (reference only in evaluation step).
"""
import importlib.util
import json
import re
import sys
import time
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
PROJ = HERE.parents[1]
sys.path.insert(0, str(HERE))
from qwen_client import chat_images, native_ocr, extract_chat_text  # noqa: E402

INPUT = PROJ / "data/A1-11/input"
OUT = PROJ / "data/A1-13/ocr"
TASKS = {1: ["t1-page1.jpg"], 2: ["t2-page1.jpg", "t2-page2.jpg"], 3: ["t3-page1.jpg"]}

Q35_LOC_PROMPT = ("定位所有的文字行，并且返回每个文字行的边界框和文字内容。请只输出 JSON 数组，"
                  "格式为 [{\"bbox_2d\":[x1,y1,x2,y2],\"text\":\"...\"}]，其中坐标为 0-1000 归一化坐标，"
                  "按阅读顺序排列。")
Q35_TEXT_PROMPT = "请逐行输出图片中的全部文字，数学公式用 LaTeX 表示；只输出文字，不要输出坐标，不要遗漏。"
QVL_TEXT_PROMPT = "Please output only the text content from the image without any additional descriptions or formatting."


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def fix_json_escapes(s):
    return re.sub(r'(?<!\\)\\(?!["\\/bfnrtu])', r'\\\\', s)


def parse_q35_loc(content, w, h):
    s = content.strip()
    s = re.sub(r"^```(?:json)?\s*", "", s)
    s = re.sub(r"\s*```$", "", s)
    if not s.startswith("["):
        i, j = s.find("["), s.rfind("]")
        s = s[i:j + 1] if i >= 0 and j > i else s
    s = fix_json_escapes(s)
    arr = json.loads(s)
    lines = []
    for it in arr:
        b = it.get("bbox_2d") or it.get("bbox")
        if not (isinstance(b, (list, tuple)) and len(b) == 4):
            continue
        x0, y0, x1, y1 = [float(v) for v in b]
        x0, x1 = sorted((x0, x1)); y0, y1 = sorted((y0, y1))
        lines.append(dict(bbox_px=[round(x0 / 1000 * w, 1), round(y0 / 1000 * h, 1),
                                   round(x1 / 1000 * w, 1), round(y1 / 1000 * h, 1)],
                          bbox_norm=[x0, y0, x1, y1], text=str(it.get("text", "")),
                          angle=None))
    return lines


def parse_qvl_native(data, w, h):
    ch = data["output"]["choices"][0]
    part = ch["message"]["content"][0]
    o = part.get("ocr_result") or {}
    txt = o.get("processed_text") or ""
    s = txt.strip()
    s = re.sub(r"^```(?:json)?\s*", "", s)
    s = re.sub(r"\s*```$", "", s)
    if not s.startswith("["):
        i, j = s.find("["), s.rfind("]")
        s = s[i:j + 1] if i >= 0 and j > i else s
    s = fix_json_escapes(s)
    arr = json.loads(s)
    lines = []
    for it in arr:
        r = it.get("rotate_rect") or it.get("location")
        if not (isinstance(r, (list, tuple)) and len(r) >= 4):
            continue
        cx, cy, rw, rh = [float(v) for v in r[:4]]
        ang = float(r[4]) if len(r) > 4 else 0.0
        if len(r) == 8:  # location 4 vertices
            xs, ys = [float(r[i]) for i in (0, 2, 4, 6)], [float(r[i]) for i in (1, 3, 5, 7)]
            x0, y0, x1, y1 = min(xs), min(ys), max(xs), max(ys)
            bx = [x0, y0, x1, y1]
        else:
            a = abs(ang) % 180.0
            th = (a if a <= 90 else 180 - a) * 3.141592653589793 / 180.0
            ax = abs(__import__("math").cos(th)) * rw / 2 + abs(__import__("math").sin(th)) * rh / 2
            ay = abs(__import__("math").sin(th)) * rw / 2 + abs(__import__("math").cos(th)) * rh / 2
            bx = [cx - ax, cy - ay, cx + ax, cy + ay]
        x0, y0, x1, y1 = bx
        lines.append(dict(bbox_px=[round(x0 / 1000 * w, 1), round(y0 / 1000 * h, 1),
                                   round(x1 / 1000 * w, 1), round(y1 / 1000 * h, 1)],
                          bbox_norm=[round(x0, 1), round(y0, 1), round(x1, 1), round(y1, 1)],
                          text=str(it.get("text", "")), angle=ang))
    return lines, ch.get("finish_reason"), len(txt)


def local_raw_lines():
    spec = importlib.util.spec_from_file_location("v6_for_a13", PROJ / "scripts/A1-06/split_images_v6.py")
    v6 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(v6)
    v6.CACHE = PROJ / "data/A1-05/ocr_cache"
    out = {}
    for ti, imgs in TASKS.items():
        for pi, name in enumerate(imgs, 1):
            im = Image.open(INPUT / name).convert("RGB")
            lines = []
            for l, r, mask, rows in v6.layout(im, page=pi):
                for item in rows or []:
                    box, text, conf = item[0], item[1], item[2]
                    xs = [p[0] + l for p in box]; ys = [p[1] for p in box]
                    lines.append(dict(bbox_px=[round(min(xs), 1), round(min(ys), 1),
                                               round(max(xs), 1), round(max(ys), 1)],
                                      text=str(text), score=float(conf), column_range=[l, r]))
            out[(ti, pi)] = dict(engine="rapidocr_local", image=name, width=im.width, height=im.height,
                                 lines=lines, raw_columns=[(l, r) for l, r, _, _ in []] )
            out[(ti, pi)]["raw_columns"] = []
    return out


def save_doc(path, doc):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf8")


def main():
    only = sys.argv[1] if len(sys.argv) > 1 else "all"
    summary = []
    # local
    if only in ("all", "local"):
        loc = local_raw_lines()
        for (ti, pi), doc in loc.items():
            doc["raw_columns"] = []
            save_doc(OUT / "rapidocr_local" / f"t{ti}_p{pi}.json", doc)
            summary.append(dict(engine="rapidocr_local", mode="loc", task=ti, page=pi, lines=len(doc["lines"]), seconds=0))
            print("local", ti, pi, "lines", len(doc["lines"]), flush=True)
    # qwen models
    for engine, mode in [("qwen3.5-ocr", "loc"), ("qwen-vl-ocr-2025-11-20", "loc"),
                         ("qwen3.5-ocr", "text"), ("qwen-vl-ocr-2025-11-20", "text")]:
        if only not in ("all", engine, f"{engine}:{mode}"):
            continue
        for ti, imgs in TASKS.items():
            for pi, name in enumerate(imgs, 1):
                p = INPUT / name
                w, h = Image.open(p).size
                t0 = time.perf_counter()
                try:
                    if mode == "loc" and engine.startswith("qwen3.5"):
                        r = chat_images(engine, [p], Q35_LOC_PROMPT, max_tokens=12000)
                        txt = extract_chat_text(r)
                        lines = parse_q35_loc(txt, w, h)
                        doc = dict(engine=engine, mode="loc", image=name, width=w, height=h, lines=lines,
                                   seconds=r["seconds"], usage=(r.get("data") or {}).get("usage"),
                                   finish=(r.get("data") or {}).get("choices", [{}])[0].get("finish_reason"),
                                   request=r["request_meta"], raw_text=txt)
                    elif mode == "loc":
                        r = native_ocr(engine, p, task="advanced_recognition")
                        lines, fin, chars = parse_qvl_native(r["data"], w, h)
                        doc = dict(engine=engine, mode="loc", image=name, width=w, height=h, lines=lines,
                                   seconds=r["seconds"], usage=(r.get("data") or {}).get("usage"),
                                   finish=fin, request=r["request_meta"], raw_chars=chars,
                                   raw=r.get("data"))
                    elif engine.startswith("qwen3.5"):
                        r = chat_images(engine, [p], Q35_TEXT_PROMPT, max_tokens=12000)
                        txt = extract_chat_text(r)
                        doc = dict(engine=engine, mode="text", image=name, width=w, height=h, text=txt,
                                   seconds=r["seconds"], usage=(r.get("data") or {}).get("usage"),
                                   finish=(r.get("data") or {}).get("choices", [{}])[0].get("finish_reason"),
                                   request=r["request_meta"])
                    else:
                        r = native_ocr(engine, p, task="text_recognition")
                        data = r.get("data") or {}
                        try:
                            ch = data["output"]["choices"][0]
                            c = ch["message"]["content"]
                            txt = "\n".join(x.get("text", "") for x in c if isinstance(x, dict)) if isinstance(c, list) else str(c)
                            fin = ch.get("finish_reason")
                        except Exception:
                            txt, fin = "", None
                        doc = dict(engine=engine, mode="text", image=name, width=w, height=h, text=txt,
                                   seconds=r["seconds"], usage=data.get("usage"), finish=fin,
                                   request=r["request_meta"], raw=data)
                except Exception as e:
                    doc = dict(engine=engine, mode=mode, image=name, width=w, height=h, error=f"{type(e).__name__}: {e}")
                doc["wall_seconds"] = round(time.perf_counter() - t0, 2)
                tag = "qwen35" if engine.startswith("qwen3.5") else "qwenvl"
                save_doc(OUT / engine / f"t{ti}_p{pi}_{mode}.json", doc)
                rec = dict(engine=engine, mode=mode, task=ti, page=pi, seconds=doc.get("seconds"),
                           lines=len(doc.get("lines", [])), text_len=len(doc.get("text", "")),
                           finish=doc.get("finish"), error=doc.get("error"), usage=doc.get("usage"))
                summary.append(rec)
                print(engine, mode, ti, pi, "lines", rec["lines"], "text", rec["text_len"],
                      "fin", rec["finish"], "s", rec["seconds"], "err", rec["error"], flush=True)
    sp = OUT / "summary.json"
    old = load_json(sp)["rows"] if sp.exists() else []
    # replace rows for engines/modes rerun
    keys = {(r["engine"], r["mode"], r["task"], r["page"]) for r in summary}
    old = [r for r in old if (r.get("engine"), r.get("mode"), r.get("task"), r.get("page")) not in keys]
    sp.write_text(json.dumps(dict(experiment="A1-13", stage="ocr_extract", rows=old + summary),
                             ensure_ascii=False, indent=2), encoding="utf8")
    print("done", len(summary), flush=True)


if __name__ == "__main__":
    main()
