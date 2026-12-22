"""A1-17: extract qwen3.5-ocr line-level OCR (bbox_2d 0-1000 + text) for 9 Task V1 (27 pages)."""
import json, re, sys, time
from pathlib import Path
from PIL import Image
HERE = Path(__file__).resolve().parent
PROJ = HERE.parents[1]
sys.path.insert(0, str(PROJ / "scripts/A1-13"))
from qwen_client import chat_images, extract_chat_text

INPUT = PROJ / "data/A1-17/input"
OUT = PROJ / "data/A1-17/ocr_qwen35"
TASKS = {
    1: ["t1-page1.jpg", "t1-page2.jpg", "t1-page3.jpg", "t1-page4.jpg"],
    2: ["t2-page1.jpg", "t2-page2.jpg", "t2-page3.jpg", "t2-page4.jpg"],
    3: ["t3-page1.jpg", "t3-page2.jpg", "t3-page3.jpg"],
    4: ["t4-page1.jpg", "t4-page2.jpg"],
    5: ["t5-page1.jpg", "t5-page2.jpg"],
    6: ["t6-page1.jpg", "t6-page2.jpg", "t6-page3.jpg", "t6-page4.jpg"],
    7: ["t7-page1.jpg", "t7-page2.jpg", "t7-page3.jpg", "t7-page4.jpg"],
    8: ["t8-page1.jpg", "t8-page2.jpg"],
    9: ["t9-page1.jpg", "t9-page2.jpg"],
}
PROMPT = ("定位所有的文字行，并且返回每个文字行的边界框和文字内容。请只输出 JSON 数组，"
          "格式为 [{\"bbox_2d\":[x1,y1,x2,y2],\"text\":\"...\"}]，其中坐标为 0-1000 归一化坐标，"
          "按阅读顺序排列。")
MAX_TOKENS = 15000


def fix_json_escapes(s):
    return re.sub(r'(?<!\\)\\(?!["\\/bfnrtu])', r'\\\\', s)


def parse_loc(content, w, h):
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
                          bbox_norm=[x0, y0, x1, y1], text=str(it.get("text", "")), angle=None))
    return lines


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    only = sys.argv[1] if len(sys.argv) > 1 else "all"
    summary = []
    for ti, imgs in TASKS.items():
        for pi, name in enumerate(imgs, 1):
            tag = f"t{ti}_p{pi}"
            if only != "all" and only != tag:
                continue
            dst = OUT / f"{tag}_loc.json"
            if dst.exists() and only == "all":
                d = json.loads(dst.read_text(encoding="utf8"))
                print(tag, "cached lines", len(d.get("lines", [])), flush=True)
                continue
            p = INPUT / name; w, h = Image.open(p).size
            t0 = time.perf_counter()
            try:
                r = chat_images("qwen3.5-ocr", [p], PROMPT, max_tokens=MAX_TOKENS)
                content = extract_chat_text(r)
                data = r.get("data") or {}
                finish = (data.get("choices") or [{}])[0].get("finish_reason")
                lines = parse_loc(content, w, h)
                doc = dict(engine="qwen3.5-ocr", mode="loc", image=name, width=w, height=h,
                           lines=lines, seconds=r["seconds"], wall_seconds=round(time.perf_counter() - t0, 2),
                           finish=finish, usage=data.get("usage"), request=r["request_meta"],
                           raw_text=content)
                dst.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf8")
                print(tag, "lines", len(lines), "finish", finish, "sec", r["seconds"], flush=True)
                summary.append(dict(task=ti, page=pi, lines=len(lines), finish=finish,
                                    seconds=r["seconds"], usage=data.get("usage")))
            except Exception as e:
                doc = dict(engine="qwen3.5-ocr", mode="loc", image=name, width=w, height=h,
                           error=f"{type(e).__name__}: {e}", wall_seconds=round(time.perf_counter() - t0, 2))
                dst.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf8")
                print(tag, "ERROR", doc["error"], flush=True)
    if summary:
        (OUT / "summary.json").write_text(json.dumps(dict(rows=summary), ensure_ascii=False, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
