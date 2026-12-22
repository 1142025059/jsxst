"""A1-22: extract qwen3.5-ocr line-level OCR (bbox_2d 0-1000 + text) for electronic_v2 (10 Task / 31 pages)."""
import json, os, re, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from PIL import Image
HERE = Path(__file__).resolve().parent
PROJ = HERE.parents[1]
sys.path.insert(0, str(PROJ / "scripts/A1-13"))
from qwen_client import chat_images, extract_chat_text

INPUT = PROJ / "data/A1-36/input"
OUT = PROJ / "data/A1-36/ocr_qwen35"
TASKS = {int(k): v for k, v in json.loads((PROJ / "data/A1-36/tasks.json").read_text(encoding="utf8")).items()}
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


def _ocr_workers():
    try:
        return max(1, int(os.environ.get("JSXST_OCR_WORKERS", "4")))
    except ValueError:
        return 4


def _process_page(ti, pi, name, only):
    """Run one page OCR. Each page is an independent HTTP request and output file."""
    tag = f"t{ti}_p{pi}"
    if only != "all" and only != tag:
        return None
    dst = OUT / f"{tag}_loc.json"
    if dst.exists() and only == "all":
        d = json.loads(dst.read_text(encoding="utf8"))
        return dict(tag=tag, kind="cached", lines=len(d.get("lines", [])))
    p = INPUT / name; w, h = Image.open(p).size
    t0 = time.perf_counter()
    content = ""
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
        return dict(tag=tag, kind="ok", lines=len(lines), finish=finish, seconds=r["seconds"],
                    usage=data.get("usage"), summary=dict(task=ti, page=pi, lines=len(lines),
                    finish=finish, seconds=r["seconds"], usage=data.get("usage")))
    except Exception as e:
        doc = dict(engine="qwen3.5-ocr", mode="loc", image=name, width=w, height=h,
                   error=f"{type(e).__name__}: {e}", wall_seconds=round(time.perf_counter() - t0, 2),
                   raw_text=content)
        dst.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf8")
        return dict(tag=tag, kind="error", error=doc["error"])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    only = sys.argv[1] if len(sys.argv) > 1 else "all"
    jobs = [(ti, pi, name, only) for ti, imgs in TASKS.items() for pi, name in enumerate(imgs, 1)]
    results = []
    active = [j for j in jobs if only == "all" or only == f"t{j[0]}_p{j[1]}"]
    workers = min(_ocr_workers(), len(active)) if active else 1
    if workers <= 1:
        results = [_process_page(*j) for j in jobs]
    else:
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="qwen-ocr") as ex:
            results = list(ex.map(lambda j: _process_page(*j), jobs))

    summary = []
    for res in results:
        if not res:
            continue
        if res["kind"] == "cached":
            print(res["tag"], "cached lines", res["lines"], flush=True)
        elif res["kind"] == "error":
            print(res["tag"], "ERROR", res["error"], flush=True)
        else:
            print(res["tag"], "lines", res["lines"], "finish", res["finish"],
                  "sec", res["seconds"], flush=True)
            summary.append(res["summary"])
    if summary:
        (OUT / "summary.json").write_text(json.dumps(dict(rows=summary), ensure_ascii=False, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
