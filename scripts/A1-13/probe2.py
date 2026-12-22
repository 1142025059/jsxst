import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from qwen_client import *

HERE = Path(__file__).resolve().parent
PROJ = HERE.parents[1]
OUT = PROJ / "data/A1-13/probe2"
OUT.mkdir(parents=True, exist_ok=True)
IMG = PROJ / "data/A1-11/input/t3-page1.jpg"


def save(name, resp, extra=None):
    data = resp.get("data")
    doc = dict(status=resp["status"], seconds=resp["seconds"], request=resp["request_meta"],
               usage=(data or {}).get("usage") if isinstance(data, dict) else None,
               response=data if data is not None else resp["raw"][:2000])
    if extra:
        doc.update(extra)
    (OUT / f"{name}.json").write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf8")
    txt = extract_chat_text(resp)
    print(name, "status", resp["status"], "sec", resp["seconds"], "textlen", len(txt), "head", repr(txt[:150]).replace("\n", " "), flush=True)


def main():
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which in ("all", "vl_text"):
        r = chat_images("qwen-vl-ocr-2025-11-20", [IMG], "请提取图片中的所有文字内容，按行输出，只输出文字，不要输出坐标。", max_tokens=4096)
        save("vl_text_only", r)
    if which in ("all", "vl_native"):
        r = native_ocr("qwen-vl-ocr-2025-11-20", IMG, task="advanced_recognition")
        t, w = extract_native_ocr(r)
        print("  native words", len(w) if w else None, "text head", repr(t[:200]), flush=True)
        save("vl_native_adv", r, dict(words_info_len=len(w) if w else 0, first_words=(w or [])[:3]))
    if which in ("all", "q35_native"):
        r = native_ocr("qwen3.5-ocr", IMG, task="advanced_recognition")
        t, w = extract_native_ocr(r)
        print("  native words", len(w) if w else None, "text head", repr(t[:200]), flush=True)
        save("q35_native_adv", r, dict(words_info_len=len(w) if w else 0, first_words=(w or [])[:3]))
    if which in ("all", "q35_loc"):
        r = chat_images("qwen3.5-ocr", [IMG], "定位所有的文字行，并且返回每个文字行的边界框和文字内容。请只输出 JSON 数组，格式为 [{\"bbox_2d\":[x1,y1,x2,y2],\"text\":\"...\"}]，其中坐标为 0-1000 归一化坐标，按阅读顺序排列。", max_tokens=12000)
        data = r.get("data") or {}
        try:
            fin = data["choices"][0].get("finish_reason")
        except Exception:
            fin = None
        save("q35_loc_12k", r, dict(finish=fin))


if __name__ == "__main__":
    main()
