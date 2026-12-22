"""Probe qwen-vl-ocr localization on T4 page1 to see whether it recognizes Q5 C/D and Q6 set formulas."""
import json, sys, time
from pathlib import Path
from PIL import Image
HERE = Path(__file__).resolve().parent
PROJ = HERE.parents[1]
sys.path.insert(0, str(PROJ / "scripts/A1-13"))
from qwen_client import native_ocr
from ocr_extract import parse_qvl_native

OUT = PROJ / "data/A1-14/qwen_vl_probe"
OUT.mkdir(parents=True, exist_ok=True)
img = PROJ / "data/A1-14/input/t4-page1.jpg"
w, h = Image.open(img).size
r = native_ocr("qwen-vl-ocr-2025-11-20", img, task="advanced_recognition")
(OUT / "t4_p1_raw.json").write_text(json.dumps(r.get("data"), ensure_ascii=False, indent=2), encoding="utf8")
try:
    lines, fin, chars = parse_qvl_native(r["data"], w, h)
except Exception as e:
    txt = r["data"]["output"]["choices"][0]["message"]["content"][0]["ocr_result"]["processed_text"]
    print("PARSE ERR", type(e).__name__, e)
    pos = int(str(e).split("char ")[-1].rstrip(")")) if "char " in str(e) else 0
    print("context:", repr(txt[max(0,pos-120):pos+120]))
    print("tail:", repr(txt[-300:]))
    print("finish:", r["data"]["output"]["choices"][0].get("finish_reason"), "sec", r["seconds"])
    lines, fin, chars = [], None, len(txt)
doc = dict(image=img.name, width=w, height=h, status=r["status"], seconds=r["seconds"],
           usage=(r.get("data") or {}).get("usage"), finish=fin, lines=lines)
(OUT / "t4_p1_loc.json").write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf8")
print("status", r["status"], "sec", r["seconds"], "lines", len(lines), "finish", fin, "usage", doc["usage"])
for ln in lines:
    x0, y0, x1, y1 = ln["bbox_px"]
    if 700 <= y0 <= 1030 and x1 < 830:
        print([round(v) for v in ln["bbox_px"]], repr(ln["text"])[:100])
