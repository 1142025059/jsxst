import json, sys
from pathlib import Path
from PIL import Image
HERE = Path(__file__).resolve().parent
PROJ = HERE.parents[1]
sys.path.insert(0, str(PROJ / "scripts/A1-13"))
from qwen_client import native_ocr
OUT = PROJ / "data/A1-14/qwen_vl_probe"; OUT.mkdir(parents=True, exist_ok=True)
src = Image.open(PROJ / "data/A1-14/input/t4-page1.jpg").convert("RGB")
box = (70, 700, 850, 1040)
crop = src.crop(box); cp = OUT / "t4_q56_crop.jpg"; crop.save(cp, quality=92)
r = native_ocr("qwen-vl-ocr-2025-11-20", cp, task="advanced_recognition")
data = r.get("data") or {}
(OUT / "t4_q56_crop_raw.json").write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf8")
ch = data.get("output", {}).get("choices", [{}])[0]
part = ch.get("message", {}).get("content", [{}])[0]
txt = (part.get("ocr_result") or {}).get("processed_text") or part.get("text") or ""
print("status", r["status"], "sec", r["seconds"], "finish", ch.get("finish_reason"), "usage", data.get("usage"))
print("chars", len(txt)); print(txt[:1800]); print("...TAIL..."); print(txt[-400:])
