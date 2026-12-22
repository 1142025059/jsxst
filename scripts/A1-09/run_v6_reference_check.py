"""Compute the OCR+rule v6 reference result on the same 3-Task tier (for comparison only)."""
import importlib.util
import json
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJ = HERE.parents[1]
DATA = PROJ / "data/A1-09"
INPUT = DATA / "input"
V6 = PROJ / "scripts/A1-06/split_images_v6.py"
OUT_DIR = DATA / "baseline_v6"
CACHE = OUT_DIR / "ocr_cache"
TASKS = [
    dict(task=1, images=["t1-page1.jpg"]),
    dict(task=2, images=["t2-page1.jpg", "t2-page2.jpg"]),
    dict(task=3, images=["t3-page1.jpg"]),
]


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    spec = importlib.util.spec_from_file_location("v6", V6)
    v6 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(v6)
    v6.CACHE = CACHE
    tasks = []
    for t in TASKS:
        t0 = time.perf_counter()
        qs, anoms = v6.split_with_anomalies([INPUT / n for n in t["images"]])
        sec = round(time.perf_counter() - t0, 3)
        print("baseline v6 task", t["task"], "q", len(qs), "frag", sum(len(q["fragments"]) for q in qs), "sec", sec, flush=True)
        tasks.append(dict(task=t["task"], images=t["images"], questions=qs, anomalies=anoms, seconds=sec))
    (OUT_DIR / "predictions.json").write_text(json.dumps(dict(experiment="A1-09-baseline-v6", tasks=tasks), ensure_ascii=False, indent=2), encoding="utf8")
    print("saved", OUT_DIR / "predictions.json")


if __name__ == "__main__":
    main()
