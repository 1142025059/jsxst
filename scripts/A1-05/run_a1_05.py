"""A1-05 runner: frozen v5 splitter on dev (regression) or test (independent).

The splitter reads only raw page images; no annotation is opened here.
Writes predictions/anomalies/timing/crops under data/A1-05/<mode>_*.
"""
import argparse
import hashlib
import importlib.util
import json
import platform
import time
from datetime import datetime
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
PROJ = HERE.parents[1]
ROOT = PROJ.parents[1]
DATA = PROJ / "data/A1-05"
SCRIPT = HERE / "split_images_v5.py"
CACHE = DATA / "ocr_cache"


def sha256_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load_mod():
    spec = importlib.util.spec_from_file_location("v5_split_images", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.CACHE = CACHE
    return mod


def render(images, q, out_path):
    parts = [images[f["page"] - 1].crop(f["bbox"]) for f in q["fragments"]]
    canvas = Image.new("RGB", (max(p.width for p in parts) + 20, sum(p.height + 12 for p in parts) + 8), "white")
    y = 10
    for p in parts:
        canvas.paste(p, (10, y))
        y += p.height + 12
    canvas.save(out_path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "test"], default="dev")
    args = ap.parse_args()
    mode = args.split
    if mode == "dev":
        base_pred = PROJ / "data/A1-03/predictions.json"
        input_dir = DATA / "input"
    else:
        base_pred = PROJ / "data/A1-04/predictions.json"
        input_dir = DATA / "test_input"

    CACHE.mkdir(parents=True, exist_ok=True)
    pred_crops = DATA / "crops" / f"{mode}_predicted"
    pred_crops.mkdir(parents=True, exist_ok=True)

    mod = load_mod()
    base_tasks = json.loads(base_pred.read_text(encoding="utf8"))["tasks"]
    tasks, timings = [], []
    for t in base_tasks:
        ti = t["task"]
        paths, names, images = [], [], []
        for pi, name in enumerate(t["images"], 1):
            p = input_dir / name
            assert p.exists(), p
            names.append(name)
            paths.append(p)
            images.append(Image.open(p))
        t0 = time.perf_counter()
        questions, anomalies = mod.split_with_anomalies(paths)
        wall = time.perf_counter() - t0
        for q in questions:
            out = pred_crops / f"t{ti}-auto-{q['id']:02d}.png"
            render(images, q, out)
            q["full_image"] = f"crops/{mode}_predicted/{out.name}"
        tasks.append(dict(task=ti, source_id=t["source_id"], images=names, seconds=round(wall, 3),
                          questions=questions, anomalies=anomalies))
        timings.append(dict(task=ti, source_id=t["source_id"], pages=len(paths), seconds=round(wall, 3),
                            predicted_questions=len(questions),
                            predicted_fragments=sum(len(q["fragments"]) for q in questions),
                            anomalies=len(anomalies)))
        print(mode, "task", ti, t["source_id"], "sec", round(wall, 2),
              "pred q", len(questions), "frags", sum(len(q["fragments"]) for q in questions),
              "anom", [a["code"] for a in anomalies], flush=True)

    (DATA / f"{mode}_predictions.json").write_text(
        json.dumps(dict(tasks=tasks), ensure_ascii=False, indent=2), encoding="utf8")
    (DATA / f"{mode}_timing.json").write_text(
        json.dumps(dict(mode=mode, total_seconds=round(sum(x["seconds"] for x in timings), 3), tasks=timings),
                   ensure_ascii=False, indent=2), encoding="utf8")
    freeze = dict(
        experiment="A1-05", mode=mode, script="scripts/A1-05/split_images_v5.py",
        script_sha256=sha256_file(SCRIPT),
        run_at=datetime.now().astimezone().isoformat(timespec="seconds"),
        python=platform.python_version(),
        algorithm="OCR + rules v5: cross-column/page continuity, generalized 2x local OCR probes, "
                  "margin line filter, connected-component boundary guard, multi-region fragments, anomaly detection",
        rapidocr="rapidocr_onnxruntime (unchanged from A1-04; local CPU 2/1 threads)",
        dataset=("clean_math_v1/dev" if mode == "dev" else "clean_math_v1/test"),
        inference_inputs="raw page images only; no annotation/manifest read",
        total_seconds=round(sum(x["seconds"] for x in timings), 3),
    )
    (DATA / f"{mode}_freeze.json").write_text(json.dumps(freeze, ensure_ascii=False, indent=2), encoding="utf8")
    print("TOTAL seconds", freeze["total_seconds"])


if __name__ == "__main__":
    main()
