"""A1-08 runner: frozen v6 splitter on independent test set electronic_v2.

Inference inputs: raw page images only. From dataset.json only the task
grouping (task id, source_id, ordered page file names) is read; no bboxes,
question ids, kinds, labels or manifest annotations are opened.
Writes predictions/anomalies/timing/crops under data/A1-08/.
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
DATA = PROJ / "data/A1-08"
SCRIPT = HERE / "split_images_v6.py"
CACHE = DATA / "ocr_cache"
DATASET = PROJ / "datasets/test/electronic_v2"


def sha256_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load_mod():
    spec = importlib.util.spec_from_file_location("v6_split_images", SCRIPT)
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
    ap.add_argument("--tag", default="cold", help="run label: cold (default) or warm cache rerun")
    args = ap.parse_args()
    tag = args.tag

    CACHE.mkdir(parents=True, exist_ok=True)
    pred_crops = DATA / "crops" / f"{tag}_predicted"
    pred_crops.mkdir(parents=True, exist_ok=True)

    info = json.loads((DATASET / "dataset.json").read_text(encoding="utf8"))
    # only task grouping: {task, source_id, files}; annotations are never touched
    groups = [dict(task=t["task"], source_id=t["source_id"], files=list(t["files"])) for t in info["tasks"]]

    mod = load_mod()
    tasks, timings = [], []
    for g in groups:
        ti = g["task"]
        paths, names, images = [], [], []
        for pi, name in enumerate(g["files"], 1):
            p = DATA / "input" / Path(name).name
            assert p.exists(), p
            names.append(p.name)
            paths.append(p)
            images.append(Image.open(p))
        t0 = time.perf_counter()
        questions, anomalies = mod.split_with_anomalies(paths)
        wall = time.perf_counter() - t0
        for q in questions:
            out = pred_crops / f"{ti}-auto-{q['id']:02d}.png"
            render(images, q, out)
            q["full_image"] = f"crops/{tag}_predicted/{out.name}"
        tasks.append(dict(task=ti, source_id=g["source_id"], images=names, seconds=round(wall, 3),
                          questions=questions, anomalies=anomalies))
        timings.append(dict(task=ti, source_id=g["source_id"], pages=len(paths), seconds=round(wall, 3),
                            predicted_questions=len(questions),
                            predicted_fragments=sum(len(q["fragments"]) for q in questions),
                            anomalies=len(anomalies)))
        print(tag, "task", ti, g["source_id"], "pages", len(paths), "sec", round(wall, 2),
              "pred q", len(questions), "frags", sum(len(q["fragments"]) for q in questions),
              "anom", [a["code"] for a in anomalies], flush=True)

    suffix = "" if tag == "cold" else f"_{tag}"
    (DATA / f"predictions{suffix}.json").write_text(
        json.dumps(dict(tasks=tasks), ensure_ascii=False, indent=2), encoding="utf8")
    (DATA / f"timing{suffix}.json").write_text(
        json.dumps(dict(tag=tag, total_seconds=round(sum(x["seconds"] for x in timings), 3), tasks=timings),
                   ensure_ascii=False, indent=2), encoding="utf8")
    freeze = dict(
        experiment="A1-08", tag=tag, script="scripts/A1-08/frozen/split_images_v6.py",
        script_sha256=sha256_file(HERE / "frozen/split_images_v6.py"),
        run_at=datetime.now().astimezone().isoformat(timespec="seconds"),
        python=platform.python_version(),
        algorithm="OCR + rules v6: frozen from A1-06 (v5 enhancements + overlap-boundary multi-region resolve)",
        rapidocr="rapidocr_onnxruntime (unchanged from A1-04; local CPU 2/1 threads)",
        dataset="electronic_v2 (A1-07, 10 tasks / 31 pages)",
        inference_inputs="raw page images only; no bbox/question/kinds/manifest annotations read",
        total_seconds=round(sum(x["seconds"] for x in timings), 3),
    )
    (DATA / f"freeze{suffix}.json").write_text(json.dumps(freeze, ensure_ascii=False, indent=2), encoding="utf8")
    print("TOTAL seconds", freeze["total_seconds"])


if __name__ == "__main__":
    main()
