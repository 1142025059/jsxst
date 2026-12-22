"""A1-04: first (cold) run of frozen v4 splitter on clean_math_v1/test.

Inference reads ONLY raw page images. It never opens test/manifest.json or any
annotation/reference file. Task grouping is derived from image filenames
(`<source_id>-p<NN>.jpg`), one exam paper = one Task.

OCR timing is split into real inference (cache miss) and cache hit by wrapping
the module-level `ocr` without changing the frozen algorithm module.
"""
import argparse
import hashlib
import importlib.util
import json
import platform
import re
import shutil
import time
from collections import defaultdict
from datetime import datetime
from io import BytesIO
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
PROJ = HERE.parents[1]
LEGACY_DATA = PROJ / "data/a1_ocr"
TEST = LEGACY_DATA / "local/clean_math_v1/test"
DATA = PROJ / "data/A1-04"
FROZEN = HERE / "frozen/split_images_v4.py"
CACHE = DATA / "ocr_cache"
FROZEN_SHA = "919a6c5ef4af28e052215711e6dbaa23bf55eaf429af776595291d05cb222a33"


def sha256_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load_mod():
    spec = importlib.util.spec_from_file_location("v4_split_images_frozen", FROZEN)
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


def discover_tasks():
    """Group test images by filename prefix, ordered by page number. No manifest read."""
    groups = defaultdict(list)
    order = []
    for p in sorted(TEST.glob("*.jpg")):
        m = re.match(r"^(.*)-p(\d+)\.jpg$", p.name)
        if not m:
            continue
        sid, page = m.group(1), int(m.group(2))
        if sid not in groups:
            order.append(sid)
        groups[sid].append((page, p))
    tasks = []
    for sid in order:
        pages = sorted(groups[sid], key=lambda x: x[0])
        tasks.append((sid, [p for _, p in pages], [n for n, _ in pages]))
    return tasks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--warm", action="store_true", help="rerun against existing cache, write warm_* files only")
    args = ap.parse_args()

    CACHE.mkdir(parents=True, exist_ok=True)
    (DATA / "input").mkdir(parents=True, exist_ok=True)
    (DATA / "crops/predicted").mkdir(parents=True, exist_ok=True)

    assert sha256_file(FROZEN) == FROZEN_SHA, "frozen algorithm hash mismatch"

    mod = load_mod()
    orig_ocr = mod.ocr

    current = {"task": 0}
    stat = defaultdict(lambda: dict(calls=0, cache_hit_calls=0, cache_hit_seconds=0.0,
                                    inference_calls=0, inference_seconds=0.0))

    def timed_ocr(im):
        # Same cache key/logic as frozen ocr(); only measures whether this call hits cache.
        buf0 = BytesIO()
        im.save(buf0, "PNG")
        probe = CACHE / (hashlib.sha256(buf0.getvalue()).hexdigest() + ".json")
        cached = probe.exists()
        t0 = time.perf_counter()
        rows = orig_ocr(im)
        dt = time.perf_counter() - t0
        s = stat[current["task"]]
        s["calls"] += 1
        if cached:
            s["cache_hit_calls"] += 1
            s["cache_hit_seconds"] += dt
        else:
            s["inference_calls"] += 1
            s["inference_seconds"] += dt
        return rows

    mod.ocr = timed_ocr

    tasks, timings = [], []
    for ti, (sid, srcs, page_nums) in enumerate(discover_tasks(), 1):
        paths, names, images = [], [], []
        for pi, src in enumerate(srcs, 1):
            dst = DATA / "input" / f"t{ti}-page{pi}.jpg"
            if not dst.exists():
                shutil.copyfile(src, dst)
            assert sha256_file(src) == sha256_file(dst), dst
            names.append(dst.name)
            paths.append(dst)
            images.append(Image.open(dst))

        current["task"] = ti
        t0 = time.perf_counter()
        questions = mod.split(paths)
        wall = time.perf_counter() - t0

        s = stat[ti]
        ocr_total = s["cache_hit_seconds"] + s["inference_seconds"]
        timing = dict(
            task=ti, source_id=sid, pages=len(paths), seconds=round(wall, 3),
            ocr_calls=s["calls"],
            cache_hit_calls=s["cache_hit_calls"], cache_hit_seconds=round(s["cache_hit_seconds"], 3),
            inference_calls=s["inference_calls"], inference_seconds=round(s["inference_seconds"], 3),
            non_ocr_seconds=round(max(0.0, wall - ocr_total), 3),
            predicted_questions=len(questions),
            predicted_fragments=sum(len(q["fragments"]) for q in questions),
        )
        timings.append(timing)

        for q in questions:
            out = DATA / "crops/predicted" / f"t{ti}-auto-{q['id']:02d}.png"
            render(images, q, out)
            q["full_image"] = f"crops/predicted/{out.name}"

        tasks.append(dict(task=ti, source_id=sid, images=names, page_numbers=page_nums,
                          seconds=round(wall, 3), questions=questions))
        print("task", ti, sid, "pages", len(paths), "wall", round(wall, 2),
              "infer", timing["inference_calls"], round(timing["inference_seconds"], 2),
              "hit", timing["cache_hit_calls"], round(timing["cache_hit_seconds"], 2),
              "non_ocr", timing["non_ocr_seconds"],
              "pred q", timing["predicted_questions"], "frags", timing["predicted_fragments"], flush=True)

    if args.warm:
        (DATA / "warm_predictions.json").write_text(json.dumps(dict(tasks=tasks), ensure_ascii=False, indent=2), encoding="utf8")
        (DATA / "timing_warm.json").write_text(json.dumps(dict(mode="warm_rerun", tasks=timings,
            total_seconds=round(sum(t["seconds"] for t in timings), 3)), ensure_ascii=False, indent=2), encoding="utf8")
        print("WARM", json.dumps(timings, ensure_ascii=False))
        return

    # Guard: first cold run must have zero cache hits.
    assert sum(t["cache_hit_calls"] for t in timings) == 0, "cold run unexpectedly hit OCR cache"
    (DATA / "predictions.json").write_text(json.dumps(dict(tasks=tasks), ensure_ascii=False, indent=2), encoding="utf8")
    (DATA / "timing_cold.json").write_text(json.dumps(dict(mode="cold_first_run", tasks=timings,
        total_seconds=round(sum(t["seconds"] for t in timings), 3)), ensure_ascii=False, indent=2), encoding="utf8")

    import numpy, onnxruntime, PIL
    input_files = []
    for t in tasks:
        for n in t["images"]:
            p = DATA / "input" / n
            input_files.append(dict(name=n, bytes=p.stat().st_size, sha256=sha256_file(p)))
    freeze = dict(
        experiment="A1-04",
        purpose="independent test acceptance of frozen A1-03 v4 OCR+rule splitter",
        algorithm="scripts/A1-04/frozen/split_images_v4.py (byte-identical copy of A1-03 v4)",
        algorithm_source="scripts/A1-03/split_images_v4.py",
        script_sha256=sha256_file(FROZEN),
        copy_of_sha256="919a6c5ef4af28e052215711e6dbaa23bf55eaf429af776595291d05cb222a33",
        run_at=datetime.now().astimezone().isoformat(timespec="seconds"),
        python=platform.python_version(),
        onnxruntime=onnxruntime.__version__,
        numpy=numpy.__version__,
        pillow=PIL.__version__,
        rapidocr="rapidocr_onnxruntime (local CPU, RapidOCR(intra_op_num_threads=2, inter_op_num_threads=1))",
        dataset="clean_math_v1/test (12 pages, 4 papers)",
        test_dir=str(TEST.relative_to(PROJ)).replace("\\", "/"),
        manifest_read_during_inference=False,
        inference_inputs="raw page images only (copies from test/*.jpg; grouping from filenames)",
        evaluation_criteria=dict(
            source="A1-03 evaluate_a1_03.py (unchanged)",
            matching="group by (question number, occurrence index) in order",
            ink_px_tolerance=30,
            iou_info_only=0.8,
            definition="content_mismatch if paired fragments differ by >30 ink pixels or page sequence differs; "
                       "margin_only if only IoU<0.8 while ink diff <=30px",
        ),
        first_run_cache_state="data/A1-04/ocr_cache empty before first run; all OCR calls were real inference",
        input_images=input_files,
        tasks=timings,
        total_seconds=round(sum(t["seconds"] for t in timings), 3),
        note="No frozen algorithm/parameter change during test. No LLM. First cold result persisted and never overwritten.",
    )
    (DATA / "freeze.json").write_text(json.dumps(freeze, ensure_ascii=False, indent=2), encoding="utf8")
    print("FREEZE", json.dumps(freeze, ensure_ascii=False))


if __name__ == "__main__":
    main()
