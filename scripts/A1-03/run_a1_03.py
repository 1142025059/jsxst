"""A1-03: run v4 candidate splitter on the same clean_math_v1/dev 5 tasks / 15 pages."""
import hashlib
import importlib.util
import json
import platform
import shutil
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
PROJ = HERE.parents[1]
LEGACY_DATA = PROJ / "data/a1_ocr"
DEV = LEGACY_DATA / "local/clean_math_v1/dev"
DATA = PROJ / "data/A1-03"
FROZEN = HERE / "split_images_v4.py"
CACHE = DATA / "ocr_cache"


def sha256_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load_mod():
    spec = importlib.util.spec_from_file_location("v4_split_images", FROZEN)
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
    CACHE.mkdir(parents=True, exist_ok=True)
    (DATA / "crops/predicted").mkdir(parents=True, exist_ok=True)
    (DATA / "crops/reference").mkdir(parents=True, exist_ok=True)

    manifest = json.loads((DEV / "manifest.json").read_text(encoding="utf8"))
    groups = defaultdict(list)
    order = []
    for r in manifest:
        groups[r["source_id"]].append(r)
        if r["source_id"] not in order:
            order.append(r["source_id"])
    for sid in order:
        groups[sid].sort(key=lambda r: r["page_number"])

    mod = load_mod()
    tasks, refs, timings = [], [], []
    for ti, sid in enumerate(order, 1):
        pages = groups[sid]
        paths, names, images = [], [], []
        for pi, r in enumerate(pages, 1):
            src = DEV / r["file"]
            dst = DATA / "input" / f"t{ti}-page{pi}.jpg"
            if not dst.exists():
                shutil.copyfile(src, dst)
            assert sha256_file(src) == r["sha256"], src
            assert sha256_file(dst) == r["sha256"], dst
            names.append(dst.name)
            paths.append(dst)
            images.append(Image.open(dst))

        gold = []
        for pi, r in enumerate(pages, 1):
            for label, kind, box in zip(r["question_ids"], r["kinds"], r["bboxes"], strict=True):
                if kind == "whole":
                    gold.append(dict(id=len(gold) + 1, number=label, fragments=[]))
                else:
                    assert gold and gold[-1]["number"] == label, (sid, r["file"], label, kind)
                gold[-1]["fragments"].append(dict(page=pi, bbox=list(box)))

        t0 = time.perf_counter()
        questions = mod.split(paths)
        wall = time.perf_counter() - t0

        for q in questions:
            out = DATA / "crops/predicted" / f"t{ti}-auto-{q['id']:02d}.png"
            render(images, q, out)
            q["full_image"] = f"crops/predicted/{out.name}"
        for q in gold:
            out = DATA / "crops/reference" / f"t{ti}-ref-{q['id']:02d}.png"
            render(images, q, out)
            q["full_image"] = f"crops/reference/{out.name}"

        tasks.append(dict(task=ti, source_id=sid, images=names, seconds=round(wall, 3), questions=questions))
        refs.append(dict(task=ti, source_id=sid, questions=gold))
        timings.append(dict(task=ti, source_id=sid, pages=len(pages), seconds=round(wall, 3),
                            predicted_questions=len(questions),
                            predicted_fragments=sum(len(q["fragments"]) for q in questions)))
        print("task", ti, sid, "pages", len(pages), "seconds", round(wall, 2),
              "pred q", len(questions), "frags", sum(len(q["fragments"]) for q in questions),
              "ref q", len(gold), "frags", sum(len(q["fragments"]) for q in gold), flush=True)

    (DATA / "predictions.json").write_text(json.dumps(dict(tasks=tasks), ensure_ascii=False, indent=2), encoding="utf8")
    (DATA / "reference.json").write_text(json.dumps(dict(tasks=refs), ensure_ascii=False, indent=2), encoding="utf8")

    import onnxruntime, numpy, PIL
    freeze = dict(
        experiment="A1-03",
        candidate="OCR + rule splitting v4 (candidate improvements over A1-02 frozen v3)",
        based_on="A1-02 frozen v3 sha256 1f5ec832599745888284352e55d23d753575cc606193edac9039a7d38519085b",
        script="scripts/A1-03/split_images_v4.py",
        script_sha256=sha256_file(FROZEN),
        run_at=datetime.now().astimezone().isoformat(timespec="seconds"),
        python=platform.python_version(),
        onnxruntime=onnxruntime.__version__,
        numpy=numpy.__version__,
        pillow=PIL.__version__,
        rapidocr="rapidocr_onnxruntime (local CPU, version per installed dist)",
        dataset="clean_math_v1/dev",
        dataset_manifest=str(DEV / "manifest.json"),
        dataset_manifest_sha256=sha256_file(DEV / "manifest.json"),
        ocr_cache_note="Column OCR cache copied from A1-02 for identical column bytes; newly added local patch crops are cached in data/A1-03/ocr_cache. Wall seconds reflect warm cache and are not comparable to cold baseline timing.",
        tasks=timings,
        total_seconds=round(sum(t["seconds"] for t in timings), 3),
        changes=[
            "anchor regex boundary-aware, rejects decimals like 25.0",
            "anchor column x-cluster filter",
            "sequence consistency check (+1 or gap 2..4), reject out-of-sequence candidates",
            "Chinese numeral question markers promoted when no Arabic anchors (加试1..4)",
            "pixel footer detection (bottom trailing short cluster) + OCR footer",
            "expected-number guided top-of-column gutter local OCR (2x)",
            "guard continuation when section heading above first marker",
            "gap probe accepts bare number returned by local patch OCR (e.g. '11')",
        ],
        note="Algorithm v4 is a new candidate in A1-03; A1-02 frozen v3 baseline untouched. No LLM, test split untouched.",
    )
    (DATA / "freeze.json").write_text(json.dumps(freeze, ensure_ascii=False, indent=2), encoding="utf8")
    print("FREEZE", json.dumps(freeze, ensure_ascii=False))


if __name__ == "__main__":
    main()
