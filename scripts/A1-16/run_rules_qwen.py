"""A1-16: qwen3.5-ocr line rows + frozen v6 rule segmentation (NO grouping VLM)."""
import importlib.util, json, time
from pathlib import Path
from PIL import Image

HERE = Path(__file__).resolve().parent
PROJ = HERE.parents[1]
DATA = PROJ / "data/A1-16"
INPUT = DATA / "input"
OCR = DATA / "ocr_qwen35"
OUT = DATA / "rules_qwen35"
TASKS = {
    1: ["t1-page1.jpg", "t1-page2.jpg", "t1-page3.jpg", "t1-page4.jpg"],
    2: ["t2-page1.jpg", "t2-page2.jpg", "t2-page3.jpg", "t2-page4.jpg"],
    3: ["t3-page1.jpg", "t3-page2.jpg", "t3-page3.jpg"],
    4: ["t4-page1.jpg", "t4-page2.jpg"],
    5: ["t5-page1.jpg", "t5-page2.jpg"],
}

def load_mod():
    spec = importlib.util.spec_from_file_location("v6_rules_qwen", HERE / "split_rules_qwen.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    mod.CACHE = DATA / "ocr_cache"
    return mod

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "crops/predicted").mkdir(parents=True, exist_ok=True)
    mod = load_mod()
    tasks, timing = [], []
    for ti, imgs in TASKS.items():
        paths = [INPUT / n for n in imgs]
        images = [Image.open(p).convert("RGB") for p in paths]
        docs = {}
        for pi, n in enumerate(imgs, 1):
            docs[pi] = json.loads((OCR / f"t{ti}_p{pi}_loc.json").read_text(encoding="utf8"))
        mod.QWEN_LINES = docs
        mod.ANOMALIES = []
        t0 = time.perf_counter()
        questions, anomalies = mod.split_with_anomalies(paths)
        wall = round(time.perf_counter() - t0, 3)
        for q in questions:
            parts = [images[f["page"] - 1].crop(tuple(f["bbox"])) for f in q["fragments"]]
            canvas = Image.new("RGB", (max(p.width for p in parts) + 20, sum(p.height + 12 for p in parts) + 8), "white")
            yy = 10
            for p in parts:
                canvas.paste(p, (10, yy)); yy += p.height + 12
            op = OUT / f"crops/predicted/t{ti}-qr-{q['id']:02d}.png"
            canvas.save(op)
            q["full_image"] = f"crops/predicted/{op.name}"
        tasks.append(dict(task=ti, images=imgs, questions=questions, anomalies=anomalies,
                          seconds=wall, source_id="electronic_v1_dev_5task"))
        timing.append(dict(task=ti, seconds=wall, predicted_questions=len(questions),
                           predicted_fragments=sum(len(q["fragments"]) for q in questions),
                           anomalies=[a["code"] for a in anomalies]))
        print("T%d sec %.2f q=%d frag=%d anom=%s" % (ti, wall, len(questions),
              sum(len(q["fragments"]) for q in questions), [a["code"] for a in anomalies]), flush=True)
    doc = dict(experiment="A1-16", variant="rules_qwen35", model="qwen3.5-ocr rows + v6 rules (no grouping VLM)",
               tasks=tasks, total=dict(tasks=len(tasks), predicted_questions=sum(len(t["questions"]) for t in tasks),
                                       predicted_fragments=sum(len(q["fragments"]) for t in tasks for q in t["questions"]),
                                       seconds=round(sum(x["seconds"] for x in timing), 3)))
    (OUT / "predictions.json").write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf8")
    (OUT / "timing.json").write_text(json.dumps(dict(total=doc["total"], tasks=timing), ensure_ascii=False, indent=2), encoding="utf8")
    print("TOTAL", json.dumps(doc["total"], ensure_ascii=False))

if __name__ == "__main__":
    main()
