"""Rebuild pixel bboxes and crop images from existing strict result.json (no API calls)."""
import json
import sys
from pathlib import Path
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_examsplit_strict as R  # noqa: E402


def main():
    out = R.OUT
    docs = {}
    for tag, ti, cases in R.TASKS:
        work = out / "work" / f"{tag}_t{ti}"
        res = json.loads((work / "result.json").read_text(encoding="utf8"))
        base = R.BASE[tag]
        sizes = []
        for fn in res["images"]:
            with Image.open(base / "input" / fn) as im:
                sizes.append(list(im.size))
        res["page_sizes"] = {str(i + 1): s for i, s in enumerate(sizes)}
        for q in res["questions"]:
            for seg in q["segments"]:
                p = int(seg["page"])
                W, H = sizes[p - 1]
                nb = seg["normalized_bbox"]
                seg["size"] = [W, H]
                seg["pixel_bbox"] = [
                    max(0, min(W, int(round(nb[0] * W)))),
                    max(0, min(H, int(round(nb[1] * H)))),
                    max(0, min(W, int(round(nb[2] * W)))),
                    max(0, min(H, int(round(nb[3] * H)))),
                ]
        (work / "result.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf8")
        docs[(tag, ti)] = res

    crop_dir = out / "crops"
    crop_dir.mkdir(parents=True, exist_ok=True)
    cases_report = []
    for tag, ti, cases in R.TASKS:
        doc = docs[(tag, ti)]
        for num, label in cases:
            rec = R.crop_case(doc, num, label, crop_dir)
            rec.update({"tag": tag, "task": ti})
            cases_report.append(rec)
            print(json.dumps(rec, ensure_ascii=False))

    summary = json.loads((out / "summary.json").read_text(encoding="utf8"))
    summary["cases"] = cases_report
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf8")
    print("rebuilt crops:", len(cases_report))


if __name__ == "__main__":
    main()