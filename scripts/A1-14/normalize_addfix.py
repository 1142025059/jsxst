"""A1-14: map digits-only predicted numbers on a 加试 page to reference convention 加试1..,
using evidence from candidate OCR text (page title contains 加试). Evaluation-only normalization."""
import json, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJ = HERE.parents[1]
BASE = PROJ / "data/A1-14"


def main(src_tag, dst_tag):
    src = BASE / src_tag / "predictions.json"
    dst = BASE / dst_tag
    dst.mkdir(parents=True, exist_ok=True)
    pred = json.loads(src.read_text(encoding="utf8"))
    for t in pred["tasks"]:
        ti = t["task"]
        blocks = json.loads((BASE / f"candidates/t{ti}/blocks.json").read_text(encoding="utf8"))["blocks"]
        jiashe_pages = {b["page"] for b in blocks if "加试" in b["text"]}
        for q in t["questions"]:
            pages = {f["page"] for f in q["fragments"]}
            if pages and pages.issubset(jiashe_pages) and str(q["number"]).isdigit():
                q["number"] = f"加试{q['number']}"
    (dst / "predictions.json").write_text(json.dumps(pred, ensure_ascii=False, indent=2), encoding="utf8")
    print("wrote", dst, "jiashe mapping applied")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
