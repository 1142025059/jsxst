"""A1-21: on 加试 pages (candidate OCR page title contains 加试), map predicted
question numbers to reference convention 加试1..N in page order; evaluation-only normalization."""
import json, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJ = HERE.parents[1]
BASE = PROJ / "data/A1-21"
CAND = PROJ / "data/A1-21"


def main(src_tag, dst_tag):
    src = BASE / src_tag / "predictions.json"
    dst = BASE / dst_tag
    dst.mkdir(parents=True, exist_ok=True)
    pred = json.loads(src.read_text(encoding="utf8"))
    changed = []
    for t in pred["tasks"]:
        ti = t["task"]
        blocks = json.loads((CAND / f"candidates/t{ti}/blocks.json").read_text(encoding="utf8"))["blocks"]
        jiashe_pages = {b["page"] for b in blocks if "加试" in b["text"]}
        if not jiashe_pages:
            continue
        seq = [q for q in t["questions"] if q.get("fragments") and {f["page"] for f in q["fragments"]}.issubset(jiashe_pages)]
        for i, q in enumerate(seq, 1):
            new = f"加试{i}"
            if q["number"] != new:
                changed.append((q["id"], q["number"], new))
                q["number"] = new
    (dst / "predictions.json").write_text(json.dumps(pred, ensure_ascii=False, indent=2), encoding="utf8")
    print("wrote", dst, "mapped", changed)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
