"""Build the standalone standard-annotation library for the 99 raw_data Task PDFs.

Output: service/app/references/raw_task_references.json (keyed by PDF sha256).
The library contains only standard annotations (question fragments in source-page
coordinates); inference paths never read annotations, evaluation/UI do.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import fitz

PROJ = Path(__file__).resolve().parents[2]
OUT = PROJ / "service/app/references/raw_task_references.json"


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def build_page_catalog() -> dict[str, dict]:
    pages: dict[str, dict] = {}

    def add_page(file_path: Path, item: dict, source_set: str, task_no: int | None = None):
        if not file_path.exists():
            return
        h = sha256_bytes(file_path.read_bytes())
        pages[h] = {
            "source_id": item.get("source_id") or file_path.name.rsplit("-p", 1)[0],
            "page_number": item.get("page_number"),
            "width": item.get("width"),
            "height": item.get("height"),
            "bboxes": item.get("bboxes") or [],
            "question_ids": item.get("question_ids") or [],
            "kinds": item.get("kinds") or [],
            "source_set": source_set,
            "task_no": task_no,
            "file_path": str(file_path),
        }

    # electronic_v1 (dev + test)
    for split in ("dev", "test"):
        root = PROJ / "data/a1_ocr/local/clean_math_v1" / split
        manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        for item in manifest:
            add_page(root / item["file"], item, f"electronic_v1/{split}")

    # electronic_v2..v6
    for name in ("electronic_v2", "electronic_v3", "electronic_v4", "electronic_v5", "electronic_v6"):
        root = PROJ / "datasets/test" / name
        manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        for item in manifest:
            add_page(root / item["file"], item, name)

    # base10 + new20 (A1-61 reference_source)
    for name in ("base", "base_new20"):
        root = PROJ / "data/A1-61" / name
        ref = json.loads((root / "reference_source.json").read_text(encoding="utf-8"))
        for task in ref["tasks"]:
            for pg in task["pages"]:
                add_page(root / "input" / pg["file"], pg, f"A1-61/{name}", task.get("task"))

    return pages


def build_questions(pages: list[dict]) -> list[dict]:
    """Group page-local bboxes into reference questions (whole / continuation)."""
    pages = sorted(pages, key=lambda p: p["page_number"])
    questions: list[dict] = []
    by_label: dict[str, list[dict]] = {}
    for pi, page in enumerate(pages, 1):
        n = min(len(page["bboxes"]), len(page["question_ids"]), len(page["kinds"]))
        for label, kind, box in zip(
            page["question_ids"][:n], page["kinds"][:n], page["bboxes"][:n], strict=True
        ):
            label = str(label).strip()
            bbox = [int(round(float(v))) for v in box]
            if kind == "whole" or label not in by_label or not by_label[label]:
                q = {"id": len(questions) + 1, "number": label, "fragments": []}
                questions.append(q)
                by_label.setdefault(label, []).append(q)
                q = by_label[label][-1]
            else:
                q = by_label[label][-1]
            q["fragments"].append({"page": pi, "bbox": bbox})
    return questions


def main() -> None:
    catalog = build_page_catalog()
    if len({v["source_id"] for v in catalog.values()}) != 99:
        raise SystemExit(f"expected 99 annotated source tasks, got {len({v['source_id'] for v in catalog.values()})}")

    library: dict[str, dict] = {}
    for task_no in range(1, 100):
        pdf_path = PROJ / "raw_data" / f"Task{task_no}.pdf"
        if not pdf_path.exists():
            raise SystemExit(f"missing {pdf_path}")
        doc = fitz.open(pdf_path)
        page_infos = []
        for page in doc:
            xref = page.get_images(full=True)[0][0]
            img = doc.extract_image(xref)["image"]
            h = sha256_bytes(img)
            info = catalog.get(h)
            if not info:
                raise SystemExit(f"Task{task_no}.pdf page has no matching annotation: {h}")
            page_infos.append(info)
        source_ids = {p["source_id"] for p in page_infos}
        if len(source_ids) != 1:
            raise SystemExit(f"Task{task_no}.pdf mixes source_ids: {source_ids}")
        page_infos.sort(key=lambda p: p["page_number"])
        source_id = next(iter(source_ids))
        questions = build_questions(page_infos)
        pages_meta = [
            {"page": i, "width": p.get("width"), "height": p.get("height"), "file": p.get("file_path")}
            for i, p in enumerate(page_infos, 1)
        ]
        library[sha256_bytes(pdf_path.read_bytes())] = {
            "raw_task": f"Task{task_no}",
            "source_id": source_id,
            "source_set": page_infos[0]["source_set"],
            "pages": pages_meta,
            "questions": questions,
        }

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(
        json.dumps(
            {
                "version": 1,
                "note": "Standard annotations for raw_data/Task1..Task99 (source-page coordinates; scale to task preview dimensions at evaluation).",
                "pdfs": library,
            },
            ensure_ascii=False,
            separators=(",", ":"),
        ),
        encoding="utf-8",
    )
    total_q = sum(len(v["questions"]) for v in library.values())
    total_pages = sum(len(v["pages"]) for v in library.values())
    print(f"wrote {OUT} pdfs={len(library)} pages={total_pages} questions={total_q}")


if __name__ == "__main__":
    main()