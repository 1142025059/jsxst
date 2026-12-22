"""A1-61: extract last 20 selected new Tasks from upstream parquet shards into A1-61/base."""
import json, collections
from pathlib import Path
import pyarrow.parquet as pq
ROOT = Path(r"C:\workspace\interview\____offerGiveMe\project\jsxst")
RAW = ROOT / "data/A1-61/raw"
BASE = ROOT / "data/A1-61/base_new20"
SEL = json.loads((ROOT / "data/A1-60/new30_tasks.json").read_text(encoding="utf8"))["tasks"][10:30]
IDS = [t["source_id"] for t in SEL]
def main():
    inp = BASE / "input"; inp.mkdir(parents=True, exist_ok=True)
    rows_by_sid = collections.defaultdict(list)
    for shard in sorted(RAW.glob("train-*.parquet")):
        tbl = pq.read_table(shard)
        for r in tbl.to_pylist():
            if r["source_id"] in IDS:
                rows_by_sid[r["source_id"]].append(r)
    assert len(rows_by_sid) == 20, len(rows_by_sid)
    ref_tasks, tasks_map, task_meta = [], {}, []
    for ti, t in enumerate(SEL, 1):
        sid = t["source_id"]
        rs = sorted(rows_by_sid[sid], key=lambda r: int(r["page_number"]))
        files, pages_meta = [], []
        q_order, q_frags = [], collections.defaultdict(list)
        for r in rs:
            pno = int(r["page_number"])
            fn = f"{sid}-p{pno:02d}.jpg"
            (inp / fn).write_bytes(r["image"]["bytes"])
            files.append(fn)
            pages_meta.append(dict(file=fn, source_id=sid, page_id=r["page_id"], split_group=str(r["split_group"]),
                                   subject=r["subject"], page_number=pno, width=int(r["width"]), height=int(r["height"]),
                                   bboxes=r["bboxes"], question_ids=r["question_ids"], kinds=r["kinds"],
                                   category_ids=r["category_ids"], yolo_labels=r["yolo_labels"],
                                   human_verified=str(r.get("human_verified", "False")), revision="main"))
            for b, q, k in zip(r["bboxes"], r["question_ids"], r["kinds"]):
                if str(q) not in q_order: q_order.append(str(q))
                q_frags[str(q)].append(dict(page=pno, bbox=[int(round(v)) for v in b], kind=k))
        questions = [dict(id=qi, number=str(q), fragments=[dict(page=f["page"], bbox=f["bbox"]) for f in q_frags[q]])
                     for qi, q in enumerate(q_order, 1)]
        ref_tasks.append(dict(task=ti, source_id=sid, pages=pages_meta, questions=questions))
        tasks_map[str(ti)] = files
        task_meta.append(dict(task=ti, source_id=sid, pages=len(rs), questions=len(q_order),
                              fragments=sum(len(r["kinds"]) for r in rs),
                              continuations=sum(r["kinds"].count("continuation") for r in rs), files=files))
    (BASE / "tasks.json").write_text(json.dumps(tasks_map, ensure_ascii=False, indent=2), encoding="utf8")
    (BASE / "reference_source.json").write_text(json.dumps(dict(tasks=ref_tasks), ensure_ascii=False, indent=2), encoding="utf8")
    (BASE / "new20_meta.json").write_text(json.dumps(dict(tasks=task_meta), ensure_ascii=False, indent=2), encoding="utf8")
    print("BUILT", len(ref_tasks), "tasks", sum(t["pages"] for t in task_meta), "pages", sum(t["questions"] for t in task_meta), "questions")
    for t in task_meta: print(t["task"], t["source_id"], t["pages"], t["questions"])
if __name__ == "__main__": main()
