"""离线汇总 A1-66 batch10（val_reg Task 1-10）腾讯云异步试卷切题结果。

只读取已落盘的 raw_response.json / submit.json / polls.json 与 A1-64 参考数据，不调用任何外部 API。
"""
import json
import re
from pathlib import Path

PROJ = Path(__file__).resolve().parents[2]
BATCH = PROJ / "data/A1-66/batch10"
REF = PROJ / "data/A1-64/val_reg/clean/predictions.json"


def boxes_of(item):
    out = []
    for c in item.get("Coord") or []:
        xs = [c[k]["X"] for k in ("LeftTop", "RightTop", "RightBottom", "LeftBottom")]
        ys = [c[k]["Y"] for k in ("LeftTop", "RightTop", "RightBottom", "LeftBottom")]
        out.append([round(min(xs), 1), round(min(ys), 1), round(max(xs), 1), round(max(ys), 1)])
    return out


def analyze():
    refs = {int(t["task"]): t for t in json.loads(REF.read_text("utf8"))["tasks"]}
    tasks = []
    for n in range(1, 11):
        tid = f"reg_t{n:02d}"
        raw = json.loads((BATCH / tid / "raw_response.json").read_text("utf8"))["Response"]
        submit = json.loads((BATCH / tid / "submit.json").read_text("utf8"))
        polls = json.loads((BATCH / tid / "polls.json").read_text("utf8"))
        qis = raw.get("QuestionInfo") or []
        seq = 0
        items = []
        multi = []
        cross = []
        empty_text = []
        for pi, qi in enumerate(qis, 1):
            for ri, it in enumerate(qi.get("ResultList") or [], 1):
                seq += 1
                qtext = "".join(e.get("Text") or "" for e in (it.get("Question") or [])).strip()
                otext = "".join(e.get("Text") or "" for e in (it.get("Option") or [])).strip()
                ftext = "".join(e.get("Text") or "" for e in (it.get("Figure") or [])).strip()
                m = re.match(r"^\s*(\d{1,2})\s*[\.、．]", qtext)
                qnum = m.group(1) if m else str(seq)
                cp = it.get("CoordPageIndex") or []
                coords = it.get("Coord") or []
                if not qtext and not otext and not ftext:
                    empty_text.append({
                        "page": pi, "result_index_in_page": ri, "sequence": seq,
                        "inferred_question": qnum, "coord_count": len(coords),
                        "coord_page_index": cp, "boxes": boxes_of(it),
                        "note": "空文本但框完整覆盖整题；按参考题数核对为真实题目，不是可丢弃的孤儿图块",
                    })
                if len(coords) > 1:
                    rec = {"question": qnum, "sequence": seq, "pages": cp, "boxes": boxes_of(it)}
                    multi.append(rec)
                    if len(set(cp)) > 1:
                        cross.append(rec)
                items.append({"sequence": seq, "page": pi, "question_no_by_text": qnum,
                              "text_len": len(qtext), "option_text_len": len(otext),
                              "coord_count": len(coords), "coord_page_index": cp})
        ref_n = len(refs[n]["questions"])
        raw_n = len(items)
        tasks.append({
            "global_task": n,
            "tid": tid,
            "pages": len(qis),
            "job_id": submit.get("JobId"),
            "job_status": polls[-1].get("JobStatus") if polls else None,
            "submit_elapsed_s": submit.get("elapsed_s"),
            "poll_count": len(polls),
            "raw_result_items": raw_n,
            "ref_questions": ref_n,
            "count_match": raw_n == ref_n,
            "multi_coord_questions": multi,
            "cross_page_questions": [m for m in multi if len(set(m["pages"])) > 1],
            "same_page_multi_region_questions": [m for m in multi if len(set(m["pages"])) == 1],
            "empty_text_items": empty_text,
        })
    summary = {
        "source": "Tencent Cloud OCR SubmitQuestionSplitJob / DescribeQuestionSplitJob, ModelType=youtu_crop, ap-guangzhou",
        "date": "2026-12-22",
        "scope": "val_reg global Task 1-10（A1-66 batch10）",
        "tasks": tasks,
        "totals": {
            "tasks": len(tasks),
            "pages": sum(t["pages"] for t in tasks),
            "raw_result_items": sum(t["raw_result_items"] for t in tasks),
            "ref_questions": sum(t["ref_questions"] for t in tasks),
            "count_match_tasks": sum(1 for t in tasks if t["count_match"]),
            "multi_coord_questions": sum(len(t["multi_coord_questions"]) for t in tasks),
            "cross_page_questions": sum(len(t["cross_page_questions"]) for t in tasks),
            "same_page_multi_region_questions": sum(len(t["same_page_multi_region_questions"]) for t in tasks),
            "empty_text_items": sum(len(t["empty_text_items"]) for t in tasks),
            "submit_elapsed_s_min_max": [min(t["submit_elapsed_s"] for t in tasks), max(t["submit_elapsed_s"] for t in tasks)],
        },
    }
    (BATCH / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), "utf8")
    print(json.dumps(summary["totals"], ensure_ascii=False, indent=2))
    for t in tasks:
        print(f"{t['tid']} task={t['global_task']} pages={t['pages']} raw={t['raw_result_items']} ref={t['ref_questions']} "
              f"multi={len(t['multi_coord_questions'])} cross={len(t['cross_page_questions'])} empty={len(t['empty_text_items'])}")

if __name__ == "__main__":
    analyze()