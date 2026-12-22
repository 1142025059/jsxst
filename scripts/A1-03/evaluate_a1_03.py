"""A1-03 offline evaluation (v4 candidate vs same reference): structural matching + ink-content comparison.
Read-only on predictions/reference. Writes comparison.json and bad_cases.json.
"""
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
PROJ = HERE.parents[1]
DATA = PROJ / "data/A1-03"

INK_PX_TOL = 30          # <=30 ink pixels difference treated as boundary rounding (reviewed benign)
IOU_INFO = 0.80


def area(b):
    return max(0, b[2] - b[0]) * max(0, b[3] - b[1])


def inter(a, b):
    return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))


def grouped(items):
    out, counts, order = {}, defaultdict(int), []
    for q in items:
        label = str(q["number"])
        key = (label, counts[label])
        counts[label] += 1
        out[key] = q
        order.append(key)
    return out, order


_masks = {}


def get_mask(task_i, page, imgs):
    k = (task_i, page)
    if k not in _masks:
        _masks[k] = np.array(Image.open(DATA / "input" / imgs[page - 1]).convert("L")) < 170
    return _masks[k]


def ink_metrics(task_i, page, ref_bbox, pred_bbox, imgs):
    m = get_mask(task_i, page, imgs)
    H, W = m.shape

    def cl(b):
        x0, y0, x1, y1 = [int(round(v)) for v in b]
        return max(0, x0), max(0, y0), min(W, x1), min(H, y1)

    rx0, ry0, rx1, ry1 = cl(ref_bbox)
    px0, py0, px1, py1 = cl(pred_bbox)
    oy, ox = min(ry0, py0), min(rx0, px0)
    Hc, Wc = max(ry1, py1) - oy, max(rx1, px1) - ox
    if Hc <= 0 or Wc <= 0:
        return dict(ref_ink=0, pred_ink=0, miss_px=0, extra_px=0, miss_frac=0.0, extra_frac=0.0)
    R = np.zeros((Hc, Wc), bool)
    P = np.zeros_like(R)
    if ry1 > ry0 and rx1 > rx0:
        R[ry0 - oy:ry1 - oy, rx0 - ox:rx1 - ox] = m[ry0:ry1, rx0:rx1]
    if py1 > py0 and px1 > px0:
        P[py0 - oy:py1 - oy, px0 - ox:px1 - ox] = m[py0:py1, px0:px1]
    missed = int((R & ~P).sum())
    extra = int((P & ~R).sum())
    return dict(ref_ink=int(R.sum()), pred_ink=int(P.sum()), miss_px=missed, extra_px=extra,
                miss_frac=round(missed / max(1, int(R.sum())), 4),
                extra_frac=round(extra / max(1, int(P.sum())), 4))


CAUSES = {
    "footer_ocr_missed": dict(
        title="页脚文字未被 OCR 检出 → 最后一题吞入整行页脚",
        detail="第 4 页底部版权/页脚行没有出现在该栏 OCR 结果里（最后一条 OCR 行 y=1727，页面高 2400），"
               "footer 回退为页高 2400；Q19 的区间一直延伸到页面最后一个墨迹（y=2181），把页脚整行裁进题目。",
    ),
    "page_number_not_footer": dict(
        title="独立页码数字未达到 footer 阈值 → 最后一题吞入页码",
        detail="页脚只有一个数字“1”或“2”（OCR 置信度约 0.97–1.00），y≈2069，占页高 0.862；"
               "代码要求纯数字页码 y>0.94h 才当页脚（0.94×2400=2256），因此 footer 仍是 2400，"
               "最后一题 Q8 / Q11 的墨迹包围盒延伸到 y=2095，把页码拼进裁图。两页问题相同。",
    ),
    "non_arabic_numbering": dict(
        title="加试题用中文“一、二、三、四、”编号 → 整页 4 题无锚点、全部漏检",
        detail="第 3 页是“加试（B 卷）”，四道题题号为一、二、三、四（各 40/50 分）。"
               "anchors 只把中文数字+顿号当大题标题（marker 的题号为 None），不当小题号；"
               "本页没有任何阿拉伯数字题号，markers 为空 → 整页直接 continue。参考把四题记作 加试1–加试4。",
    ),
    "chart_decimal_labels": dict(
        title="柱状图刻度 25.0 / 20.0 / 15.0 被正则误判为 25、20、15 号题 → Q13 截断、Q14 丢失、Q15 错配",
        detail="第 1 页第 2 栏 OCR 把柱状图纵轴刻度识别为文本块 '25.0'、'20.0'、'15.0'，其左缘栏内 x=163/164，"
               "小于 0.24×756=181，满足左缘过滤；文本以 '25.'/'20.'/'15.' 开头，命中 ^(\\d{1,2})[.．、]，"
               "且未检查点后是否紧跟数字（小数）。于是插入假锚点 y=350/388/424。"
               "真 Q14 的 OCR 只返回碎片 '2c'(y=601,x=163)，无 '14.' 锚点 → Q14 缺失；"
               "真 Q15（y=664）成为同号第二次出现 → 多出 15#2。"
               "整体连锁：真 Q13(y=230..582) 被假锚点 25 在 y≈289 处拦腰截断，后续区间被切成 25、20、15 三段。",
    ),
    "no_flank_anchor": dict(
        title="新栏唯一题首行公式混排，OCR 丢失题号且无相邻锚点可补 → 整栏漏检",
        detail="任务 5 第 2 页第 3 栏只有第 20 题。OCR 识别首行公式时只返回碎片 '1一a'、'ac-a,c∈R，其中a>0.' 等，"
               "没有 '20.' 文本块；该栏 markers 为空（font=0）被跳过。与补漏号不同，这里是该栏第一题/唯一题，"
               "前后都没有同栏已识别锚点，触发不了 10→12 式补号。",
    ),
}

CASE_CAUSE = {
    (2, "19", 0): "footer_ocr_missed",
    (3, "8", 0): "page_number_not_footer",
    (3, "11", 0): "page_number_not_footer",
    (3, "加试1", 0): "non_arabic_numbering",
    (3, "加试2", 0): "non_arabic_numbering",
    (3, "加试3", 0): "non_arabic_numbering",
    (3, "加试4", 0): "non_arabic_numbering",
    (4, "13", 0): "chart_decimal_labels",
    (4, "14", 0): "chart_decimal_labels",
    (4, "15", 0): "chart_decimal_labels",
    (4, "15", 1): "chart_decimal_labels",
    (4, "25", 0): "chart_decimal_labels",
    (4, "20", 0): "chart_decimal_labels",
    (4, "20", 1): "chart_decimal_labels",
    (5, "20", 0): "no_flank_anchor",
}


def main():
    pred = json.loads((DATA / "predictions.json").read_text(encoding="utf8"))["tasks"]
    ref = json.loads((DATA / "reference.json").read_text(encoding="utf8"))["tasks"]
    summaries, cases, benign_margin = [], [], []
    for task, gold in zip(pred, ref, strict=True):
        ti = task["task"]
        imgs = task["images"]
        g, go = grouped(gold["questions"])
        p, po = grouped(task["questions"])
        keys = list(dict.fromkeys(go + po))
        s = dict(task=ti, source_id=task["source_id"], pages=len(imgs), seconds=task.get("seconds"),
                 reference_questions=len(gold["questions"]),
                 reference_fragments=sum(len(q["fragments"]) for q in gold["questions"]),
                 predicted_questions=len(task["questions"]),
                 predicted_fragments=sum(len(q["fragments"]) for q in task["questions"]),
                 matched_keys=0, missing=0, extra=0, fragment_count_mismatch=0,
                 page_sequence_mismatch=0, content_mismatch=0, ok_questions=0,
                 margin_only=0, rows_total=len(keys))
        for key in keys:
            r, q = g.get(key), p.get(key)
            labels, metrics = [], []
            if r is not None and q is not None:
                s["matched_keys"] += 1
                rf, pf = r["fragments"], q["fragments"]
                if len(rf) != len(pf):
                    s["fragment_count_mismatch"] += 1
                    labels.append("fragment_count_mismatch")
                if [f["page"] for f in rf] != [f["page"] for f in pf]:
                    s["page_sequence_mismatch"] += 1
                    labels.append("page_sequence_mismatch")
                for a, b in zip(rf, pf):
                    ba, bb = a["bbox"], b["bbox"]
                    ia = inter(ba, bb)
                    iou = ia / max(1, area(ba) + area(bb) - ia)
                    if a["page"] == b["page"]:
                        met = ink_metrics(ti, a["page"], ba, bb, imgs)
                        met.update(pair=len(metrics) + 1, iou=round(iou, 4), same_page=True)
                    else:
                        met = dict(pair=len(metrics) + 1, iou=0.0, same_page=False,
                                   ref_ink=0, pred_ink=0, miss_px=0, extra_px=0, miss_frac=0.0, extra_frac=0.0)
                    metrics.append(met)
                bad_geo = any((not m["same_page"]) or m["miss_px"] > INK_PX_TOL or m["extra_px"] > INK_PX_TOL for m in metrics)
                if bad_geo:
                    s["content_mismatch"] += 1
                    labels.append("content_mismatch")
                elif any(m["iou"] < IOU_INFO for m in metrics):
                    s["margin_only"] += 1
                    benign_margin.append(dict(task=ti, key=list(key), metrics=metrics))
                if not labels:
                    s["ok_questions"] += 1
            elif r is not None:
                s["missing"] += 1
                labels.append("missing")
            else:
                s["extra"] += 1
                labels.append("extra")
            if labels:
                cause = CASE_CAUSE.get((ti, key[0], key[1]), "unclassified")
                c = CAUSES.get(cause, dict(title="未归类", detail=""))
                cases.append(dict(
                    case_id=f"T{ti}-{key[0]}-{key[1]}", task=ti, source_id=task["source_id"],
                    number=key[0], occurrence=key[1], labels=labels,
                    cause_code=cause, cause_title=c["title"], cause_detail=c["detail"],
                    reference=r, prediction=q, metrics=metrics,
                    ref_image=r["full_image"] if r else None,
                    pred_image=q["full_image"] if q else None,
                ))
        summaries.append(s)

    keys = ["pages", "reference_questions", "reference_fragments", "predicted_questions",
            "predicted_fragments", "matched_keys", "missing", "extra", "fragment_count_mismatch",
            "page_sequence_mismatch", "content_mismatch", "ok_questions", "margin_only", "rows_total"]
    total = {k: sum(x[k] for x in summaries) for k in keys}
    total["seconds"] = round(sum(x["seconds"] or 0 for x in summaries), 3)
    total["bad_rows"] = len(cases)
    total["ref_ok_rate"] = round(total["ok_questions"] / total["reference_questions"], 4)

    out = dict(
        experiment="A1-03",
        criteria=dict(ink_px_tolerance=INK_PX_TOL, iou_info_only=IOU_INFO,
                      note="结构匹配：题号+同号出现序；content_mismatch：配对分片墨迹差异>30px 或页序不符；"
                           "margin_only：仅 IoU<0.8 但墨迹差异<=30px（参考框含白边，不算 Bad Case）"),
        tasks=summaries, total=total, cases=cases,
        causes={k: dict(**v, count=sum(1 for c in cases if c["cause_code"] == k)) for k, v in CAUSES.items()},
        benign_margin_list=benign_margin,
        label_counts=dict(Counter(l for c in cases for l in c["labels"])),
    )
    (DATA / "comparison.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf8")
    (DATA / "bad_cases.json").write_text(json.dumps(dict(
        experiment="A1-03", total_bad_rows=len(cases), label_counts=out["label_counts"],
        causes=out["causes"], cases=cases), ensure_ascii=False, indent=2), encoding="utf8")

    print("TASKS")
    for x in summaries:
        print(" ", x)
    print("TOTAL", json.dumps(total, ensure_ascii=False))
    print("CAUSES", {k: v["count"] for k, v in out["causes"].items()})
    print("LABELS", out["label_counts"])
    print("CASES", [(c["task"], c["number"], c["occurrence"], c["labels"], c["cause_code"]) for c in cases])
    print("BENIGN_MARGIN", len(benign_margin))


if __name__ == "__main__":
    main()
