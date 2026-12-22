"""A1-29 T3 加试1-4 题号别名对齐：参考 加试k(occ0) <-> VLM 预测重复题号 k(第2次出现)。
生成 judge evidence (1_ref/2_pred/3_overview/4_zoom)，调用 judge v2，并把结果合并进 predictions.json：
- 删除 T3-Q1-1..T3-Q4-1 四条"多出题号"重复行（它们与加试1-4 是同一批交付裁图）；
- 用对齐后的 judge 结果替换 T3-Q加试1..4 四条 no_prediction_or_evidence 行。
"""
import importlib.util, json, os, sys
from datetime import datetime
from pathlib import Path
import numpy as np
from PIL import Image
HERE = Path(__file__).resolve().parent
PROJ = HERE.parents[1]
W = PROJ / "data/A1-31"
TAG = "group_prompt_v3_2_post_multi_expand"

def load_mod(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m

cc = load_mod("cc28", HERE / "crop_compose.py")
bf = load_mod("bf28alias", HERE / "bfv2.py")
rj = load_mod("rj28alias", HERE / "run_judge_v2.py")
bf.BASE_DIR = W; bf.TASKS_FILE = W / "tasks.json"; bf.INPUT_DIR = W / "input"
bf.CANDS_DIR = W / "candidates"; bf.POST_DIR = W / TAG
bf.GROUP_FILE = W / "group_prompt_v3_2/predictions.json"; bf.REF_FILE = W / "reference_source.json"
bf.OUT_DIR = W; bf.EVID_DIR = W / "judge/evidence"
bf.compose_fragments = cc.compose_fragments

key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
tasks_map = json.loads((W / "tasks.json").read_text(encoding="utf8"))
pred_doc = json.loads((W / TAG / "predictions.json").read_text(encoding="utf8"))
ref_doc = json.loads((W / "reference_source.json").read_text(encoding="utf8"))
pred_t = {t["task"]: t for t in pred_doc["tasks"]}[3]
ref_t = {t["task"]: t for t in ref_doc["tasks"]}[3]
prompt = (HERE / "prompt_judge_v2.txt").read_text(encoding="utf8")
evid = W / "judge/evidence"

def occ_qs(qs):
    out, cnt = {}, {}
    for q in qs:
        n = str(q["number"]); c = cnt.get(n, 0); cnt[n] = c + 1; out[(n, c)] = q
    return out
pred_q = occ_qs(pred_t["questions"]); ref_q = occ_qs(ref_t["questions"])
pages = [Image.open(W / "input" / fn).convert("RGB") for fn in tasks_map["3"]]
jp = W / "judge/predictions.json"
doc = json.loads(jp.read_text(encoding="utf8"))
by_id = {r["case_id"]: r for r in doc["rows"]}
new_rows = {}
for k in range(1, 5):
    num = f"加试{k}"; occ = 0
    cid = f"T3-Q{num}-{occ}"
    rq = ref_q[(num, occ)]; pq = pred_q[(str(k), 1)]
    d = evid / cid; d.mkdir(parents=True, exist_ok=True)
    rimg = cc.compose_fragments(pages, [dict(page=f["page"], bbox=[int(round(v)) for v in f["bbox"]]) for f in rq["fragments"]])
    rimg.save(d / "1_ref.jpg", quality=92)
    Image.open(W / TAG / pq["full_image"]).convert("RGB").save(d / "2_pred.jpg", quality=92)
    # page 3 overview + zoom
    pno = 3
    rgb = pages[pno - 1].convert("RGB")
    gray = np.array(rgb.convert("L")); m = gray < 170
    H, Wp = m.shape
    def clip(b): return max(0, b[0]), max(0, b[1]), min(Wp, b[2]), min(H, b[3])
    ref_boxes = [clip([int(round(v)) for v in f["bbox"]]) for f in rq["fragments"] if f["page"] == pno]
    pred_boxes = [clip([int(round(v)) for v in f["bbox"]]) for f in pq["fragments"] if f["page"] == pno]
    R = np.zeros_like(m); P = np.zeros_like(m)
    for b in ref_boxes: R[b[1]:b[3], b[0]:b[2]] = True
    for b in pred_boxes: P[b[1]:b[3], b[0]:b[2]] = True
    miss = m & R & ~P; extra = m & P & ~R
    allb = [min([b[0] for b in ref_boxes + pred_boxes]), min([b[1] for b in ref_boxes + pred_boxes]),
            max([b[2] for b in ref_boxes + pred_boxes]), max([b[3] for b in ref_boxes + pred_boxes])]
    mc = 30
    crop = (max(0, allb[0] - mc), max(0, allb[1] - mc), min(Wp, allb[2] + mc), min(H, allb[3] + mc))
    bf.overlay_multi(rgb, crop, ref_boxes, pred_boxes, miss, extra, target_w=1000, max_scale=2.0).save(d / "3_overview.jpg", quality=89, optimize=True)
    dm = miss | extra; ys, xs = np.where(dm)
    db = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1] if len(xs) else allb
    mc2 = 90
    zc = (max(0, db[0] - mc2), max(0, db[1] - mc2), min(Wp, db[2] + mc2), min(H, db[3] + mc2))
    bf.overlay_multi(rgb, zc, ref_boxes, pred_boxes, miss, extra, target_w=1000, max_scale=6.0).save(d / "4_zoom.jpg", quality=90)
    imgs = [d / n for n in ("1_ref.jpg", "2_pred.jpg", "3_overview.jpg", "4_zoom.jpg")]
    res, content = rj.call_api(prompt, imgs, key)
    obj, err = rj.parse_verdict(content) if content else (None, res.get("error") or "empty")
    raw = dict(case_id=cid, task=3, number=num, occurrence=occ, alias_pred=f"T3-Q{k}-1", prompt=prompt,
               images=[dict(name=p.name, sha256=rj.sha(p), bytes=p.stat().st_size) for p in imgs],
               response=res, parsed=obj, parse_error=err)
    (W / "judge/raw" / f"{cid}.json").write_text(json.dumps(raw, ensure_ascii=False, indent=2), encoding="utf8")
    old = by_id.get(cid, {})
    row = dict(old)
    row.update(dict(case_id=cid, task=3, number=num, occurrence=occ,
                    rule=old.get("rule") or dict(reasons=["missing_or_extra_question(alias)"], miss_px=int(miss.sum()), extra_px=int(extra.sum()), ref_bbox=ref_boxes[0] if ref_boxes else None, pred_bbox=pred_boxes[0] if pred_boxes else None),
                    verdict=(obj or {}).get("verdict"), category=(obj or {}).get("category"),
                    confidence=(obj or {}).get("confidence"), reason=(obj or {}).get("reason"),
                    parse_error=err, seconds=res.get("seconds"), usage=res.get("usage") or {},
                    status=res.get("status"), finish=res.get("finish"), alias_pred=f"T3-Q{k}-1"))
    new_rows[cid] = row
    print(cid, "<->", f"T3-Q{k}-1", "->", (obj or {}).get("verdict"), (obj or {}).get("category"), "err", err, flush=True)

final_rows = []
for r in doc["rows"]:
    cid = r["case_id"]
    if cid in ("T3-Q1-1", "T3-Q2-1", "T3-Q3-1", "T3-Q4-1"):
        continue  # alias duplicates of 加试1-4 (same delivered crops)
    if cid in new_rows:
        final_rows.append(new_rows[cid])
    else:
        final_rows.append(r)
doc["rows"] = final_rows
doc["t3_alias"] = dict(note="T3 page3 加试1-4 被 VLM 编号为 1..4（第二次出现），按坐标/顺序对齐为 加试k(occ0)<->Qk(occ1)；删除 4 条重复编号 extra 行 T3-Q1-1..Q4-1", pairs=[f"T3-Q加试{k}-0<->T3-Q{k}-1" for k in range(1, 5)])
doc["total"]["flags"] = len(final_rows)
doc["total"]["pass_"] = sum(1 for r in final_rows if r["verdict"] == "pass")
doc["total"]["fail_"] = sum(1 for r in final_rows if r["verdict"] == "fail")
doc["total"]["parse_errors"] = sum(1 for r in final_rows if r.get("parse_error"))
doc["t3_alias_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
jp.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf8")
print("TOTAL", doc["total"])


