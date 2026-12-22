"""A1-37: bounded blanking delivery is unchanged vs A1-36; only judge evidence
overview/zoom crops are clamped to the ref∪pred boxes so untouched page context
outside the bounded blanking range cannot be mistaken for delivered extra content.
"""
import importlib.util
import json
import os
import sys
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJ = HERE.parents[1]
D36 = PROJ / "data/A1-36"
D39 = PROJ / "data/A1-39"
TAG = "group_prompt_v3_2_boundedblank_expand"


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def setup_bf(in_base, post_dir, out_dir):
    m = load(HERE / "bfv2.py", f"bf39_{out_dir.name}_{in_base.name}")
    m.BASE_DIR = in_base
    m.TASKS_FILE = in_base / "tasks.json"
    m.INPUT_DIR = in_base / "input"
    m.CANDS_DIR = in_base / "candidates"
    m.POST_DIR = post_dir
    m.GROUP_FILE = in_base / "group_prompt_v3_2/predictions.json"
    m.REF_FILE = in_base / "reference_source.json"
    m.OUT_DIR = out_dir
    m.EVID_DIR = out_dir / "judge/evidence"
    return m


def make_flags(name, in_base, post_dir):
    out = D39 / name
    out.mkdir(parents=True, exist_ok=True)
    m = setup_bf(in_base, post_dir, out)
    print(f"=== A1-37 flags {name}", flush=True)
    m.main()


def make_judge(name):
    out = D39 / name
    m = load(HERE / "run_judge_v2.py", f"judge39_{name}")
    m.OUT = out / "judge"
    m.EVID = out / "judge/evidence"
    m.FLAGS = out / "flags.json"
    m.PROMPT_FILE = HERE / "prompt_judge_v2.txt"
    m.SCHEMA_FILE = PROJ / "scripts/A1-22/schema_judge.json"
    sys.argv = [f"rj39_{name}", "--live"]
    print(f"=== A1-37 judge {name}", flush=True)
    m.main()


def alias_t3():
    """Align T3 加试1-4 (ref) with VLM duplicate 1..4 occ1 predictions, using
    delivered crops from A1-36 regression workspace and A1-37 clamped evidence."""
    in_base = D36 / "regression49"
    out = D39 / "regression49"
    evid = out / "judge/evidence"
    jp = out / "judge/predictions.json"
    prompt = (HERE / "prompt_judge_v2.txt").read_text(encoding="utf8")
    key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    bf = setup_bf(in_base, D39 / out.name / TAG, out)
    rj = load(HERE / "run_judge_v2.py", "rj39_alias")
    tasks_map = json.loads((in_base / "tasks.json").read_text(encoding="utf8"))
    pred_doc = json.loads((D39 / "regression49" / TAG / "predictions.json").read_text(encoding="utf8"))
    ref_doc = json.loads((in_base / "reference_source.json").read_text(encoding="utf8"))
    pred_t = {t["task"]: t for t in pred_doc["tasks"]}[3]
    ref_t = {t["task"]: t for t in ref_doc["tasks"]}[3]
    from PIL import Image
    import numpy as np
    cc = load(HERE / "crop_compose.py", "cc39_alias")

    def occ_qs(qs):
        o, cnt = {}, {}
        for q in qs:
            n = str(q["number"])
            c = cnt.get(n, 0); cnt[n] = c + 1; o[(n, c)] = q
        return o

    pred_q = occ_qs(pred_t["questions"]); ref_q = occ_qs(ref_t["questions"])
    pages = [Image.open(in_base / "input" / fn).convert("RGB") for fn in tasks_map["3"]]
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
        Image.open(D39 / "regression49" / TAG / pq["full_image"]).convert("RGB").save(d / "2_pred.jpg", quality=92)
        # overview/zoom use ref/pred union clamped to delivered boxes; for T3 alias
        # use raw page only for overlay context within union (no exterior margin).
        pno = 3
        rgb = pages[pno - 1].convert("RGB")
        gray = np.array(rgb.convert("L")); m = gray < 170
        H, Wp = m.shape

        def clip(b):
            return max(0, b[0]), max(0, b[1]), min(Wp, b[2]), min(H, b[3])

        ref_boxes = [clip([int(round(v)) for v in f["bbox"]]) for f in rq["fragments"] if f["page"] == pno]
        pred_boxes = [clip([int(round(v)) for v in f["bbox"]]) for f in pq["fragments"] if f["page"] == pno]
        R = np.zeros_like(m); P = np.zeros_like(m)
        for b in ref_boxes: R[b[1]:b[3], b[0]:b[2]] = True
        for b in pred_boxes: P[b[1]:b[3], b[0]:b[2]] = True
        miss = m & R & ~P; extra = m & P & ~R
        allb = [min([b[0] for b in ref_boxes + pred_boxes]), min([b[1] for b in ref_boxes + pred_boxes]),
                max([b[2] for b in ref_boxes + pred_boxes]), max([b[3] for b in ref_boxes + pred_boxes])]
        crop = tuple(allb)
        bf.overlay_multi(rgb, crop, ref_boxes, pred_boxes, miss, extra, target_w=1000, max_scale=2.0).save(d / "3_overview.jpg", quality=89, optimize=True)
        dm = miss | extra; ys, xs = np.where(dm)
        db = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1] if len(xs) else allb
        mc2 = 90
        zc = (max(allb[0], db[0] - mc2), max(allb[1], db[1] - mc2),
              min(allb[2], db[2] + mc2), min(allb[3], db[3] + mc2))
        bf.overlay_multi(rgb, zc, ref_boxes, pred_boxes, miss, extra, target_w=1000, max_scale=6.0).save(d / "4_zoom.jpg", quality=90)
        imgs = [d / n for n in ("1_ref.jpg", "2_pred.jpg", "3_overview.jpg", "4_zoom.jpg")]
        res, content = rj.call_api(prompt, imgs, key)
        obj, err = rj.parse_verdict(content) if content else (None, res.get("error") or "empty")
        raw = dict(case_id=cid, task=3, number=num, occurrence=occ, alias_pred=f"T3-Q{k}-1", prompt=prompt,
                   images=[dict(name=p.name, sha256=rj.sha(p), bytes=p.stat().st_size) for p in imgs],
                   response=res, parsed=obj, parse_error=err)
        (out / "judge/raw" / f"{cid}.json").write_text(json.dumps(raw, ensure_ascii=False, indent=2), encoding="utf8")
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
            continue
        final_rows.append(new_rows.get(cid, r))
    doc["rows"] = final_rows
    doc["t3_alias"] = dict(note="T3 page3 加试1-4 被 VLM 编号为 1..4（第二次出现），按坐标/顺序对齐为 加试k(occ0)<->Qk(occ1)；删除 4 条重复编号 extra 行 T3-Q1-1..Q4-1", pairs=[f"T3-Q加试{k}-0<->T3-Q{k}-1" for k in range(1, 5)])
    doc["total"]["flags"] = len(final_rows)
    doc["total"]["pass_"] = sum(1 for r in final_rows if r["verdict"] == "pass")
    doc["total"]["fail_"] = sum(1 for r in final_rows if r["verdict"] == "fail")
    doc["total"]["parse_errors"] = sum(1 for r in final_rows if r.get("parse_error"))
    doc["t3_alias_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
    jp.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf8")
    print("TOTAL", doc["total"])



def make_post(name, in_base, group_file, out_dir):
    out = D39 / name
    out.mkdir(parents=True, exist_ok=True)
    m = load(HERE / "postprocess_expand.py", f"pe39_{name}")
    m.SRC = in_base
    m.INPUT = in_base / "input"
    m.CANDS = in_base / "candidates"
    m.GROUP = group_file
    m.OUT = out_dir
    print(f"=== A1-39 post {name}", flush=True)
    m.main()


if __name__ == "__main__":
    for s in sys.argv[1:]:
        if s == "post_e":
            make_post("electronic_v5", D36, D36 / "group_prompt_v3_2/predictions.json", D39 / "electronic_v5" / TAG)
        elif s == "post_r":
            make_post("regression49", D36 / "regression49", D36 / "regression49/group_prompt_v3_2/predictions.json", D39 / "regression49" / TAG)
        elif s == "flags_e":
            make_flags("electronic_v5", D36, D39 / "electronic_v5" / TAG)
        elif s == "flags_r":
            make_flags("regression49", D36 / "regression49", D39 / "regression49" / TAG)
        elif s == "judge_e":
            make_judge("electronic_v5")
        elif s == "judge_r":
            make_judge("regression49")
        elif s == "alias_r":
            alias_t3()