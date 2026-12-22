"""A1-26 strict-0 flags + full-question judge evidence (adapted: skip missing predicted questions; compact compose).

Rule metrics stay strict 0 on original page ink. Judge evidence compares the WHOLE
reference question (all fragments composed) with the WHOLE delivered prediction crop
(post-process output with illegal content blanked), so fragment-granularity differences
(reference splits one question into several boxes, prediction merges into one big box)
are judged by content completeness rather than by fragment pairing.
"""
import json
import sys
from pathlib import Path

import importlib.util

import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
PROJ = HERE.parents[1]
D24 = PROJ / "data/A1-24"
BASE_DIR = D24
TASKS_FILE = D24 / "tasks.json"
INPUT_DIR = D24 / "input"
CANDS_DIR = D24 / "candidates"
POST_DIR = D24 / "group_prompt_v3_post_multi"
GROUP_FILE = D24 / "group_prompt_v3/predictions.json"
REF_FILE = D24 / "reference_source.json"
OUT_DIR = D24
EVID_DIR = D24 / "judge/evidence"
sys.path.insert(0, str(PROJ / "scripts/A1-23"))
from crop_compose import compose_fragments

INK = 170
GREEN = (20, 200, 90); RED = (245, 60, 60); MAGENTA = (255, 0, 200); CYAN = (0, 220, 235)


def font(size):
    for p in ("C:/Windows/Fonts/msyhbd.ttc", "C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/arialbd.ttf"):
        try:
            return ImageFont.truetype(p, size)
        except Exception:
            pass
    return ImageFont.load_default()


def chip(d, xy, text, color, fs=18):
    f = font(fs)
    tw = d.textlength(text, font=f)
    x, y = xy
    d.rectangle([x, y, x + tw + 14, y + fs + 10], fill=(10, 14, 22, 240), outline=color + (255,), width=2)
    d.text((x + 7, y + 2), text, fill=color + (255,), font=f)


def group(qs):
    out, cnt = {}, {}
    for q in qs:
        n = str(q["number"]); k = (n, cnt.get(n, 0)); cnt[n] = cnt.get(n, 0) + 1; out[k] = q
    return out


def overlay_multi(page_rgb, crop, ref_boxes, pred_boxes, miss_m, extra_m, target_w=1000, max_scale=2.0):
    x0, y0, x1, y1 = crop
    W, H = page_rgb.size
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
    cw, ch = max(1, x1 - x0), max(1, y1 - y0)
    scale = max(0.5, min(max_scale, target_w / cw))
    nw, nh = max(1, int(round(cw * scale))), max(1, int(round(ch * scale)))
    base = page_rgb.crop((x0, y0, x1, y1)).resize((nw, nh), Image.LANCZOS).convert("RGBA")
    arr = np.array(base).astype(np.float32)
    for m, col in ((miss_m, CYAN), (extra_m, MAGENTA)):
        sub = m[y0:y1, x0:x1]
        if sub.any():
            up = np.array(Image.fromarray(sub.astype(np.uint8) * 255).resize((nw, nh), Image.NEAREST)) > 0
            arr[up] = arr[up] * 0.15 + np.array(col + (255,), dtype=np.float32) * 0.85
    base_im = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).convert("RGBA")
    ov = Image.new("RGBA", base_im.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    spr = (nw / cw, nh / ch)
    for boxes, col, w in ((ref_boxes, GREEN, 3), (pred_boxes, RED, 3)):
        for b in boxes:
            rx0, ry0 = (b[0] - x0) * spr[0], (b[1] - y0) * spr[1]
            rx1, ry1 = (b[2] - x0) * spr[0], (b[3] - y0) * spr[1]
            d.rectangle([rx0, ry0, rx1, ry1], outline=col + (255,), width=w)
    chip(d, (8, 8), "ref (green)", GREEN, 18)
    chip(d, (8, 42), "pred (red)", RED, 18)
    chip(d, (8, 76), "extra (magenta)", MAGENTA, 16)
    chip(d, (8, 106), "miss (cyan)", CYAN, 16)
    return Image.alpha_composite(base_im, ov).convert("RGB")


def main():
    tasks_map = json.loads(TASKS_FILE.read_text(encoding="utf8"))
    pred_doc = json.loads((POST_DIR / "predictions.json").read_text(encoding="utf8"))
    ref_doc = json.loads(REF_FILE.read_text(encoding="utf8"))
    grp_doc = json.loads(GROUP_FILE.read_text(encoding="utf8"))
    pred_tasks = {t["task"]: t for t in pred_doc["tasks"]}
    ref_tasks = {t["task"]: t for t in ref_doc["tasks"]}
    grp_tasks = {t["task"]: t for t in grp_doc["tasks"]}
    spec = importlib.util.spec_from_file_location("pm24", PROJ / "scripts/A1-23/postprocess_multi.py")
    pm = importlib.util.module_from_spec(spec); spec.loader.exec_module(pm)
    ccspec = importlib.util.spec_from_file_location("cc25f", PROJ / "scripts/A1-25/crop_compose.py")
    cc25m = importlib.util.module_from_spec(ccspec); ccspec.loader.exec_module(cc25m)
    compose_fragments = cc25m.compose_fragments
    blk_docs = {}
    def get_blanked(ti, page, gq):
        """Delivered page image for this question: furniture + foreign components blanked white."""
        if ti not in blk_docs:
            blk_docs[ti] = json.loads((CANDS_DIR / f"t{ti}/blocks.json").read_text(encoding="utf8"))
        doc = blk_docs[ti]; blocks = doc["blocks"]
        fn = tasks_map[str(ti)][page - 1]
        ctx = pm.PageCtx(INPUT_DIR / fn, blocks, page)
        furn = [f["bbox"] for f in doc.get("furniture", []) if f["page"] == page]
        pn_ids = set()
        for b in ctx.blocks:
            if pm.is_page_number_block(b, ctx.H, ctx.W):
                furn.append([b["x0"], b["y0"], b["x1"], b["y1"]]); pn_ids.add(b["id"])
        for r in furn:
            x0, y0, x1, y1 = [int(v) for v in r]
            x0, y0 = max(0, x0 - 2), max(0, y0 - 2); x1, y1 = min(ctx.W, x1 + 2), min(ctx.H, y1 + 2)
            ctx.img[y0:y1, x0:x1] = 255; ctx.ink[y0:y1, x0:x1] = 0
        ctx._owners = None
        lab, st, owners = ctx.owners()
        kept = {bid for bid in gq.get("block_ids", []) if bid not in pn_ids}
        bad_ids = {cid for cid, ow in owners.items() if ow is not None and ow not in kept}
        img = ctx.img.copy()
        if bad_ids:
            mask = np.isin(lab, list(bad_ids))
            mask = cv2.dilate(mask.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))).astype(bool)
            img[mask] = 255
        return Image.fromarray(img).convert("RGB"), img < INK
    out_dir = OUT_DIR
    evid = EVID_DIR
    evid.mkdir(parents=True, exist_ok=True)
    masks, rgbs, pages_rgb = {}, {}, {}

    def load(ti, page):
        k = (ti, page)
        if k not in masks:
            fn = tasks_map[str(ti)][page - 1]
            p = INPUT_DIR / fn
            rgb = Image.open(p).convert("RGB")
            gray = np.array(Image.open(p).convert("L"))
            rgbs[k] = rgb; masks[k] = gray < INK
        return masks[k], rgbs[k]

    flags = []
    n_ref_q = sum(len(g["questions"]) for g in ref_doc["tasks"])
    for ti in sorted(pred_tasks):
        P = group(pred_tasks[ti]["questions"]); G = group(ref_tasks[ti]["questions"])
        for k in list(dict.fromkeys(list(P) + list(G))):
            q, r = P.get(k), G.get(k)
            if not q or not r:
                flags.append(dict(task=ti, key=list(k), reasons=["missing_or_extra_question"], fragments=[]))
                continue
            rf, pf = r["fragments"], q["fragments"]
            reasons, fr = [], []
            if len(rf) != len(pf):
                reasons.append("fragment_count_mismatch")
            if [f["page"] for f in rf] != [f["page"] for f in pf]:
                reasons.append("page_sequence_mismatch")
            for fi, (a, b) in enumerate(zip(rf, pf)):
                if a["page"] != b["page"]:
                    fr.append(dict(fi=fi, note="cross_page")); continue
                m, _ = load(ti, a["page"])
                H, W = m.shape
                rb = [int(round(v)) for v in a["bbox"]]; pb = [int(round(v)) for v in b["bbox"]]
                def clip(x): return max(0, x[0]), max(0, x[1]), min(W, x[2]), min(H, x[3])
                R = np.zeros_like(m); rr = clip(rb); R[rr[1]:rr[3], rr[0]:rr[2]] = True
                Pm = np.zeros_like(m); pp = clip(pb); Pm[pp[1]:pp[3], pp[0]:pp[2]] = True
                miss = m & R & ~Pm; extra = m & Pm & ~R
                mi, ex = int(miss.sum()), int(extra.sum())
                if mi or ex:
                    reasons.append("ink_diff")
                fr.append(dict(fi=fi, page=a["page"], ref_bbox=rb, pred_bbox=pb, miss_px=mi, extra_px=ex))
            if reasons:
                flags.append(dict(task=ti, key=list(k), reasons=reasons, fragments=fr))

    rule_pass = n_ref_q - len(flags)
    (out_dir / "flags.json").write_text(json.dumps(dict(
        rule="strict0: miss>0 or extra>0, paired fragments; plus fragment_count/page_sequence",
        n=len(flags), n_ref_questions=n_ref_q, rule_pass=rule_pass, flags=flags),
        ensure_ascii=False, indent=2), encoding="utf8")
    print("flagged", len(flags), "rule_pass", rule_pass, "of", n_ref_q)

    for fl in flags:
        ti = fl["task"]; num = fl["key"][0]; occ = fl["key"][1]
        qid = f"T{ti}-Q{num}-{occ}"
        d = evid / qid; d.mkdir(parents=True, exist_ok=True)
        q = pred_tasks[ti]["questions"]
        r = ref_tasks[ti]["questions"]
        pq = next((x for x in q if str(x["number"]) == str(num)), None)
        rq = next((x for x in r if str(x["number"]) == str(num)), None)
        if pq is None or rq is None:
            fl["evidence_dir"] = None
            fl["note"] = "no_pred_question" if pq is None else "no_ref_question"
            continue
        n_pages = len(tasks_map[str(ti)])
        pages = [Image.open(INPUT_DIR / fn).convert("RGB") for fn in tasks_map[str(ti)]]
        # 1_ref: full reference question, same-page fragments composed in absolute coords, pages stacked
        rimg = compose_fragments(pages, [dict(page=f["page"], bbox=[int(round(v)) for v in f["bbox"]])
                                        for f in rq["fragments"]])
        rimg.save(d / "1_ref.jpg", quality=92)
        # 2_pred: delivered post-process crop (illegal content already blanked white)
        full = POST_DIR / pq["full_image"]
        Image.open(full).convert("RGB").save(d / "2_pred.jpg", quality=92)
        # 3_overview / 4_zoom: pick page with largest rule diff, draw all ref/pred boxes on that page
        frs = fl.get("fragments", []) or []
        page = max(frs, key=lambda x: x.get("miss_px", 0) + x.get("extra_px", 0)).get("page", rq["fragments"][0]["page"]) if frs else rq["fragments"][0]["page"]
        gq = None
        try:
            gp = group(grp_tasks[ti]["grouping"]["questions"])
            gq = gp.get((str(num), occ))
        except Exception:
            gq = None
        if gq is None:
            gq = {"block_ids": []}
        rgb, m = get_blanked(ti, page, gq)
        H, W = m.shape
        def clip(b): return max(0, b[0]), max(0, b[1]), min(W, b[2]), min(H, b[3])
        ref_boxes = [clip([int(round(v)) for v in f["bbox"]]) for f in rq["fragments"] if f["page"] == page]
        pred_boxes = [clip([int(round(v)) for v in f["bbox"]]) for f in pq["fragments"] if f["page"] == page]
        R = np.zeros_like(m); P = np.zeros_like(m)
        for b in ref_boxes: R[b[1]:b[3], b[0]:b[2]] = True
        for b in pred_boxes: P[b[1]:b[3], b[0]:b[2]] = True
        miss = m & R & ~P; extra = m & P & ~R
        allb = [min([b[0] for b in ref_boxes + pred_boxes]), min([b[1] for b in ref_boxes + pred_boxes]),
                max([b[2] for b in ref_boxes + pred_boxes]), max([b[3] for b in ref_boxes + pred_boxes])]
        mc = 30
        crop = (max(0, allb[0] - mc), max(0, allb[1] - mc), min(W, allb[2] + mc), min(H, allb[3] + mc))
        overlay_multi(rgb, crop, ref_boxes, pred_boxes, miss, extra, target_w=1000, max_scale=2.0).save(d / "3_overview.jpg", quality=89, optimize=True)
        dm = miss | extra
        ys, xs = np.where(dm)
        db = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1] if len(xs) else allb
        mc2 = 90
        zc = (max(0, db[0] - mc2), max(0, db[1] - mc2), min(W, db[2] + mc2), min(H, db[3] + mc2))
        overlay_multi(rgb, zc, ref_boxes, pred_boxes, miss, extra, target_w=1000, max_scale=6.0).save(d / "4_zoom.jpg", quality=90)
        fl["evidence_dir"] = str(d.relative_to(out_dir))
        fl["miss_bbox"] = ([int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1] if len(xs) else None)
        print(qid, "saved", d.name, flush=True)
    (out_dir / "flags.json").write_text(json.dumps(dict(
        rule="strict0: miss>0 or extra>0, paired fragments; plus fragment_count/page_sequence",
        n=len(flags), n_ref_questions=n_ref_q, rule_pass=rule_pass, flags=flags),
        ensure_ascii=False, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
