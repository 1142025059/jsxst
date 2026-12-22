"""A1-29 strict-0 flags + judge evidence.

Change vs A1-28 bfv2:
  strict-0 ink comparison is now computed on the DELIVERED post-processed result
  (illegal content blanked white by postprocess_expand.py) instead of the raw page.
  Reference ink comes from the original page inside reference bboxes; predicted ink
  comes from the blanked delivered page inside predicted bboxes:
      miss  = ref ink & ~delivered ink
      extra = delivered ink outside reference bbox
  Judge evidence overview/zoom also uses the same blanked delivered page.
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
sys.path.insert(0, str(HERE))
from candidate_filter import filter_blocks_doc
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

spec = importlib.util.spec_from_file_location("pe44flags", HERE / "postprocess_expand.py")
pe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pe)
# A1-63: keep tiny-component protection enabled to match run_clean.py Step 5.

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
    d.rectangle([x, y, x + tw + 14, y + fs + 12], fill=(10, 14, 22, 240), outline=color + (255,), width=2)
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
    pred_qmaps = {ti: group(t["questions"]) for ti, t in pred_tasks.items()}

    orig_cache = {}
    ctx_cache = {}
    blank_cache = {}

    def orig_mask(ti, page):
        key = (ti, page)
        if key not in orig_cache:
            fn = tasks_map[str(ti)][page - 1]
            gray = np.array(Image.open(INPUT_DIR / fn).convert("L"))
            orig_cache[key] = gray < INK
        return orig_cache[key]

    def get_task_ctx(ti):
        if ti in ctx_cache:
            return ctx_cache[ti]
        doc = json.loads((CANDS_DIR / f"t{ti}/blocks.json").read_text(encoding="utf8"))
        doc, _dropped = filter_blocks_doc(doc, INPUT_DIR, tasks_map[str(ti)])
        blocks = doc["blocks"]
        images = tasks_map[str(ti)]
        pages, pn_ids, base_imgs = pe.prepare_task_pages(images, blocks, doc.get("furniture", []), INPUT_DIR)
        grp_qs = grp_tasks[ti]["grouping"]["questions"]
        by_id = {b["id"]: b for b in blocks}
        block_qowner = {}
        for qi, g in enumerate(grp_qs, 1):
            for bid in g["block_ids"]:
                block_qowner.setdefault(bid, qi)
        cnt = {}
        qinfo = {}
        for qi, g in enumerate(grp_qs, 1):
            n = str(g["number"]); c = cnt.get(n, 0); cnt[n] = c + 1
            qinfo[(n, c)] = (qi, g)
        ctx_cache[ti] = dict(blocks=blocks, pages=pages, page_number_ids=pn_ids, base_imgs=base_imgs,
                             by_id=by_id, block_qowner=block_qowner, qinfo=qinfo)
        return ctx_cache[ti]

    def get_blanked_page(ti, key, page):
        ck = (ti, key, page)
        if ck in blank_cache:
            return blank_cache[ck]
        tctx = get_task_ctx(ti)
        qi, g = tctx["qinfo"].get(key, (None, None))
        if qi is None:
            # fallback (e.g. alias question without grouping match): no blanking
            rgb = Image.open(INPUT_DIR / tasks_map[str(ti)][page - 1]).convert("RGB")
            ink = np.array(rgb.convert("L")) < INK
            blank_cache[ck] = (rgb, ink)
            return blank_cache[ck]
        pq = pred_qmaps.get(ti, {}).get(key)
        frag_boxes = [f["bbox"] for f in (pq or {}).get("fragments", []) if f["page"] == page]
        removed = set((pq or {}).get("removed", []))
        ctx = tctx["pages"][page]
        img = ctx.img.copy()
        # A1-63: A1-62 removed rule blanking, so delivered crop contains raw page minus
        # VLM-removed block components (run_clean.py Step 5). Rebuild the same page.
        if removed and frag_boxes:
            kept_eff = {bid for bid in g.get("block_ids", [])
                        if bid in tctx["by_id"] and bid not in tctx["page_number_ids"]
                        and bid not in removed and tctx["by_id"][bid]["page"] == page}
            kept_boxes = [[tctx["by_id"][k]["x0"], tctx["by_id"][k]["y0"],
                           tctx["by_id"][k]["x1"], tctx["by_id"][k]["y1"]] for k in kept_eff]
            lab, stats, owners = ctx.owners()
            rem_comps = []
            for comp_id, ow in owners.items():
                if ow in removed:
                    x, y, w, h, _a = [int(v) for v in stats[comp_id]]
                    cb = [x, y, x + w, y + h]
                    if not pe._intersects_frag(cb, frag_boxes):
                        continue
                    if pe._tiny_component_near_kept(ctx, cb, kept_boxes):
                        continue
                    rem_comps.append(comp_id)
            if rem_comps:
                raw_bad = np.isin(lab, rem_comps)
                bad_mask = cv2.dilate(raw_bad.astype(np.uint8),
                                      cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))).astype(bool)
                bad_mask &= ~((ctx.ink > 0) & ~raw_bad)
                bad_mask &= pe.frag_range_mask(frag_boxes, ctx.H, ctx.W)
                img[bad_mask] = 255
        rgb = Image.fromarray(img).convert("RGB")
        blank_cache[ck] = (rgb, img < INK)
        return blank_cache[ck]

    def metrics_for_question(ti, key, rf, pf):
        """Pair fragments; reference ink vs delivered (blanked) ink."""
        reasons, fr = [], []
        if len(rf) != len(pf):
            reasons.append("fragment_count_mismatch")
        if [f["page"] for f in rf] != [f["page"] for f in pf]:
            reasons.append("page_sequence_mismatch")
        for fi, (a, b) in enumerate(zip(rf, pf)):
            if a["page"] != b["page"]:
                fr.append(dict(fi=fi, note="cross_page")); continue
            page = a["page"]
            m_orig = orig_mask(ti, page)
            _, m_deliv = get_blanked_page(ti, key, page)
            H, W = m_orig.shape
            rb = [int(round(v)) for v in a["bbox"]]; pb = [int(round(v)) for v in b["bbox"]]

            def clip(x):
                return max(0, x[0]), max(0, x[1]), min(W, x[2]), min(H, x[3])

            rr = clip(rb); pp = clip(pb)
            Rbox = np.zeros_like(m_orig); Rbox[rr[1]:rr[3], rr[0]:rr[2]] = True
            R = np.zeros_like(m_orig); R[rr[1]:rr[3], rr[0]:rr[2]] = m_orig[rr[1]:rr[3], rr[0]:rr[2]]
            Pdel = np.zeros_like(m_orig); Pdel[pp[1]:pp[3], pp[0]:pp[2]] = m_deliv[pp[1]:pp[3], pp[0]:pp[2]]
            miss = R & ~Pdel
            extra = Pdel & ~Rbox
            mi, ex = int(miss.sum()), int(extra.sum())
            if mi or ex:
                reasons.append("ink_diff")
            fr.append(dict(fi=fi, page=page, ref_bbox=rb, pred_bbox=pb, miss_px=mi, extra_px=ex))
        return reasons, fr

    flags = []
    n_ref_q = sum(len(ref_tasks[ti]["questions"]) for ti in pred_tasks if ti in ref_tasks)
    for ti in sorted(pred_tasks):
        P = group(pred_tasks[ti]["questions"]); G = group(ref_tasks[ti]["questions"])
        get_task_ctx(ti)
        for k in list(dict.fromkeys(list(P) + list(G))):
            q, r = P.get(k), G.get(k)
            if not q or not r:
                flags.append(dict(task=ti, key=list(k), reasons=["missing_or_extra_question"], fragments=[]))
                continue
            rf, pf = r["fragments"], q["fragments"]
            reasons, fr = metrics_for_question(ti, k, rf, pf)
            if reasons:
                flags.append(dict(task=ti, key=list(k), reasons=reasons, fragments=fr))

    rule_pass = n_ref_q - len(flags)
    (OUT_DIR / "flags.json").write_text(json.dumps(dict(
        rule="strict0 on delivered blanked crop: miss>0 or extra>0, paired fragments; plus fragment_count/page_sequence/missing_or_extra",
        n=len(flags), n_ref_questions=n_ref_q, rule_pass=rule_pass, flags=flags),
        ensure_ascii=False, indent=2), encoding="utf8")
    print("flagged", len(flags), "rule_pass", rule_pass, "of", n_ref_q)

    evid = EVID_DIR
    evid.mkdir(parents=True, exist_ok=True)
    for fl in flags:
        ti = fl["task"]; num = fl["key"][0]; occ = fl["key"][1]
        qid = f"T{ti}-Q{num}-{occ}"
        d = evid / qid; d.mkdir(parents=True, exist_ok=True)
        q = pred_tasks[ti]["questions"]
        r = ref_tasks[ti]["questions"]
        pq = group(q).get((str(num), occ))
        rq = group(r).get((str(num), occ))
        if pq is None or rq is None:
            print("skip evidence (no prediction/ref occurrence):", qid, flush=True)
            continue
        pages = [Image.open(INPUT_DIR / fn).convert("RGB") for fn in tasks_map[str(ti)]]
        # 1_ref: full reference question, same-page fragments composed in absolute coords, pages stacked
        rimg = pe.compose_fragments(pages, [dict(page=f["page"], bbox=[int(round(v)) for v in f["bbox"]])
                                           for f in rq["fragments"]])
        rimg.save(d / "1_ref.jpg", quality=92)
        # 2_pred: delivered post-process crop (illegal content already blanked white)
        full = POST_DIR / pq["full_image"]
        Image.open(full).convert("RGB").save(d / "2_pred.jpg", quality=92)
        # 3_overview / 4_zoom: pick page with largest rule diff, draw all ref/pred boxes on blanked delivered page
        frs = fl.get("fragments", []) or []
        page = max(frs, key=lambda x: x.get("miss_px", 0) + x.get("extra_px", 0)).get("page", rq["fragments"][0]["page"]) if frs else rq["fragments"][0]["page"]
        rgb, m_blank = get_blanked_page(ti, (str(num), occ), page)
        m_orig = orig_mask(ti, page)
        H, W = m_orig.shape

        def clip(b):
            return max(0, b[0]), max(0, b[1]), min(W, b[2]), min(H, b[3])

        ref_boxes = [clip([int(round(v)) for v in f["bbox"]]) for f in rq["fragments"] if f["page"] == page]
        pred_boxes = [clip([int(round(v)) for v in f["bbox"]]) for f in pq["fragments"] if f["page"] == page]
        Rbox = np.zeros_like(m_orig); R = np.zeros_like(m_orig); Pdel = np.zeros_like(m_orig)
        for b in ref_boxes:
            Rbox[b[1]:b[3], b[0]:b[2]] = True
            R[b[1]:b[3], b[0]:b[2]] = m_orig[b[1]:b[3], b[0]:b[2]]
        for b in pred_boxes:
            Pdel[b[1]:b[3], b[0]:b[2]] = m_blank[b[1]:b[3], b[0]:b[2]]
        miss = R & ~Pdel
        extra = Pdel & ~Rbox
        allb = [min([b[0] for b in ref_boxes + pred_boxes]), min([b[1] for b in ref_boxes + pred_boxes]),
                max([b[2] for b in ref_boxes + pred_boxes]), max([b[3] for b in ref_boxes + pred_boxes])]
        # A1-37: overview/zoom must not show page context outside ref/pred boxes;
        # bounded blanking only paints inside pred boxes, so showing margin context
        # would let the judge mistake untouched neighboring-question text for extra.
        crop = tuple(allb)
        overlay_multi(rgb, crop, ref_boxes, pred_boxes, miss, extra, target_w=1000, max_scale=2.0).save(d / "3_overview.jpg", quality=89, optimize=True)
        dm = miss | extra
        ys, xs = np.where(dm)
        db = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1] if len(xs) else allb
        mc2 = 90
        zc = (max(allb[0], db[0] - mc2), max(allb[1], db[1] - mc2),
              min(allb[2], db[2] + mc2), min(allb[3], db[3] + mc2))
        overlay_multi(rgb, zc, ref_boxes, pred_boxes, miss, extra, target_w=1000, max_scale=6.0).save(d / "4_zoom.jpg", quality=90)
        fl["evidence_dir"] = str(d.relative_to(OUT_DIR))
        fl["miss_bbox"] = ([int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1] if len(xs) else None)
        print(qid, "saved", d.name, flush=True)
    (OUT_DIR / "flags.json").write_text(json.dumps(dict(
        rule="strict0 on delivered blanked crop: miss>0 or extra>0, paired fragments; plus fragment_count/page_sequence/missing_or_extra",
        n=len(flags), n_ref_questions=n_ref_q, rule_pass=rule_pass, flags=flags),
        ensure_ascii=False, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()