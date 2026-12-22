"""A1-22: zero-tolerance rule flags on electronic_v2 final predictions + evidence images for VLM judge.

Rule (strict 0):
  pair by number + occurrence order; fragment count & page sequence must match;
  per paired fragment: miss_px = ref-ink not in pred box, extra_px = pred-ink not in ref box;
  flagged if any miss>0 or extra>0 (or structural mismatch).
Outputs data/A1-22/flags.json and data/A1-22/judge/evidence/<id>/{ref,pred,overview,zoom}.jpg
"""
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
PROJ = HERE.parents[1]
D19 = PROJ / "data/A1-22"
INPUT = D19 / "input"
OUT = PROJ / "data/A1-22"
EVID = OUT / "judge/evidence"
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


def overlay_view(page_rgb, page_gray, crop, ref_b, pred_b, miss_m, extra_m, target_w=1000, max_scale=4.0, min_scale=0.5):
    x0, y0, x1, y1 = crop
    W, H = page_rgb.size
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
    cw, ch = x1 - x0, y1 - y0
    scale = max(min_scale, min(max_scale, target_w / max(1, cw)))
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
    def rect(b, col, w):
        rx0 = (b[0] - x0) * spr[0]; ry0 = (b[1] - y0) * spr[1]
        rx1 = (b[2] - x0) * spr[0]; ry1 = (b[3] - y0) * spr[1]
        d.rectangle([rx0, ry0, rx1, ry1], outline=col + (255,), width=w)
    rect(ref_b, GREEN, 3)
    rect(pred_b, RED, 3)
    chip(d, (8, 8), "ref (green)", GREEN, 18)
    chip(d, (8, 42), "pred (red)", RED, 18)
    chip(d, (8, 76), "extra (magenta)", MAGENTA, 16)
    chip(d, (8, 106), "miss (cyan)", CYAN, 16)
    return Image.alpha_composite(base_im, ov).convert("RGB")


def main():
    # A1-22 has no 加试 pages: use post_multi predictions directly (addfix not run)
    pred = json.loads((D19 / "group_prompt_v3_post_multi/predictions.json").read_text(encoding="utf8"))
    ref = json.loads((D19 / "reference_source.json").read_text(encoding="utf8"))
    TASK_IMGS = {t["task"]: t["images"] for t in pred["tasks"]}
    masks, rgbs = {}, {}
    def load(ti, page):
        k = (ti, page)
        if k not in masks:
            p = INPUT / TASK_IMGS[ti][page - 1]
            rgb = Image.open(p).convert("RGB")
            gray = np.array(Image.open(p).convert("L"))
            rgbs[k] = rgb; masks[k] = gray < INK
        return masks[k], rgbs[k]

    flags = []
    n_ref_q = sum(len(g["questions"]) for g in ref["tasks"])
    for t, g in zip(pred["tasks"], ref["tasks"], strict=True):
        ti = t["task"]; P = group(t["questions"]); G = group(g["questions"])
        for k in list(dict.fromkeys(list(P) + list(G))):
            q, r = P.get(k), G.get(k)
            if not q or not r:
                flags.append(dict(task=ti, key=k, struct="missing_or_extra_question")); continue
            rf, pf = r["fragments"], q["fragments"]
            reasons = []
            if len(rf) != len(pf):
                reasons.append("fragment_count_mismatch")
            if [f["page"] for f in rf] != [f["page"] for f in pf]:
                reasons.append("page_sequence_mismatch")
            fr = []
            for fi, (a, b) in enumerate(zip(rf, pf)):
                if a["page"] != b["page"]:
                    fr.append(dict(fi=fi, note="cross_page")); continue
                m, rgb = load(ti, a["page"])
                H, W = m.shape
                rb = [int(round(v)) for v in a["bbox"]]; pb = [int(round(v)) for v in b["bbox"]]
                def clip(x):
                    return max(0, x[0]), max(0, x[1]), min(W, x[2]), min(H, x[3])
                R = np.zeros_like(m); rr = clip(rb); R[rr[1]:rr[3], rr[0]:rr[2]] = True
                Pm = np.zeros_like(m); pp = clip(pb); Pm[pp[1]:pp[3], pp[0]:pp[2]] = True
                miss = m & R & ~Pm; extra = m & Pm & ~R
                mi = int(miss.sum()); ex = int(extra.sum())
                if mi or ex:
                    reasons.append("ink_diff")
                fr.append(dict(fi=fi, page=a["page"], ref_bbox=rb, pred_bbox=pb, miss_px=mi, extra_px=ex))
            if reasons:
                flags.append(dict(task=ti, key=list(k), reasons=reasons, fragments=fr))

    OUT.mkdir(parents=True, exist_ok=True)
    rule_pass = n_ref_q - len(flags)
    (OUT / "flags.json").write_text(json.dumps(dict(rule="strict0: miss>0 or extra>0, paired fragments; plus fragment_count/page_sequence", n=len(flags), n_ref_questions=n_ref_q, rule_pass=rule_pass, flags=flags),
                                              ensure_ascii=False, indent=2), encoding="utf8")
    print("flagged", len(flags), "rule_pass", rule_pass, "of", n_ref_q)
    EVID.mkdir(parents=True, exist_ok=True)
    for fl in flags:
        ti = fl["task"]; num = fl["key"][0]; occ = fl["key"][1]
        qid = f"T{ti}-Q{num}-{occ}"
        d = EVID / qid; d.mkdir(parents=True, exist_ok=True)
        frs = fl.get("fragments", [])
        if not frs:
            continue
        fr = max(frs, key=lambda x: x.get("miss_px", 0) + x.get("extra_px", 0))
        page = fr["page"]; m, rgb = load(ti, page)
        H, W = m.shape
        rb, pb = fr["ref_bbox"], fr["pred_bbox"]
        def clipb(b): return max(0, b[0]), max(0, b[1]), min(W, b[2]), min(H, b[3])
        R = np.zeros_like(m); rr = clipb(rb); R[rr[1]:rr[3], rr[0]:rr[2]] = True
        Pm = np.zeros_like(m); pp = clipb(pb); Pm[pp[1]:pp[3], pp[0]:pp[2]] = True
        miss = m & R & ~Pm; extra = m & Pm & ~R
        rgb.crop(tuple(clipb(rb))).save(d / "1_ref.jpg", quality=92)
        rgb.crop(tuple(clipb(pb))).save(d / "2_pred.jpg", quality=92)
        allb = [min(rb[0], pb[0]), min(rb[1], pb[1]), max(rb[2], pb[2]), max(rb[3], pb[3])]
        mc = 30
        crop = (max(0, allb[0] - mc), max(0, allb[1] - mc), min(W, allb[2] + mc), min(H, allb[3] + mc))
        overlay_view(rgb, None, crop, rb, pb, miss, extra, target_w=1000, max_scale=2.0).save(d / "3_overview.jpg", quality=89, optimize=True)
        # diff zoom
        dm = miss | extra
        ys, xs = np.where(dm)
        if len(xs):
            db = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
        else:
            db = allb
        mc2 = 90
        zc = (max(0, db[0] - mc2), max(0, db[1] - mc2), min(W, db[2] + mc2), min(H, db[3] + mc2))
        overlay_view(rgb, None, zc, rb, pb, miss, extra, target_w=1000, max_scale=6.0).save(d / "4_zoom.jpg", quality=90, optimize=True)
        fl["evidence_dir"] = str(d.relative_to(OUT))
        fl["miss_bbox"] = ([int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1] if len(xs) else None)
        print(qid, "miss", fr.get("miss_px"), "extra", fr.get("extra_px"), "saved", d.name, flush=True)
    (OUT / "flags.json").write_text(json.dumps(dict(rule="strict0: miss>0 or extra>0, paired fragments; plus fragment_count/page_sequence", n=len(flags), n_ref_questions=n_ref_q, rule_pass=rule_pass, flags=flags),
                                              ensure_ascii=False, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
