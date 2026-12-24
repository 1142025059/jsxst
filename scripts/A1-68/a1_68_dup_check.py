# -*- coding: utf-8 -*-
"""A1-68 focused run on 5 target tasks (offline, no model calls).

Applies conservative global duplicate-ink arbitration after existing Clean outputs.
Reads only cached predictions / clean PNG / candidates / grouping. Does not modify
original A1-64/A1-67 data; writes A1-68 outputs under data/A1-68/.
"""
import json, sys, time, hashlib
from pathlib import Path
import numpy as np, cv2
from PIL import Image

P = Path(r"C:\workspace\interview\____offerGiveMe\project\jsxst")
sys.path.insert(0, str(P / "scripts/A1-64"))
from candidate_filter import filter_blocks_doc

OUT_ROOT = P / "data/A1-68/run5"
OUT_ROOT.mkdir(parents=True, exist_ok=True)

CONFIGS = [
    dict(key="val_reg_T11", base="data/A1-64/val_reg", src="data/A1-36/regression49",
         cand="data/A1-36/regression49/candidates", task=11, raw_task=11, target_q="6"),
    dict(key="val_reg_T16", base="data/A1-64/val_reg", src="data/A1-36/regression49",
         cand="data/A1-36/regression49/candidates", task=16, raw_task=16, target_q="4"),
    dict(key="val_test_T2", base="data/A1-64/val_test", src="data/A1-36",
         cand="data/A1-36/candidates", task=2, raw_task=51, target_q="11"),
    dict(key="test_new20_T2", base="data/A1-64/test_new20", src="data/A1-61/base_new20",
         cand="data/A1-61/base_new20/candidates", task=2, raw_task=81, target_q="2"),
    dict(key="A1-67_T8", base="data/A1-67/t8_direct", src="data/A1-61/base_new20",
         cand="data/A1-67/candidates", task=8, raw_task=87, target_q="16"),
]


def placements_for_frags(frags, pad=12, gap=12):
    frags = [dict(page=int(f["page"]), bbox=[int(round(v)) for v in f["bbox"]]) for f in frags]
    by = {}
    for f in frags:
        by.setdefault(f["page"], []).append(f)
    def ov(a0, a1, b0, b1):
        return min(a1, b1) - max(a0, b0) > 0
    panels = []
    for page in sorted(by):
        fs = by[page]; n = len(fs); par = list(range(n))
        def find(i):
            while par[i] != i:
                par[i] = par[par[i]]; i = par[i]
            return i
        for i in range(n):
            for j in range(i + 1, n):
                a = fs[i]["bbox"]; b = fs[j]["bbox"]
                if ov(a[0], a[2], b[0], b[2]) or ov(a[1], a[3], b[1], b[3]):
                    ri, rj = find(i), find(j)
                    if ri != rj:
                        par[rj] = ri
        gs = {}
        for i in range(n):
            gs.setdefault(find(i), []).append(fs[i])
        for g in gs.values():
            panels.append(dict(page=page, frags=g, x0=min(f["bbox"][0] for f in g), y0=min(f["bbox"][1] for f in g),
                               x1=max(f["bbox"][2] for f in g), y1=max(f["bbox"][3] for f in g)))
    panels.sort(key=lambda p: (p["page"], p["x0"], p["y0"]))
    pls = []; cy = 0; mx = 0
    for i, p in enumerate(panels):
        if i > 0:
            cy += gap
        mx = max(mx, p["x1"] - p["x0"])
        for f in p["frags"]:
            x0, y0, x1, y1 = f["bbox"]
            pls.append((p["page"], x0, y0, x1, y1, pad + x0 - p["x0"], pad + cy + y0 - p["y0"]))
        cy += p["y1"] - p["y0"]
    return pls, (mx + 2 * pad, cy + 2 * pad)


def bbox_mask(blocks, shape, page):
    H, W = shape
    m = np.zeros((H, W), bool)
    for b in blocks:
        if b["page"] != page:
            continue
        x0, y0, x1, y1 = int(b["x0"]), int(b["y0"]), int(b["x1"]), int(b["y1"])
        m[max(0, y0):min(H, y1), max(0, x0):min(W, x1)] = True
    return m


def load_task(cfg):
    base = P / cfg["base"]; src = P / cfg["src"]; cand = P / cfg["cand"]
    tid = cfg["task"]
    pred = json.loads((base / "clean/predictions.json").read_text(encoding="utf8"))
    t = [x for x in pred["tasks"] if x["task"] == tid][0]
    imgs = t["images"]
    raw = json.loads((cand / f"t{tid}/blocks.json").read_text(encoding="utf8"))
    doc, dropped = filter_blocks_doc(raw, src / "input", imgs)
    cfg["_dropped"] = dropped
    blocks = doc["blocks"]; by = {b["id"]: b for b in blocks}
    grp = json.loads((base / "group_think/predictions.json").read_text(encoding="utf8"))
    gtasks = [x for x in grp["tasks"] if x["task"] == tid]
    gt = gtasks[0]["grouping"]["questions"] if gtasks else []
    recs = {}
    for p in (base / "clean/vlm").glob(f"T{tid}-Q*-*.json"):
        r = json.loads(p.read_text(encoding="utf8"))
        recs[(str(r["number"]), r.get("occurrence", 0))] = r
    cnt = {}; items = []
    for qi, q in enumerate(t["questions"], 1):
        n = str(q["number"]); occ = cnt.get(n, 0); cnt[n] = occ + 1
        g = gt[qi - 1] if qi - 1 < len(gt) and str(gt[qi - 1].get("number")) == n else None
        items.append(dict(q=q, qi=qi, num=n, occ=occ, rec=recs.get((n, occ)), g=g))
    pages = {pi: np.array(Image.open(src / "input" / fn).convert("L")) for pi, fn in enumerate(imgs, 1)}
    H, W = next(iter(pages.values())).shape
    M = {}; placements = {}
    for it in items:
        q = it["q"]
        pls, size = placements_for_frags(q["fragments"])
        placements[q["id"]] = (pls, size)
        im = np.array(Image.open(base / "clean" / q["full_image"]).convert("L"))
        if im.shape != (size[1], size[0]):
            raise RuntimeError(f"size mismatch {cfg['key']} Q{q['num']} {im.shape} != {size}")
        dark = im < 170
        for pi in pages:
            M[(q["id"], pi)] = np.zeros((H, W), bool)
        for page, x0, y0, x1, y1, cx, cy in pls:
            sub = dark[cy:cy + (y1 - y0), cx:cx + (x1 - x0)]
            M[(q["id"], page)][y0:y1, x0:x1] |= sub
    return base, src, t, items, blocks, by, pages, M, placements, doc


def evaluate_question(it, M, ref_q, pages, after_erase=None):
    """Strict-like pixel diff for a question: ref ink vs final visible ink."""
    ref_boxes = {}
    for f in ref_q.get("fragments", []):
        ref_boxes.setdefault(f["page"], []).append(f["bbox"])
    total_miss = total_extra = 0
    per = []
    for pi, gray in pages.items():
        ink = gray < 170
        H, W = ink.shape
        rm = np.zeros((H, W), bool)
        for bb in ref_boxes.get(pi, []):
            x0, y0, x1, y1 = [int(v) for v in bb]
            rm[max(0, y0):min(H, y1), max(0, x0):min(W, x1)] = True
        ref_ink = rm & ink
        pred_ink = M.get((it["q"]["id"], pi), np.zeros((H, W), bool)).copy()
        if after_erase is not None:
            em = after_erase.get(pi)
            if em is not None:
                pred_ink &= ~em
        # compare full reference ink vs pred ink inside pred? Use strict style:
        miss = int((ref_ink & ~pred_ink).sum())
        extra = int((pred_ink & ~rm).sum())
        total_miss += miss; total_extra += extra
        per.append(dict(page=pi, miss=miss, extra=extra))
    return dict(miss=total_miss, extra=total_extra, per_page=per)


def main():
    all_decisions = []
    for cfg in CONFIGS:
        t0 = time.perf_counter()
        base, src, t, items, blocks, by, pages, M, placements, doc = load_task(cfg)
        # reference for evaluation only; not used for decisions
        ref_doc = json.loads((src / "reference_source.json").read_text(encoding="utf8"))
        ref_t = [x for x in ref_doc["tasks"] if x["task"] == cfg["task"]][0]
        cnt = {}; ref_by = {}
        for q in ref_t["questions"]:
            n = str(q["number"]); occ = cnt.get(n, 0); cnt[n] = occ + 1
            ref_by[(n, occ)] = q

        qids = [it["q"]["id"] for it in items]
        it_by_id = {it["q"]["id"]: it for it in items}
        erase_page = {qid: {} for qid in qids}
        decisions = []; erase_candidates = []
        for pi, gray in pages.items():
            ink = gray < 170
            H, W = ink.shape
            nlab, lab, stats, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), 8)
            comp_vis = {}
            for qid in qids:
                m = M.get((qid, pi))
                if m is None or not m.any():
                    continue
                ids, cnts = np.unique(lab[m], return_counts=True)
                for cid, c in zip(ids, cnts):
                    if cid == 0:
                        continue
                    comp_vis.setdefault(int(cid), {})[qid] = int(c)
            for cid, vis in comp_vis.items():
                if len(vis) < 2:
                    continue
                area = int(stats[cid, 4])
                x, y, w, h = [int(v) for v in stats[cid, :4]]
                C = (lab == cid)
                # coverage by all grouped blocks of every question (bbox intersection)
                cover = {}
                for it in items:
                    qid = it["q"]["id"]
                    g = it["g"]
                    gids = set(g["block_ids"]) if g else set()
                    gb = [by[x] for x in gids if x in by and by[x]["page"] == pi]
                    cover[qid] = float((bbox_mask(gb, (H, W), pi) & C).sum()) / max(1, area)
                winners = [qid for qid, c in cover.items() if c >= 0.90]
                losers = [qid for qid, c in cover.items() if 0 < c <= 0.10]
                rec = dict(task=cfg["raw_task"], local_task=cfg["task"], config=cfg["key"], page=pi,
                           cid=cid, area=area, bbox=[x, y, x + w, y + h],
                           visible={str(qid): c for qid, c in vis.items()},
                           cover={str(qid): round(c, 3) for qid, c in cover.items()})
                # rules
                reason = None; action = "keep"; owner = None; dup = None
                if len(vis) != 2:
                    reason = "not_pair"
                elif len(winners) != 1:
                    reason = "no_unique_owner"
                elif any(c > 0.10 for qid, c in cover.items() if qid != winners[0]):
                    reason = "cover_conflict"
                else:
                    A = winners[0]; B = next(qid for qid in vis if qid != A)
                    owner, dup = A, B
                    # A retains full C and B visible subset of A
                    a_full = vis.get(A, 0) >= 0.98 * area
                    b_subset = int((C & M[(B, pi)] & ~M[(A, pi)]).sum()) == 0
                    recA = it_by_id[A]["rec"] or {}
                    recB = it_by_id[B]["rec"] or {}
                    ownA = set(recA.get("owned", []) or []) | set(recA.get("owned_visible", []) or [])
                    remA = set(recA.get("removed", []) or [])
                    ownB = set(recB.get("owned", []) or []) | set(recB.get("owned_visible", []) or [])
                    remB = set(recB.get("removed", []) or [])
                    extB = set(recB.get("extras_surviving", []) or [])
                    # A must have a visible grouped owned block covering C, not removed
                    ownA_blocks = [by[bid] for bid in (ownA - remA) if bid in by and by[bid]["page"] == pi]
                    a_block_hit = int((bbox_mask(ownA_blocks, (H, W), pi) & C).sum())
                    ownB_blocks = [by[bid] for bid in ownB if bid in by and by[bid]["page"] == pi]
                    b_own_hit = int((bbox_mask(ownB_blocks, (H, W), pi) & C).sum())
                    ev_blocks = [by[bid] for bid in (extB | remB) if bid in by and by[bid]["page"] == pi]
                    ev_hit = int((bbox_mask(ev_blocks, (H, W), pi) & C).sum())
                    rem_hit = int((bbox_mask([by[bid] for bid in remB if bid in by and by[bid]["page"] == pi], (H, W), pi) & C).sum())
                    ext_hit = int((bbox_mask([by[bid] for bid in extB if bid in by and by[bid]["page"] == pi], (H, W), pi) & C).sum())
                    rec.update(owner=int(A), duplicate_in=int(B), a_full=a_full, b_subset=b_subset,
                               a_block_hit=a_block_hit, b_own_hit=b_own_hit, ev_hit=ev_hit,
                               rem_hit=rem_hit, ext_hit=ext_hit,
                               owner_vis=vis.get(A, 0), dup_vis=vis.get(B, 0))
                    if not a_full:
                        reason = "owner_not_full"
                    elif not b_subset:
                        reason = "dup_not_subset"
                    elif a_block_hit <= 0:
                        reason = "owner_block_not_visible"
                    elif b_own_hit > 0:
                        reason = "dup_in_owned"
                    elif len(it_by_id[B]["q"]["fragments"]) > 1:
                        reason = "dup_multi_fragment_review"
                    elif ev_hit <= 0:
                        reason = "no_clean_evidence"
                    else:
                        action = "erase_duplicate"
                        # v2 thorough clean: use the evidence block(s) intersecting C, erase all
                        # non-white pixels in their page bbox (including anti-alias/light ghost),
                        # minus B's own grouped/owned block bboxes. This removes disconnected
                        # gray remnants that a <170 connected-component-only erase leaves behind.
                        linked = []
                        for bid in (extB | remB):
                            b = by.get(bid)
                            if b is not None and b["page"] == pi and (bbox_mask([b], (H, W), pi) & C).any():
                                linked.append(b)
                        if linked:
                            ev_region = np.zeros((H, W), bool)
                            for b in linked:
                                bx0 = max(0, int(b["x0"]) - 4); by0 = max(0, int(b["y0"]) - 4)
                                bx1 = min(W, int(b["x1"]) + 4); by1 = min(H, int(b["y1"]) + 4)
                                ev_region[by0:by1, bx0:bx1] = True
                            gB = it_by_id[B]["g"]
                            protect_ids = set(recB.get("owned", []) or []) | set(recB.get("owned_visible", []) or []) | set((gB or {}).get("block_ids", []) or [])
                            protect = bbox_mask([by[bid] for bid in protect_ids if bid in by and by[bid]["page"] == pi], (H, W), pi)
                            erase_mask = ev_region & (gray < 250) & ~protect
                            rec["linked_blocks"] = [b["id"] for b in linked]
                            rec["protected_blocks"] = sorted(protect_ids)
                        else:
                            # fallback: grow light gray pixels connected to C
                            light = gray < 250
                            nlab2, lab2, _, _ = cv2.connectedComponentsWithStats(light.astype(np.uint8), 8)
                            lids = np.unique(lab2[C]); lids = lids[lids != 0]
                            erase_mask = np.isin(lab2, lids)
                        erase_candidates.append((len(decisions), B, pi, erase_mask.copy()))
                rec["action"] = action; rec["reason"] = reason or "ok"
                decisions.append(rec)

        # Protect multi-question duplicate clusters (doc: >=3 questions reuse -> review).
        adj = {}
        for d in decisions:
            if d["action"] == "erase_duplicate":
                A, B = int(d["owner"]), int(d["duplicate_in"])
                adj.setdefault(A, set()).add(B); adj.setdefault(B, set()).add(A)
        seen = set(); big_cluster = set()
        for node in list(adj):
            if node in seen:
                continue
            stack = [node]; comp = set()
            while stack:
                u = stack.pop()
                if u in comp:
                    continue
                comp.add(u); seen.add(u)
                stack.extend(adj.get(u, ()))
            if len(comp) > 2:
                big_cluster |= comp
        if big_cluster:
            for d in decisions:
                if d["action"] == "erase_duplicate" and (int(d["owner"]) in big_cluster or int(d["duplicate_in"]) in big_cluster):
                    d["action"] = "review"; d["reason"] = "multi_pair_cluster"
        # Build final erase masks only from decisions still approved after protection.
        erase_page = {qid: {} for qid in qids}
        for idx, B, pi, mask in erase_candidates:
            if decisions[idx]["action"] == "erase_duplicate":
                erase_page[B][pi] = erase_page[B].get(pi, np.zeros(mask.shape, bool)) | mask

        # apply erases to copies of PNGs
        outdir = OUT_ROOT / cfg["key"]
        (outdir / "crops/predicted").mkdir(parents=True, exist_ok=True)
        mod_pixels = {qid: {} for qid in qids}
        mod_dark = {qid: 0 for qid in qids}
        mod_light = {qid: 0 for qid in qids}
        for it in items:
            q = it["q"]; qid = q["id"]
            pls, size = placements[q["id"]]
            im = Image.open(base / "clean" / q["full_image"]).convert("RGB")
            arr = np.array(im)
            if erase_page.get(qid):
                gray_full = np.array(im.convert("L"))
                for page, x0, y0, x1, y1, cx, cy in pls:
                    em = erase_page[qid].get(page)
                    if em is None:
                        continue
                    sub = em[y0:y1, x0:x1]
                    if sub.any():
                        # blank only the exact masked pixels in canvas
                        yy, xx = np.where(sub)
                        ys_c = cy + yy; xs_c = cx + xx
                        is_dark = gray_full[ys_c, xs_c] < 170
                        mod_dark[qid] += int(is_dark.sum())
                        mod_light[qid] += int((~is_dark).sum())
                        arr[ys_c, xs_c] = 255
                        mod_pixels[qid][page] = mod_pixels[qid].get(page, 0) + int(sub.sum())
            outp = outdir / "crops/predicted" / Path(q["full_image"]).name
            Image.fromarray(arr).save(outp)
            # note after image path in item copy for report later
            it["after_image"] = str(outp)
        # evaluate before / after for all questions (pixel coverage style)
        eval_rows = []
        for it in items:
            rq = ref_by.get((it["num"], it["occ"]))
            if not rq:
                continue
            before = evaluate_question(it, M, rq, pages)
            after = evaluate_question(it, M, rq, pages, after_erase=erase_page.get(it["q"]["id"], {}))
            eval_rows.append(dict(num=it["num"], id=it["q"]["id"], before=before, after=after,
                                  changed_px=sum(mod_pixels.get(it["q"]["id"], {}).values()),
                                  changed_dark_px=mod_dark.get(it["q"]["id"], 0),
                                  changed_light_px=mod_light.get(it["q"]["id"], 0),
                                  base_image=str(P / cfg["base"] / "clean" / it["q"]["full_image"]),
                                  after_image=it["after_image"],
                                  fragments=it["q"]["fragments"],
                                  ref_fragments=rq.get("fragments", [])))
        cfg_out = dict(cfg, decisions=decisions, eval_rows=eval_rows,
                       elapsed=round(time.perf_counter() - t0, 2), dropped=doc.get("dropped", []))
        all_decisions.append(cfg_out)
        # print summary
        er = [d for d in decisions if d["action"] == "erase_duplicate"]
        print(f"\n=== {cfg['key']} rawTask{cfg['raw_task']} Q{cfg['target_q']} decisions={len(decisions)} erase={len(er)} t={cfg_out['elapsed']}s")
        for d in decisions:
            if d["action"] == "erase_duplicate" or d.get("duplicate_in") == next((it["q"]["id"] for it in items if it["num"] == cfg["target_q"]), None):
                print(f"  p{d['page']} C{d['cid']} area{d['area']} action={d['action']} owner={d.get('owner')} dup={d.get('duplicate_in')} vis={d.get('visible')} cover={d.get('cover')} reason={d['reason']} ext={d.get('ext_hit')} rem={d.get('rem_hit')} ownB={d.get('b_own_hit')} aBlk={d.get('a_block_hit')}")
        for row in eval_rows:
            if row["changed_px"] > 0 or str(row["num"]) == cfg["target_q"]:
                print(f"  Q{row['num']}: changed={row['changed_px']}px (dark={row['changed_dark_px']}, light={row['changed_light_px']}) before(miss={row['before']['miss']},extra={row['before']['extra']}) after(miss={row['after']['miss']},extra={row['after']['extra']})")
        (outdir / "decisions.json").write_text(json.dumps(cfg_out, ensure_ascii=False, indent=2), encoding="utf8")
    (OUT_ROOT / "all_decisions.json").write_text(json.dumps(all_decisions, ensure_ascii=False, indent=2), encoding="utf8")
    print("\nDONE", OUT_ROOT / "all_decisions.json")


if __name__ == "__main__":
    main()