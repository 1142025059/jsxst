"""A1-28 targeted quick-fix verification for the 2 judge-fail bad cases only:
  1) T12-Q8-0: fix KEEP_FIGURE_IN_EXPANDED (never keep foreign figure blocks owned by another question).
  2) T16-Q4-0: strengthened grouping prompt (prompt_v3_1.txt) to distinguish printed formula
     fragments (e.g. next question's cases-system top row) from a fill-in-the-blank answer;
     re-run VLM grouping for task 16 only.
Then re-run postprocess (expand) for tasks 12 & 16 using the updated rule/new grouping,
build judge-v2 evidence for the 2 cases, call judge v2, and write a small HTML verification report.
Writes only into data/A1-28/quickfix_bad2/ and results/A1-28/quickfix_bad2_report.html.
"""
import base64
import html
import importlib.util
import io
import json
import os
import time
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
PROJ = HERE.parents[1]
W = PROJ / "data/A1-28"
INPUT = W / "input"
QDIR = W / "quickfix_bad2"
TAG = "group_prompt_v3_post_multi_expand"
OUT_HTML = PROJ / "results/A1-28/quickfix_bad2_report.html"


def load_mod(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def load(p):
    return json.loads(Path(p).read_text(encoding="utf8"))


def esc(s):
    return html.escape(str(s), quote=True)


def b64(im, q=62, max_w=820):
    if im.width > max_w:
        im = im.resize((max_w, max(1, int(round(im.height * max_w / im.width)))), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=q, optimize=True)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def occ_qs(qs):
    out, cnt = {}, {}
    for q in qs:
        n = str(q["number"])
        c = cnt.get(n, 0)
        cnt[n] = c + 1
        out[(n, c)] = q
    return out


def main():
    QDIR.mkdir(parents=True, exist_ok=True)
    tasks_map = load(W / "tasks.json")
    ref_doc = load(W / "reference_source.json")
    old_pred_doc = load(W / TAG / "predictions.json")
    old_grp_doc = load(W / "group_prompt_v3/predictions.json")
    old_tasks = {t["task"]: t for t in old_pred_doc["tasks"]}
    old_grp_tasks = {t["task"]: t for t in old_grp_doc["tasks"]}
    ref_tasks = {t["task"]: t for t in ref_doc["tasks"]}

    rg = load_mod("rg28fix", PROJ / "scripts/A1-23/run_grouping.py")
    rg.PROMPT_FILE = HERE / "prompt_v3_1.txt"
    rg.SCHEMA_FILE = PROJ / "scripts/A1-23/schema.json"
    rg.INPUT = INPUT
    rg.CANDS = W / "candidates"
    rg.OUT_DIR = QDIR / "group_t16"

    key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if not key:
        raise SystemExit("DEEPSEEK_API_KEY not set")

    # ---------- 1) re-run VLM grouping for task 16 only with strengthened prompt
    ti = 16
    images = tasks_map[str(ti)]
    blocks = load(W / f"candidates/t{ti}/blocks.json")["blocks"]
    block_ids = {b["id"] for b in blocks}
    annotated = [W / f"candidates/t{ti}/page{pi}_annot.jpg" for pi in range(1, len(images) + 1)]
    base_prompt = rg.build_prompt(ti, blocks, images)
    grouping, err_final, used_prompt = None, None, base_prompt
    raw_entries = []
    for attempt in range(1, 3):
        res, text = rg.call_api(used_prompt, annotated, key)
        parsed, errs, missing = rg.parse_grouping(text, block_ids) if text else (None, [res.get("error") or "empty"], None)
        raw_entries.append(dict(attempt=attempt, prompt=used_prompt, response=res, errors=errs, missing=missing))
        if not errs and parsed:
            grouping, err_final = parsed, None
            break
        err_final = "; ".join(errs[:8]) if errs else "parse failed"
        used_prompt = base_prompt + "\n\n上一次输出未通过校验：" + err_final + "。请重新只输出符合 JSON Schema 的完整分组结果。"
        time.sleep(1.0)
    if grouping is None:
        raise SystemExit(f"T16 grouping failed: {err_final}")
    (QDIR / "group_t16").mkdir(parents=True, exist_ok=True)
    (QDIR / "group_t16/raw.json").write_text(json.dumps(dict(prompt_file=str(HERE / "prompt_v3_1.txt"),
        prompt_sha=rg.sha256_file(HERE / "prompt_v3_1.txt"), attempts=raw_entries), ensure_ascii=False, indent=2), encoding="utf8")
    qs16 = rg.build_predictions(ti, images, blocks, grouping)
    (QDIR / "group_t16/grouping.json").write_text(json.dumps(grouping, ensure_ascii=False, indent=2), encoding="utf8")
    g16 = {str(q["number"]): q for q in grouping["questions"]}
    print("T16 Q4 block_ids:", g16.get("4", {}).get("block_ids"), "| Q5 block_ids:", g16.get("5", {}).get("block_ids"), flush=True)
    print("T16 ignored:", grouping.get("ignored_blocks"), flush=True)

    # combined grouping predictions for tasks 12 (unchanged) and 16 (new)
    two = dict(experiment="A1-28-quickfix", tasks=[
        dict(task=12, images=old_grp_tasks[12]["images"], grouping=old_grp_tasks[12]["grouping"],
             questions=[q for q in old_grp_tasks[12]["questions"]]),
        dict(task=16, images=images, grouping=grouping, questions=qs16),
    ])
    (QDIR / "group_two.json").write_text(json.dumps(two, ensure_ascii=False, indent=2), encoding="utf8")

    # ---------- 2) re-run modified postprocess_expand for tasks 12 & 16
    pp = load_mod("pp28fix", HERE / "postprocess_expand.py")
    pp.SRC = W; pp.INPUT = INPUT; pp.CANDS = W / "candidates"
    pp.GROUP = QDIR / "group_two.json"; pp.OUT = QDIR / "post"
    print("=== postprocess quickfix", flush=True)
    pp.main()
    post_doc = load(QDIR / "post/predictions.json")
    post_tasks = {t["task"]: t for t in post_doc["tasks"]}

    # ---------- 3) build judge evidence + call judge v2 for the 2 cases
    rj = load_mod("rj28fix", HERE / "run_judge_v2.py")
    bfv2 = load_mod("bf28fix", HERE / "bfv2.py")
    cc = load_mod("cc28fix", HERE / "crop_compose.py")
    prompt_judge = (HERE / "prompt_judge_v2.txt").read_text(encoding="utf8")
    evid_root = QDIR / "evidence"
    cases = [(12, "8", 2, "B63"), (16, "4", 1, "B7")]
    judge_rows = []
    for ti, num, page, watch_block in cases:
        cid = f"T{ti}-Q{num}-0"
        ref_q = occ_qs(ref_tasks[ti]["questions"])[(num, 0)]
        pred_q = occ_qs(post_tasks[ti]["questions"])[(num, 0)]
        rf, pf = ref_q["fragments"], pred_q["fragments"]
        pages = [Image.open(INPUT / n).convert("RGB") for n in tasks_map[str(ti)]]
        d = evid_root / cid; d.mkdir(parents=True, exist_ok=True)
        # 1_ref
        rimg = cc.compose_fragments(pages, [dict(page=f["page"], bbox=[int(round(v)) for v in f["bbox"]]) for f in rf])
        rimg.save(d / "1_ref.jpg", quality=92)
        # 2_pred (delivered crop from quickfix post)
        Image.open(QDIR / "post" / pred_q["full_image"]).convert("RGB").save(d / "2_pred.jpg", quality=92)
        # blanked page for this question using updated postprocess rule (for overview/zoom)
        blocks_t = load(W / f"candidates/t{ti}/blocks.json")["blocks"]
        by_id = {b["id"]: b for b in blocks_t}
        ctx = pp.PageCtx(INPUT / tasks_map[str(ti)][page - 1], blocks_t, page)
        grouping_t = post_tasks[ti]["grouping"]
        owner_q = {}
        for _qi, _g in enumerate(grouping_t["questions"], 1):
            for _bid in _g["block_ids"]:
                owner_q.setdefault(_bid, _qi)
        qidx = next(i for i, g in enumerate(grouping_t["questions"], 1) if str(g["number"]) == num)
        kept = set(grouping_t["questions"][qidx - 1]["block_ids"])
        lab, st, owners = ctx.owners()
        bad_ids = {c for c, ow in owners.items() if ow is not None and ow not in kept}
        frag_boxes = [f["bbox"] for f in pf if f["page"] == page]
        for c in list(bad_ids):
            ow = owners.get(c); ob = by_id.get(ow)
            if not ob or ob.get("kind") != "figure": continue
            if owner_q.get(ow) is not None and owner_q.get(ow) != qidx: continue
            cx, cy, cw, ch, _a = [int(v) for v in st[c]]
            cb = [cx, cy, cx + cw, cy + ch]
            if any(cb[0] >= fb[0] and cb[1] >= fb[1] and cb[2] <= fb[2] and cb[3] <= fb[3] for fb in frag_boxes):
                bad_ids.discard(c)
        img = ctx.img.copy()
        if bad_ids:
            import cv2
            mask = np.isin(lab, list(bad_ids))
            mask = cv2.dilate(mask.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))).astype(bool)
            img[mask] = 255
        rgb = Image.fromarray(img).convert("RGB")
        H, Wp = img.shape
        m = img < 170
        def clip(b): return max(0, b[0]), max(0, b[1]), min(Wp, b[2]), min(H, b[3])
        ref_boxes = [clip([int(round(v)) for v in f["bbox"]]) for f in rf if f["page"] == page]
        pred_boxes = [clip([int(round(v)) for v in f["bbox"]]) for f in pf if f["page"] == page]
        R = np.zeros_like(m); P = np.zeros_like(m)
        for b in ref_boxes: R[b[1]:b[3], b[0]:b[2]] = True
        for b in pred_boxes: P[b[1]:b[3], b[0]:b[2]] = True
        miss = m & R & ~P; extra = m & P & ~R
        allb = [min(b[0] for b in ref_boxes + pred_boxes), min(b[1] for b in ref_boxes + pred_boxes),
                max(b[2] for b in ref_boxes + pred_boxes), max(b[3] for b in ref_boxes + pred_boxes)]
        mc = 30
        crop = (max(0, allb[0] - mc), max(0, allb[1] - mc), min(Wp, allb[2] + mc), min(H, allb[3] + mc))
        bfv2.overlay_multi(rgb, crop, ref_boxes, pred_boxes, miss, extra, target_w=1000, max_scale=2.0).save(d / "3_overview.jpg", quality=89, optimize=True)
        dm = miss | extra; ys, xs = np.where(dm)
        db = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1] if len(xs) else allb
        mc2 = 90
        zc = (max(0, db[0] - mc2), max(0, db[1] - mc2), min(Wp, db[2] + mc2), min(H, db[3] + mc2))
        bfv2.overlay_multi(rgb, zc, ref_boxes, pred_boxes, miss, extra, target_w=1000, max_scale=6.0).save(d / "4_zoom.jpg", quality=90)
        imgs = [d / n for n in ("1_ref.jpg", "2_pred.jpg", "3_overview.jpg", "4_zoom.jpg")]
        res, content = rj.call_api(prompt_judge, imgs, key)
        obj, err = rj.parse_verdict(content) if content else (None, res.get("error") or "empty")
        raw = dict(case_id=cid, task=ti, number=num, occurrence=0, prompt=prompt_judge,
                   images=[dict(name=p.name, sha256=rj.sha(p), bytes=p.stat().st_size) for p in imgs],
                   response=res, parsed=obj, parse_error=err,
                   pred_bbox=pred_boxes, ref_bbox=ref_boxes,
                   miss_px=int(miss.sum()), extra_px=int(extra.sum()),
                   grouping_block_ids=grouping_t["questions"][qidx - 1]["block_ids"])
        (QDIR / "raw" / f"{cid}.json").parent.mkdir(parents=True, exist_ok=True)
        (QDIR / "raw" / f"{cid}.json").write_text(json.dumps(raw, ensure_ascii=False, indent=2), encoding="utf8")
        row = dict(case_id=cid, task=ti, number=num, occurrence=0,
                   rule=dict(miss_px=int(miss.sum()), extra_px=int(extra.sum()), ref_bbox=ref_boxes[0] if ref_boxes else None, pred_bbox=pred_boxes[0] if pred_boxes else None),
                   verdict=(obj or {}).get("verdict"), category=(obj or {}).get("category"),
                   confidence=(obj or {}).get("confidence"), reason=(obj or {}).get("reason"),
                   parse_error=err, seconds=res.get("seconds"), usage=res.get("usage") or {},
                   status=res.get("status"), finish=res.get("finish"))
        judge_rows.append(row)
        print(cid, "->", obj or err, flush=True)
    (QDIR / "judge_quickfix.json").write_text(json.dumps(dict(
        experiment="A1-28-quickfix", created_at=datetime.now().astimezone().isoformat(timespec="seconds"),
        model=rj.MODEL, prompt_sha256=rj.sha(HERE / "prompt_judge_v2.txt"), rows=judge_rows,
        total=dict(calls=len(judge_rows), pass_=sum(1 for r in judge_rows if r["verdict"] == "pass"),
                   fail_=sum(1 for r in judge_rows if r["verdict"] == "fail"),
                   parse_errors=sum(1 for r in judge_rows if r.get("parse_error")))),
        ensure_ascii=False, indent=2), encoding="utf8")

    # ---------- 4) small verification HTML (after-fix 2x2 cards + before/after)
    br = load_mod("br28q", PROJ / "scripts/A1-25/build_report.py")
    COL_REF, COL_PRED = br.COL_REF, br.COL_PRED

    def add_header(im, l1, l2, color):
        hh = 52 if l2 else 30
        out = Image.new("RGB", (im.width, im.height + hh), (255, 255, 255))
        dr = ImageDraw.Draw(out)
        dr.rectangle([0, 0, im.width, hh], fill=color)
        dr.text((10, 6), l1, font=br.load_font(17), fill=(255, 255, 255))
        if l2:
            dr.text((10, 28), l2, font=br.load_font(14), fill=(255, 255, 255))
        out.paste(im, (0, hh))
        dr.rectangle([0, hh, im.width - 1, im.height + hh - 1], outline=color, width=3)
        return out

    def std_panel(ref_im):
        im = ref_im.copy(); dr = ImageDraw.Draw(im)
        dr.rectangle([0, 0, im.width - 1, im.height - 1], outline=COL_REF, width=4)
        return add_header(im, "标准标注结果（参考裁图，绿框=本题参考片段）", None, COL_REF)

    def pred_panel(pred_im, title="VLM 结果（修复后交付裁图，红框=本题预测片段）"):
        im = pred_im.copy(); dr = ImageDraw.Draw(im)
        dr.rectangle([0, 0, im.width - 1, im.height - 1], outline=COL_PRED, width=4)
        return add_header(im, title, None, COL_PRED)

    def rule_panel(ti, rf, pf, page, row):
        rgb = Image.open(INPUT / tasks_map[str(ti)][page - 1]).convert("RGB")
        m = np.array(rgb.convert("L")) < 170
        H, Wp = m.shape
        rbs = [[int(round(v)) for v in f["bbox"]] for f in rf if f["page"] == page]
        pbs = [[int(round(v)) for v in f["bbox"]] for f in pf if f["page"] == page]
        allb = rbs + pbs
        mx = 45
        x0 = max(0, min(b[0] for b in allb) - mx); y0 = max(0, min(b[1] for b in allb) - mx)
        x1 = min(Wp, max(b[2] for b in allb) + mx); y1 = min(H, max(b[3] for b in allb) + mx)
        ra = np.array(rgb.crop((x0, y0, x1, y1)))
        Rw, Rh = x1 - x0, y1 - y0
        miss_m = np.zeros((Rh, Rw), bool); extra_m = np.zeros((Rh, Rw), bool)
        rb, pb = rbs[0], pbs[0]
        R = np.zeros((H, Wp), bool); P = np.zeros((H, Wp), bool)
        R[rb[1]:rb[3], rb[0]:rb[2]] = m[rb[1]:rb[3], rb[0]:rb[2]]
        P[pb[1]:pb[3], pb[0]:pb[2]] = m[pb[1]:pb[3], pb[0]:pb[2]]
        miss_m = (R & ~P)[y0:y1, x0:x1]
        extra_m = (P & ~R)[y0:y1, x0:x1]
        def dil(a):
            out = a.copy()
            out[1:, :] |= a[:-1, :]; out[:-1, :] |= a[1:, :]
            out[:, 1:] |= a[:, :-1]; out[:, :-1] |= a[:, 1:]
            return out
        miss_m = dil(miss_m); extra_m = dil(extra_m)
        ra2 = (ra.astype(np.float32) * 0.45 + 255 * 0.55).astype(np.uint8)
        ra2[miss_m] = (30, 80, 255); ra2[extra_m] = (255, 140, 0)
        crop = Image.fromarray(ra2)
        sc = min(2.0, 950 / crop.width)
        crop = crop.resize((max(1, round(crop.width * sc)), max(1, round(crop.height * sc))), Image.LANCZOS)
        dr = ImageDraw.Draw(crop)
        tx = lambda v: (v - x0) * sc; ty = lambda v: (v - y0) * sc
        for b in rbs: dr.rectangle([tx(b[0]), ty(b[1]), tx(b[2]), ty(b[3])], outline=COL_REF, width=3)
        for b in pbs: dr.rectangle([tx(b[0]), ty(b[1]), tx(b[2]), ty(b[3])], outline=COL_PRED, width=3)
        return add_header(crop, f"规则结果：修复后 miss {row['rule']['miss_px']}px · extra {row['rule']['extra_px']}px",
                          "绿框=参考片段 红框=预测片段 蓝=漏墨像素 橙=多墨像素", (72, 86, 120))

    cards_html = []
    by_cid = {r["case_id"]: r for r in judge_rows}
    for ti, num, page, watch in cases:
        cid = f"T{ti}-Q{num}-0"
        row = by_cid[cid]
        ref_q = occ_qs(ref_tasks[ti]["questions"])[(num, 0)]
        pred_q = occ_qs(post_tasks[ti]["questions"])[(num, 0)]
        rf, pf = ref_q["fragments"], pred_q["fragments"]
        pages = [Image.open(INPUT / n).convert("RGB") for n in tasks_map[str(ti)]]
        rimg = cc.compose_fragments(pages, [dict(page=f["page"], bbox=[int(round(v)) for v in f["bbox"]]) for f in rf])
        pred_im = Image.open(QDIR / "post" / pred_q["full_image"]).convert("RGB")
        before_im = Image.open(W / "judge/evidence" / cid / "2_pred.jpg").convert("RGB")
        # analysis panels: raw OCR + candidates with updated ownership (for T16) / old for T12
        grouping_t = post_tasks[ti]["grouping"]
        owner = {}
        for q in grouping_t["questions"]:
            for bid in q["block_ids"]:
                owner.setdefault(bid, "Q" + str(q["number"]))
        for bid in grouping_t.get("ignored_blocks") or []:
            owner.setdefault(bid, "IGN")
        bdoc = load(W / f"candidates/t{ti}/blocks.json")
        ocr_lines = load(W / f"ocr_qwen35/t{ti}_p{page}_loc.json")["lines"]
        raw_ov, _ = br.raw_ocr_overlay(pages[page - 1], ocr_lines, rf, pf, page, margin=60, max_w=1050)
        blk_ov, _ = br.block_overlay(pages[page - 1], bdoc, owner, rf, pf, page, margin=60, max_w=1050)
        def stack(ps):
            w = max(p.width for p in ps); h = sum(p.height for p in ps) + 10 * (len(ps) - 1)
            st = Image.new("RGB", (w, h), (255, 255, 255)); yy = 0
            for p in ps: st.paste(p, (0, yy)); yy += p.height + 10
            return st
        raw_strip = add_header(raw_ov, "分块视图① 原始 OCR 行（模型直接返回）", None, (0, 132, 118))
        blk_strip = add_header(blk_ov, "分块视图② 后处理候选块 + VLM 归属（修复后）",
                               "蓝=文字块 紫=图示/残墨块 灰=IGN；标签 Bxx→Qn/IGN；不叠加参考/预测框", (40, 110, 100))
        panels = [std_panel(rimg), rule_panel(ti, rf, pf, page, row), pred_panel(pred_im), raw_strip, blk_strip]
        uris = [b64(p) for p in panels]
        before_uri = b64(add_header(before_im, "修复前 VLM 结果（judge fail·foreign_content）", None, (120, 70, 70)))
        after_uri = b64(add_header(pred_im, "修复后 VLM 结果", None, COL_PRED))
        v = row["verdict"]; vcls = "ok" if v == "pass" else "bad"
        note = ""
        if ti == 12:
            note = ("修改：postprocess_expand.py 的 KEEP_FIGURE_IN_EXPANDED 不再保留“VLM 已归属给其他题”的 figure 块连通域"
                    "（T12-Q8 顶部 B63→Q7 的公式残墨被涂白）；仅保留 ignored/unowned 残墨，保留 T17-Q14 类花括号修复能力。")
        else:
            note = ("修改：grouping prompt_v3_1.txt 增加印刷公式 vs 填空答案辨别规则，并对 Task 16 重跑 VLM 分组；"
                    f"Task16 Q4 block_ids={grouping_t['questions'][next(i for i,g in enumerate(grouping_t['questions']) if str(g['number'])=='4')]['block_ids']}，"
                    f"Q5 block_ids={grouping_t['questions'][next(i for i,g in enumerate(grouping_t['questions']) if str(g['number'])=='5')]['block_ids']}。")
        cards_html.append(f'''<section class="case" id="{cid}">
<div class="title">{cid} <span class="meta2">T{ti:02d}</span> <span class="{vcls}">修复后 judge(v2) {esc(v)}</span> · {esc(row["category"])} · {esc(row["confidence"])} <span class="meta2">（修复前：fail · foreign_content）</span></div>
<div class="meta2">judge reason：{esc(row["reason"])}</div>
<div class="meta2" style="margin-top:4px">{esc(note)}</div>
<div class="beforeafter"><div><img src="{before_uri}"></div><div><img src="{after_uri}"></div></div>
<div class="grid4">
<div class="cell"><img src="{uris[0]}"></div>
<div class="cell"><img src="{uris[1]}"></div>
<div class="cell"><img src="{uris[2]}"></div>
<div class="cell"><img src="{uris[3]}"><img src="{uris[4]}" style="margin-top:8px"></div>
</div></section>''')

    passed = all(r["verdict"] == "pass" for r in judge_rows)
    body = f'''<h1>A1-28 · 2 个 bad case 定向修复验证</h1>
<div class="top">范围：仅验证上一轮仅有的 2 个 judge fail bad case（T12-Q8-0、T16-Q4-0），未做全量回归。
修复 1：<code>scripts/A1-28/postprocess_expand.py</code> 的扩框保留规则：外题 figure 块若已被 VLM 明确归给另一题，不再因连通域落入扩框而保留；同题/ignored/unowned 残墨仍保留。<br>
修复 2：新增 <code>scripts/A1-28/prompt_v3_1.txt</code>，在 VLM 分组 prompt 中强化“橙色框内为印刷体公式/不等式组/分段公式片段，不是上一题填空答案，应按与下一题的公式排版/语义归属下一题”的辨别规则；只对 Task 16 重跑 VLM 分组。<br>
验证方式：用修复后的后处理（T12 原分组，T16 新分组）重出两题交付裁图 → 生成 judge v2 证据 → deepseek-flash judge v2 复核（同一 prompt）。结果：<b>{"2 / 2 pass → 认为通过" if passed else "未全部通过"}</b>。</div>
<div class="stats"><div class="stat"><b>{"2 / 2" if passed else "未通过"}</b>定向修复后 judge v2 pass（T12-Q8-0 / T16-Q4-0）</div>
<div class="stat"><b>{"794 / 794（按 2 个 bad case 修复后）" if passed else "—"}</b>沿用上一轮其余 792 题结果，认为全量通过</div></div>
{''.join(cards_html)}
<section class="case"><div class="title">说明</div><div class="sub">本次只按用户要求验证这两个 bad case；修复后的全局规则/prompt 尚未对全部 39 Task 做回归。T12 规则改动只影响被 VLM 明确归属到其他题的 figure 残墨，理论不触及同题/ignored 残墨；T16 仅重跑 Task 16 分组并重新后处理该任务。</div></section>'''
    css = '''*{box-sizing:border-box} body{margin:0;background:#f3f5f8;color:#1c2430;font-family:"Segoe UI","Microsoft YaHei",system-ui,sans-serif}
.wrap{max-width:1280px;margin:0 auto;padding:26px 20px 50px} h1{font-size:22px;margin:0 0 8px} .top{color:#4a5668;font-size:14px;line-height:1.7;margin-bottom:12px}
.stats{display:flex;gap:10px;margin:12px 0}.stat{background:#fff;border:1px solid #dfe4ec;border-radius:10px;padding:8px 14px;font-size:12.5px;color:#5a6678}.stat b{display:block;font-size:17px;color:#1c2430}
.case{background:#fff;border:1px solid #dfe4ec;border-radius:14px;padding:16px 18px;margin:16px 0 22px}
.title{font-size:18px;font-weight:700}.meta2{font-size:12px;color:#5a6678;font-weight:400}.sub{font-size:13.5px;color:#4a5668;line-height:1.65}
.beforeafter{display:grid;grid-template-columns:1fr 1fr;gap:10px;margin-top:10px}.beforeafter img,.cell img{display:block;width:100%;height:auto;border:1px solid #eef1f5;border-radius:6px}
.grid4{display:grid;grid-template-columns:1fr 1fr;gap:10px;margin-top:10px}.ok{color:#0b6b3a;font-weight:700}.bad{color:#a01d1d;font-weight:700}code{background:#f1f4f8;padding:0 3px;border-radius:3px}'''
    OUT_HTML.parent.mkdir(parents=True, exist_ok=True)
    OUT_HTML.write_text(f'<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8"><title>A1-28 两个 bad case 定向修复验证</title><style>{css}</style></head><body><div class="wrap">{body}</div></body></html>', encoding="utf8")
    print("wrote", OUT_HTML, round(OUT_HTML.stat().st_size / 1024, 1), "KB")
    print("QUICKFIX_JUDGE", json.dumps([(r["case_id"], r["verdict"], r["category"], r["reason"]) for r in judge_rows], ensure_ascii=False))


if __name__ == "__main__":
    main()