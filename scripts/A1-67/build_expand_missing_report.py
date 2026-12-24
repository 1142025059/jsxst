# -*- coding: utf-8 -*-
"""Read-only report: cases where removing bbox expansion would miss real content.

Uses only existing A1-64 test_new20 records:
  group_think/predictions.json + candidates/t{n}/blocks.json + original inputs + reference_source.json
No OCR/VLM calls and no re-running of the pipeline.
"""
import base64, html, json, sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

P = Path(r"C:\workspace\interview\____offerGiveMe\project\jsxst")
sys.path.insert(0, str(P / "scripts/A1-64"))
import postprocess_expand as pe
from candidate_filter import filter_blocks_doc

BASE = P / "data/A1-64/test_new20"
SRC = P / "data/A1-61/base_new20"
INPUT = SRC / "input"
TASKS = json.loads((SRC / "tasks.json").read_text(encoding="utf8"))
GRP = json.loads((BASE / "group_think/predictions.json").read_text(encoding="utf8"))
REF = json.loads((SRC / "reference_source.json").read_text(encoding="utf8"))
FLAGS = json.loads((BASE / "flags/flags.json").read_text(encoding="utf8"))["flags"]
SUMMARY = json.loads((BASE / "summary.json").read_text(encoding="utf8"))
MAPPING = json.loads((P / "data/A1-67/test_new20_to_raw_task_mapping.json").read_text(encoding="utf8"))["mapping"]
OUT = P / "results/A1-67/expand_missing_badcases"
OUT.mkdir(parents=True, exist_ok=True)
IMG_DIR = OUT / "assets"
IMG_DIR.mkdir(exist_ok=True)
INK = 170
flag_by = {(f["task"], str(f["key"][0]), f["key"][1]): f for f in FLAGS}
judge_by = {(r["task"], str(r["number"])): r for r in SUMMARY["rows"]}
ref_tasks = {t["task"]: t for t in REF["tasks"]}


def font(size, bold=False):
    paths = ("C:/Windows/Fonts/msyhbd.ttc", "C:/Windows/Fonts/msyh.ttc") if bold else ("C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/arial.ttf")
    for p in paths:
        try:
            return ImageFont.truetype(p, size)
        except Exception:
            pass
    return ImageFont.load_default()


def b64(path):
    return "data:image/jpeg;base64," + base64.b64encode(Path(path).read_bytes()).decode("ascii")


def qord(qs):
    out, cnt = {}, {}
    for q in qs:
        n = str(q["number"]); c = cnt.get(n, 0); cnt[n] = c + 1
        out[n + "#" + str(c)] = q
    return out


def runs_from_group(g, by_id, pn, excluded):
    ids = [bid for bid in sorted(g["block_ids"], key=lambda x: int(x[1:]))
           if bid in by_id and bid not in pn and bid not in excluded]
    runs = []
    for bid in ids:
        b = by_id[bid]
        key = (b["page"], b["column"])
        if runs and runs[-1][0] == key:
            runs[-1][1].append(b)
        else:
            runs.append((key, [b]))
    return runs


def cov_mask(boxes, shape):
    H, W = shape
    m = np.zeros((H, W), dtype=bool)
    for x0, y0, x1, y1 in boxes:
        m[max(0, int(y0)):min(H, int(y1)), max(0, int(x0)):min(W, int(x1))] = True
    return m


def draw_boxes(im, origin, items):
    x0, y0 = origin
    d = ImageDraw.Draw(im)
    for boxes, col, w in items:
        for bb in boxes:
            d.rectangle([bb[0] - x0, bb[1] - y0, bb[2] - x0, bb[3] - y0], outline=col, width=w)
    return im


def make_case_images(row, task_id, num):
    ti = task_id
    # page 1 for all selected cases
    fn = TASKS[str(ti)][0]
    page = Image.open(INPUT / fn).convert("RGB")
    W, H = page.size
    ink = np.array(page.convert("L")) < INK
    ref_boxes = sum(row["ref_boxes"].values(), [])
    unexp_boxes = sum(row["unexp_boxes"].values(), [])
    exp_boxes = sum(row["exp_boxes"].values(), [])
    rescued_mask = np.zeros((H, W), dtype=bool)
    for rb in ref_boxes:
        pass
    refm = cov_mask(ref_boxes, (H, W)) & ink
    um = cov_mask(unexp_boxes, (H, W))
    em = cov_mask(exp_boxes, (H, W))
    rescued_mask = refm & ~um & em
    still_mask = refm & ~em

    # crops
    def crop_save(box, name, border):
        x0, y0, x1, y1 = [int(v) for v in box]
        x0 = max(0, x0); y0 = max(0, y0); x1 = min(W, x1); y1 = min(H, y1)
        cr = page.crop((x0, y0, x1, y1))
        # add 3px colored border
        canvas = Image.new("RGB", (cr.width + 6, cr.height + 6), border)
        canvas.paste(cr, (3, 3))
        p = IMG_DIR / name
        canvas.save(p, quality=92)
        return p

    ref_p = crop_save(ref_boxes[0], f"raw{row['raw_task']}_Q{num}_ref.jpg", (0, 180, 70))
    un_p = crop_save(unexp_boxes[0], f"raw{row['raw_task']}_Q{num}_noexp.jpg", (40, 100, 235))
    ex_p = crop_save(exp_boxes[0], f"raw{row['raw_task']}_Q{num}_exp.jpg", (230, 50, 40))

    # overview with margin
    allb = ref_boxes + unexp_boxes + exp_boxes
    m = 36
    ox0 = max(0, min(b[0] for b in allb) - m); oy0 = max(0, min(b[1] for b in allb) - m)
    ox1 = min(W, max(b[2] for b in allb) + m); oy1 = min(H, max(b[3] for b in allb) + m)
    ov = page.crop((ox0, oy0, ox1, oy1)).convert("RGB")
    arr = np.array(ov).astype(np.float32)
    sub_res = rescued_mask[oy0:oy1, ox0:ox1]
    sub_still = still_mask[oy0:oy1, ox0:ox1]
    arr[sub_res] = arr[sub_res] * 0.25 + np.array([255, 0, 210], dtype=np.float32) * 0.75
    arr[sub_still] = arr[sub_still] * 0.25 + np.array([0, 190, 255], dtype=np.float32) * 0.75
    ov = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).convert("RGB")
    draw_boxes(ov, (ox0, oy0), [(ref_boxes, (0, 180, 70), 3), (unexp_boxes, (40, 100, 235), 2), (exp_boxes, (230, 50, 40), 2)])
    ovp = IMG_DIR / f"raw{row['raw_task']}_Q{num}_overview.jpg"
    ov.save(ovp, quality=92)
    return dict(ref=ref_p, noexp=un_p, exp=ex_p, overview=ovp)


def main():
    selected = []  # (test_task, num, row)
    for task in GRP["tasks"]:
        ti = task["task"]
        images = task["images"]
        raw_doc = json.loads((P / f"data/A1-61/base_new20/candidates/t{ti}/blocks.json").read_text(encoding="utf8"))
        doc, _ = filter_blocks_doc(raw_doc, INPUT, images)
        blocks = doc["blocks"]
        by_id = {b["id"]: b for b in blocks}
        pages, pn, _ = pe.prepare_task_pages(images, blocks, doc.get("furniture", []), INPUT)
        ink_by_page = {pi: (np.array(Image.open(INPUT / fn).convert("L")) < INK) for pi, fn in enumerate(images, 1)}
        refq = qord(ref_tasks[ti]["questions"])
        glist = task["grouping"]["questions"]
        for qi, g in enumerate(glist, 1):
            num = str(g["number"])
            same_before = sum(1 for x in glist[:qi - 1] if str(x["number"]) == num)
            key = (ti, num, same_before)
            rq = refq.get(num + "#" + str(same_before))
            if not rq:
                continue
            runs = runs_from_group(g, by_id, pn, set(g.get("excluded_block_ids", [])))
            if not runs:
                continue
            unexp_by_page, exp_by_page = {}, {}
            for (page, column), bs in runs:
                W, H = pages[page].W, pages[page].H
                U = [min(b["x0"] for b in bs), min(b["y0"] for b in bs), max(b["x1"] for b in bs), max(b["y1"] for b in bs)]
                orig = [max(0, U[0] - pe.PAD[0]), max(0, U[1] - pe.PAD[1]), min(W, U[2] + pe.PAD[2]), min(H, U[3] + pe.PAD[3])]
                ex = max(pe.EXP_X_MIN, int(round(pe.EXP_X_RATIO * pages[page].font)))
                ey = max(pe.EXP_Y_MIN, int(round(pe.EXP_Y_RATIO * pages[page].font)))
                expanded = pe.expand_bbox(orig, ex, ey, W, H)
                unexp_by_page.setdefault(page, []).append(orig)
                exp_by_page.setdefault(page, []).append(expanded)
            ref_by_page = {}
            for f in rq.get("fragments", []):
                ref_by_page.setdefault(f["page"], []).append(f["bbox"])
            total_ref_ink = unexp_miss = exp_miss = rescued = 0
            for page, rboxes in ref_by_page.items():
                ink = ink_by_page[page]
                H, W = ink.shape
                refm = cov_mask(rboxes, (H, W)) & ink
                um = cov_mask(unexp_by_page.get(page, []), (H, W))
                em = cov_mask(exp_by_page.get(page, []), (H, W))
                total_ref_ink += int(refm.sum())
                unexp_miss += int((refm & ~um).sum())
                exp_miss += int((refm & ~em).sum())
                rescued += int((refm & ~um & em).sum())
            if rescued >= 16 and exp_miss <= 30:
                selected.append((ti, num, same_before, dict(
                    resc_total=rescued, unexp_miss=unexp_miss, exp_miss=exp_miss,
                    total_ref_ink=total_ref_ink,
                    ref_boxes={str(k): v for k, v in ref_by_page.items()},
                    unexp_boxes={str(k): v for k, v in unexp_by_page.items()},
                    exp_boxes={str(k): v for k, v in exp_by_page.items()},
                )))
    # order by rescued desc
    selected.sort(key=lambda x: -x[3]["resc_total"])
    print("selected", [(x[0], x[1], x[3]["resc_total"]) for x in selected])

    # descriptions per test task/question (verified from existing images)
    desc = {
        (20, "14"): ("不等式组第一行 `2x + 3y ≤ 6` 被整体裁掉", "不扩框时 bbox 从 y=357 开始，第一行不等式完全在图外；扩框后从 y=323 开始覆盖该行。"),
        (3, "15"): ("底部四个图形序号 ① ② ③ ④ 被裁掉", "不扩框时 bbox 到 y=1539 结束，四个序号在 y≈1540–1580；扩框后延伸到 y=1575，序号恢复可见。"),
        (16, "8"): ("右侧答题括号“（ ）”的右半被裁掉", "不扩框时 bbox 到 x=1558，右括号墨迹被切；扩框后到 x=1569，完整保留。"),
        (18, "15"): ("分数 5/6 的分子 5 顶部被裁掉", "不扩框时 bbox 顶部 y=118，分子“5”上沿在 y=106–118；扩框后顶部到 y=82，分子完整。"),
    }

    cards = []
    for ti, num, occ, row in selected:
        m = MAPPING[str(ti)]
        raw_task = m["raw_task"]
        row["raw_task"] = raw_task
        imgs = make_case_images(row, ti, num)
        fl = flag_by.get((ti, num, occ))
        j = judge_by.get((ti, num))
        title, detail = desc.get((ti, num), ("不扩框会裁掉参考内容", ""))
        if fl:
            f0 = fl["fragments"][0]
            exp_status = f"扩框后 strict flag：`{', '.join(fl['reasons'])}`（miss {f0['miss_px']}px / extra {f0['extra_px']}px）"
        else:
            exp_status = "扩框后 strict 直接通过（无 flag）"
        judge_txt = ""
        if j:
            judge_txt = f"judge v2：<b>{html.escape(str(j.get('verdict')))}</b> · {html.escape(str(j.get('category')))} — {html.escape(str(j.get('reason')))}"
        cards.append(f"""
        <div class="card case" id="case-{raw_task}-{num}">
          <div class="head"><h2>raw_data Task {raw_task} · Q{num}</h2>
          <span class="pill {'warn' if fl else 'ok'}">{'扩框后仍 strict flag / judge pass' if fl and j and j.get('verdict')=='pass' else ('扩框后 strict 通过' if not fl else '扩框后 strict flag')}</span></div>
          <div class="summary"><b>不扩框会缺什么：</b>{html.escape(title)}。{html.escape(detail)}</div>
          <div class="muted">参考墨迹 {row['total_ref_ink']}px ｜ 不扩框漏墨 <b>{row['unexp_miss']}px</b> ｜ 扩框后漏墨 <b>{row['exp_miss']}px</b> ｜ 扩框救回 <b class="mag">{row['resc_total']}px</b>　｜　{exp_status}</div>
          <div class="muted small">原 test_new20 Task{ti} → raw_data Task{raw_task}（{m['raw_pdf']}）｜参考 bbox `{row['ref_boxes'].get('1')}` ｜不扩框 bbox `{row['unexp_boxes'].get('1')}` ｜扩框 bbox `{row['exp_boxes'].get('1')}`</div>
          {f'<div class="judge">{judge_txt}</div>' if judge_txt else ''}
          <div class="grid4">
            <figure><figcaption>参考标准（绿框裁图）</figcaption><img src="{b64(imgs['ref'])}"></figure>
            <figure><figcaption class="blue">不扩框裁图（内容被切掉）</figcaption><img src="{b64(imgs['noexp'])}"></figure>
            <figure><figcaption class="red">扩框后裁图（内容恢复）</figcaption><img src="{b64(imgs['exp'])}"></figure>
            <figure><figcaption>原页 ROI：绿=参考 · 蓝=不扩框 · 红=扩框 · 品红=扩框救回</figcaption><img src="{b64(imgs['overview'])}"></figure>
          </div>
        </div>""")

    html_doc = f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>A1-64 记录分析：不扩框会缺失内容的 Bad Case</title>
<style>
:root{{--bg:#f5f7fb;--ink:#1f2937;--mut:#6b7280;--line:#e5e7eb;--ac:#2563eb;--ok:#15803d;--bad:#b91c1c;--mag:#c026d3}}
*{{box-sizing:border-box}} body{{margin:0;background:var(--bg);color:var(--ink);font:14px/1.65 -apple-system,BlinkMacSystemFont,"Segoe UI","Microsoft YaHei",sans-serif}}
.wrap{{max-width:1320px;margin:0 auto;padding:28px 22px 70px}} h1{{font-size:25px;margin:0 0 6px}}
h2{{font-size:19px;margin:0}} .sub{{color:var(--mut);margin:0 0 16px}}
.card{{background:#fff;border:1px solid var(--line);border-radius:12px;padding:16px 18px;margin:14px 0;box-shadow:0 1px 2px rgba(15,23,42,.04)}}
.note{{border-left:4px solid var(--ac);background:#eff6ff;padding:12px 14px;border-radius:8px;margin:12px 0}}
.note.good{{border-left-color:var(--ok);background:#f0fdf4}}
.head{{display:flex;align-items:center;justify-content:space-between;gap:10px;margin-bottom:8px}}
.summary{{margin:6px 0}} .muted{{color:var(--mut);font-size:13px}} .small{{font-size:12px}}
.mag{{color:var(--mag)}} .blue{{color:#2563eb}} .red{{color:#dc2626}}
.judge{{margin:8px 0;background:#f8fafc;border:1px dashed var(--line);border-radius:8px;padding:8px 10px;font-size:13px}}
.pill{{display:inline-block;padding:2px 9px;border-radius:999px;font-size:12px;font-weight:600}}
.pill.ok{{background:#dcfce7;color:#166534}} .pill.warn{{background:#fef3c7;color:#92400e}}
.grid4{{display:grid;grid-template-columns:1fr 1fr;gap:10px;margin-top:10px}}
figure{{margin:0;background:#fff;border:1px solid var(--line);border-radius:10px;padding:8px;overflow:hidden}}
figure img{{width:100%;height:auto;display:block;border-radius:6px;background:#f8fafc}}
figcaption{{font-size:12px;color:var(--mut);margin-bottom:6px;font-weight:600}}
table{{width:100%;border-collapse:collapse;background:#fff;border:1px solid var(--line);border-radius:10px;overflow:hidden}}
th,td{{padding:8px 10px;border-bottom:1px solid var(--line);text-align:left;font-size:13px}} th{{background:#f8fafc}}
@media(max-width:900px){{.grid4{{grid-template-columns:1fr}}}}
</style></head><body><div class="wrap">
<h1>不扩框会缺失内容的 Bad Case（基于 A1-64 已有记录只读分析）</h1>
<p class="sub">数据来源：A1-64 test_new20 的 <code>group_think/predictions.json</code>、<code>candidates/t*/blocks.json</code>、原图与 <code>reference_source.json</code>；没有重新调用 OCR/VLM，也没有重新跑流程。Task 编号统一换算为 raw_data 编号（test_new20 Task k → raw Task k+79）。</p>

<div class="note good"><b>结论：会缺内容，而且缺的往往是分值关键部分。</b> 按原代码重建每组题的「不扩框 bbox = 归属块并集 + PAD」与「扩框 bbox = 再外扩 EX=max(10,round(0.45·font)), EY=max(14,round(1.5·font))」，在 20 个 Task / 424 题中扫描到 8 题存在“扩框才覆盖到的参考墨迹”。下面列出扩框后基本补齐的 4 个代表案例：缺的内容分别是不等式第一行、图形序号、分数分子顶部、右侧答题括号。</div>

<div class="card"><table><thead><tr><th>案例（raw_data）</th><th>不扩框漏墨</th><th>扩框后漏墨</th><th>扩框救回</th><th>缺失内容</th><th>扩框后状态</th></tr></thead><tbody>
{''.join(f"<tr><td><a href='#case-{MAPPING[str(ti)]['raw_task']}-{num}'>Task{MAPPING[str(ti)]['raw_task']}-Q{num}</a></td><td>{row['unexp_miss']}px</td><td>{row['exp_miss']}px</td><td><b>{row['resc_total']}px</b></td><td>{html.escape(desc.get((ti,num),('',''))[0])}</td><td>{'strict flag / judge pass' if flag_by.get((ti,num,occ)) else 'strict 通过'}</td></tr>" for ti,num,occ,row in selected)}
</tbody></table></div>

{''.join(cards)}

<p class="small" style="margin-top:18px">说明：品红像素 = 参考框内有墨迹、但不扩框 bbox 未覆盖、扩框 bbox 已覆盖的像素（即扩框救回内容）；青蓝像素 = 扩框后仍未覆盖的少量参考墨迹。缺失像素统计使用原页灰度 &lt;170 的墨迹口径；bbox 由已落盘分组结果与 blocks 按原 A1-64 规则重建，仅用于只读归因，不代表重新推理。</p>
</div></body></html>"""
    (OUT / "index_single.html").write_text(html_doc, encoding="utf8")
    (OUT / "index.html").write_text(html_doc, encoding="utf8")
    print("written", OUT / "index_single.html", len(html_doc))


if __name__ == "__main__":
    main()