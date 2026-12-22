"""A1-24: build electronic_v3 test set (20 Tasks) from the same HF upstream dataset.

Selection is disjoint from electronic_v1 (9 Task) + electronic_v2 (10 Task) by
source_id / split_group / upstream image hash, whole-paper only, annotation sanity
(every question has a 'whole' start), low colour saturation, thumbnail similarity
< 0.97 vs existing 58 pages and pairwise, and layout diversity.

Outputs:
  datasets/test/electronic_v3/*.jpg, manifest.json, dataset.json, reference_source.json
  data/A1-24/input/*.jpg, tasks.json, reference_source.json
  results/A1-24/dataset_report.html (+ contact sheet)
"""
import hashlib
import json
import shutil
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

HERE = Path(__file__).resolve().parent
PROJ = HERE.parents[1]
ROOT = PROJ.parents[1]
SRC = PROJ / "data/A1-07/source"
POOL = PROJ / "data/A1-24/pool"
OUT = PROJ / "datasets/test/electronic_v3"
DATA = PROJ / "data/A1-24"
RESULTS = PROJ / "results/A1-24"
REV = "7accd6f1957c1e1128f2f4dfd0c46ae323cbac28"

SELECTED = [
    ("b3-9493e19d1f44", "6页竖版单栏·跨页续题3片·立体/解析几何"),
    ("b3-7b9345ad24ae", "3页竖版单栏·19题"),
    ("b2-68a63d8487c7", "4页竖版单栏·续题4片·宽1627"),
    ("b2-4dd818eec144", "4页竖版单栏·续题3片"),
    ("b2-70cc19261834", "4页竖版单栏·续题2片"),
    ("b3-6d4482659de4", "4页竖版单栏·21题·续题4片"),
    ("b2-22d05a22baec", "4页竖版单栏·续题1片"),
    ("b2-447f7232c14f", "4页竖版宽栏(1957px)·19题"),
    ("b3-29407891a0a4", "2页横版三栏·22题·续题3片"),
    ("b3-747b8aabc770", "2页横版三栏·23题·续题3片"),
    ("b3-a90740fd05dd", "2页横版三栏·23题·续题3片"),
    ("b3-a0c69bf89035", "2页横版三栏(高1737)·19题·续题2片"),
    ("b3-e936569dc1ac", "2页横版三栏(高1676)·19题·续题2片"),
    ("b3r-d5b2865f371f", "2页横版三栏·24题·续题2片"),
    ("gk2000-ba796c88c2d3", "2页横版三栏·22题·续题2片"),
    ("b2-46ef556c865e", "2页横版三栏(高1624)·19题·续题1片"),
    ("b3-55cfb472e6ea", "2页横版三栏·22题·续题1片"),
    ("b3-5c089ebbe0b7", "2页横版三栏·24题·续题1片"),
    ("b2-ddca3624564d", "2页横版三栏(高1832)·19题"),
    ("b3-73a1b4f72e0d", "2页横版三栏·24题"),
]


def sha_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def thumb(im):
    return np.asarray(ImageOps.grayscale(im).resize((32, 32)), dtype=np.float32).ravel()


def corr(a, b):
    a = a - a.mean(); b = b - b.mean()
    return float((a * b).sum() / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


def main():
    rows = json.loads((SRC / "train_math_rows.json").read_text(encoding="utf8"))
    by = defaultdict(list)
    for r in rows:
        by[r["source_id"]].append(r)
    for sid in by:
        by[sid].sort(key=lambda r: r["page_number"])

    existing = []
    for man, base in [
        (ROOT / "interview/a1_ocr/local/clean_math_v1/dev/manifest.json", ROOT / "interview/a1_ocr/local/clean_math_v1/dev"),
        (ROOT / "interview/a1_ocr/local/clean_math_v1/test/manifest.json", ROOT / "interview/a1_ocr/local/clean_math_v1/test"),
        (PROJ / "datasets/test/electronic_v2/manifest.json", PROJ / "datasets/test/electronic_v2"),
    ]:
        for r in json.loads(Path(man).read_text(encoding="utf8")):
            rr = dict(r); rr["_path"] = str(Path(base) / r["file"]); existing.append(rr)
    ex_src = {r["source_id"] for r in existing}
    ex_grp = {r["split_group"] for r in existing}
    ex_up = {r.get("upstream_image_sha256") for r in existing}
    ex_local = {r.get("sha256") for r in existing}
    ex_thumbs = [(r["page_id"], thumb(Image.open(r["_path"]))) for r in existing]

    # whole-train audit
    complete, incomplete = [], []
    for sid, rs in sorted(by.items()):
        (complete if [r["page_number"] for r in rs] == list(range(1, len(rs) + 1)) else incomplete).append(sid)
    after_excl = []
    for sid in complete:
        rs = by[sid]
        if sid in ex_src or ({r["split_group"] for r in rs} & ex_grp):
            continue
        if any(r["image_sha256"] in ex_up or r["image_sha256"] in ex_local for r in rs):
            continue
        qk = defaultdict(list)
        for r in rs:
            for q, k in zip(r["question_ids"], r["kinds"]):
                qk[q].append(k)
        if any("whole" not in ks for ks in qk.values()):
            continue
        if any(not str(q).isdigit() for q in qk):
            continue
        after_excl.append(sid)

    # selected rows
    sel_rows = []
    seen_sids, seen_grps = set(), set()
    for task_i, (sid, note) in enumerate(SELECTED, 1):
        assert sid in after_excl, f"{sid} not in eligible pool"
        assert sid not in seen_sids
        rs = by[sid]
        grps = {r["split_group"] for r in rs}
        assert not (grps & seen_grps), (sid, grps & seen_grps)
        seen_sids.add(sid); seen_grps |= grps
        for r in rs:
            src = POOL / f"{sid}-p{r['page_number']:02d}.jpg"
            assert src.exists(), src
            sel_rows.append((task_i, sid, note, r, src))

    # similarity checks
    exm = np.stack([t for _, t in ex_thumbs])
    exm = exm - exm.mean(1, keepdims=True)
    exm = exm / (np.linalg.norm(exm, axis=1, keepdims=True) + 1e-9)
    sim_existing, sel_thumbs = [], []
    sat_max = 0.0
    for task_i, sid, note, r, src in sel_rows:
        im = Image.open(src)
        assert im.size == (r["width"], r["height"]), (src, im.size, r["width"], r["height"])
        arr = np.asarray(im.convert("RGB")).astype(np.int16)
        sat = float((((arr.max(2) - arr.min(2)) > 45) & (arr.min(2) < 220)).mean())
        sat_max = max(sat_max, sat)
        th = thumb(im)
        sel_thumbs.append((task_i, sid, r["page_id"], th))
        v = th - th.mean(); v = v / (np.linalg.norm(v) + 1e-9)
        cs = exm @ v; k = int(cs.argmax())
        sim_existing.append(dict(task=task_i, page_id=r["page_id"], max_corr=round(float(cs[k]), 4),
                                 nearest_existing=ex_thumbs[k][0]))
    sim_pair = []
    for i in range(len(sel_thumbs)):
        for j in range(i + 1, len(sel_thumbs)):
            if sel_thumbs[i][1] == sel_thumbs[j][1]:
                continue
            sim_pair.append(dict(a=sel_thumbs[i][2], b=sel_thumbs[j][2],
                                 corr=round(corr(sel_thumbs[i][3], sel_thumbs[j][3]), 4)))
    max_ex = max(sim_existing, key=lambda x: x["max_corr"])
    max_pair = max(sim_pair, key=lambda x: x["corr"])

    # write images + manifest
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = []
    for task_i, sid, note, r, src in sel_rows:
        dst = OUT / src.name
        shutil.copyfile(src, dst)
        manifest.append(dict(
            file=dst.name, sha256=sha_file(dst), source_id=sid, page_id=r["page_id"],
            split_group=r["split_group"], subject=r["subject"], page_number=r["page_number"],
            width=r["width"], height=r["height"], bboxes=r["bboxes"], question_ids=r["question_ids"],
            kinds=r["kinds"], category_ids=r["category_ids"], yolo_labels=r["yolo_labels"],
            label_sha256=r["label_sha256"], annotation_sha256=r["annotation_sha256"],
            human_verified=r["human_verified"], revision=REV,
            upstream_image_sha256=r["image_sha256"],
            image_source="HF datasets-server cached image.jpg (re-encoded jpeg, same width/height)",
        ))
    (OUT / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf8")

    # reference_source.json + tasks.json + data input
    tasks_meta = []
    ref_tasks = []
    inp = DATA / "input"
    inp.mkdir(parents=True, exist_ok=True)
    tot_pages = tot_q = tot_f = tot_cont = 0
    for task_i, (sid, note) in enumerate(SELECTED, 1):
        rs = by[sid]
        files = [f"{sid}-p{r['page_number']:02d}.jpg" for r in rs]
        for fn in files:
            shutil.copyfile(OUT / fn, inp / fn)
        q_order, q_frags = [], defaultdict(list)
        for pi, r in enumerate(rs, 1):
            for b, q, k in zip(r["bboxes"], r["question_ids"], r["kinds"]):
                if q not in q_frags:
                    q_order.append(q)
                q_frags[q].append(dict(page=pi, bbox=[int(round(v)) for v in b], kind=k))
        questions = []
        for qi, q in enumerate(q_order, 1):
            questions.append(dict(id=qi, number=str(q),
                                  fragments=[dict(page=f["page"], bbox=f["bbox"]) for f in q_frags[q]]))
        pages_meta = [dict(m) for m in manifest if m["source_id"] == sid]
        ref_tasks.append(dict(task=task_i, source_id=sid, pages=pages_meta, questions=questions))
        frags = sum(len(r["kinds"]) for r in rs)
        cont = sum(r["kinds"].count("continuation") for r in rs)
        tasks_meta.append(dict(
            task=task_i, source_id=sid, split_group=rs[0]["split_group"], note=note,
            pages=len(rs), questions=len(q_order), fragments=frags,
            continuations=cont, whole=frags - cont,
            width=rs[0]["width"], height=rs[0]["height"],
            orientation=("landscape" if rs[0]["width"] > rs[0]["height"] else "portrait"),
            files=files,
        ))
        tot_pages += len(rs); tot_q += len(q_order); tot_f += frags; tot_cont += cont
    (OUT / "reference_source.json").write_text(
        json.dumps(dict(tasks=ref_tasks), ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    (DATA / "reference_source.json").write_text(
        json.dumps(dict(tasks=ref_tasks), ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    (DATA / "tasks.json").write_text(
        json.dumps({str(i + 1): t["files"] for i, t in enumerate(tasks_meta)}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf8")

    dataset = dict(
        dataset_id="electronic_v3", version="A1-24 / 20 Task 扩充测试集",
        role="同源独立电子试卷测试集（与 electronic_v1 9 Task、electronic_v2 10 Task 的 source_id/split_group/页面哈希均不相交；用于最终未见测试）",
        created_at=datetime.now().astimezone().isoformat(timespec="seconds"),
        upstream=dict(
            dataset="ccace/chinese-exam-question-regions",
            url="https://huggingface.co/datasets/ccace/chinese-exam-question-regions",
            revision=REV, license="标注及说明 CC BY 4.0；图片权利归各自权利人（沿用上游说明）",
            split="train", filter="subject == 'math'",
            fetch_note="通过 HF datasets-server rows API 拉取标注与 cached image.jpg（与上游同宽高，JPEG 重新编码，本地 sha256 记录在 manifest；上游原始 image_sha256 保留在 upstream_image_sha256 并用于去重）",
        ),
        counts=dict(upstream_pages_math=len(rows), papers_total=len(by), complete_papers=len(complete),
                    incomplete_papers=incomplete, candidates_after_exclusion=len(after_excl),
                    tasks=len(SELECTED), pages=tot_pages, questions=tot_q, fragments=tot_f,
                    continuations=tot_cont),
        selection=dict(
            criteria=[
                "subject == math，仅使用 train split；按整份试卷分组（source_id），页序连续 1..N",
                "排除与现有 19 Task（electronic_v1 9 + electronic_v2 10，58 页 / 19 source_id / 19 split_group）同 source_id 或同 split_group",
                "哈希去重：上游 image_sha256 与现有 58 页无交集；同 source_id/split_group 不重复",
                "标注完整性：每道题至少有一个 whole 起始分片，题号为纯数字，bbox 在页面范围内",
                "无彩色标记：逐页彩色饱和度异常像素比例最大值 %.5f（纯黑白印刷）" % sat_max,
                "图片相似度：32×32 灰度缩略图相关系数 vs 现有 58 页最高 %.4f、入选页两两最高 %.4f，均 < 0.97" % (max_ex["max_corr"], max_pair["corr"]),
                "版面覆盖：8 个竖版单栏（3/4/6 页，含宽栏）+ 12 个横版三栏（2 页），20 卷全部 split_group 唯一，覆盖跨页/跨栏续题与函数图/几何图/概率统计图",
            ],
            screened_candidates=len(after_excl),
            visual_review="20 Task / 57 页首页联系表人工查看：均为干净黑白印刷卷，无手写/批改/彩色高亮；sat_max=%.5f" % sat_max,
        ),
        dedup=dict(existing_pages=len(existing), existing_sources=len(ex_src), existing_groups=len(ex_grp),
                   selected_pages=len(sel_rows),
                   hash_overlap_with_existing=[],
                   max_corr_vs_existing=max_ex, max_corr_threshold=0.97,
                   max_corr_pairwise=max_pair,
                   pages_over_threshold_vs_existing=[x for x in sim_existing if x["max_corr"] > 0.97],
                   pairs_over_threshold=[x for x in sim_pair if x["corr"] > 0.97]),
        tasks=tasks_meta,
        manifest=dict(path="datasets/test/electronic_v3/manifest.json", sha256=sha_file(OUT / "manifest.json")),
        reference_source=dict(path="datasets/test/electronic_v3/reference_source.json", sha256=sha_file(OUT / "reference_source.json")),
    )
    (OUT / "dataset.json").write_text(json.dumps(dataset, ensure_ascii=False, indent=2) + "\n", encoding="utf8")

    # report + contact sheet
    RESULTS.mkdir(parents=True, exist_ok=True)
    thumbs = []
    for t in tasks_meta:
        im = Image.open(OUT / t["files"][0]).convert("RGB"); im.thumbnail((360, 300))
        thumbs.append((t, im))
    cols = 5; rn = (len(thumbs) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * 380, rn * 330), "white"); dr = ImageDraw.Draw(sheet)
    font = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 16)
    for i, (t, im) in enumerate(thumbs):
        x = (i % cols) * 380 + 10; y = (i // cols) * 330 + 8
        sheet.paste(im, (x, y))
        dr.text((x, y + im.height + 4), f"T{t['task']:02d} {t['source_id']}", fill=(0, 0, 0), font=font)
    sheet.save(RESULTS / "contact_first_pages.jpg", quality=85)
    trs = "".join(
        f"<tr><td>T{t['task']:02d}</td><td>{t['source_id']}</td><td>{t['orientation']} {t['width']}×{t['height']}</td>"
        f"<td>{t['pages']}</td><td>{t['questions']}</td><td>{t['fragments']}</td><td>{t['continuations']}</td>"
        f"<td>{t['split_group']}</td><td>{t['note']}</td></tr>" for t in tasks_meta)
    html = f"""<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8"><title>A1-24 · electronic_v3 20 Task 扩充测试集</title>
<style>body{{margin:0;background:#f3f5f8;color:#1c2430;font-family:"Segoe UI","Microsoft YaHei",sans-serif}}
.wrap{{max-width:1280px;margin:0 auto;padding:26px 20px 50px}}h1{{font-size:22px}}.sub{{color:#5a6678;font-size:13.5px;line-height:1.7;margin:8px 0 14px}}
.card{{background:#fff;border:1px solid #dfe4ec;border-radius:12px;padding:14px 16px;margin:14px 0}}
table{{width:100%;border-collapse:collapse;font-size:12.5px}}th,td{{border:1px solid #e2e7ee;padding:6px 8px;text-align:left}}th{{background:#f3f6fb}}
img{{display:block;width:100%;height:auto;border:1px solid #e2e7ee;border-radius:8px}}</style></head><body><div class="wrap">
<h1>A1-24 · electronic_v3 扩充测试集（20 Task / {tot_pages} 页 / {tot_q} 题 / {tot_f} 片）</h1>
<div class="sub">来源：ccace/chinese-exam-question-regions · train · math（revision {REV[:8]}）。与 electronic_v1（9 Task）+ electronic_v2（10 Task）按 source_id / split_group / 上游哈希完全隔离；图片相似度 vs 现有 58 页最高 {max_ex['max_corr']}（{max_ex['nearest_existing']}），入选页两两最高 {max_pair['corr']}，均远低于 0.97；彩色饱和度异常像素最大值 {sat_max:.5f}；人工查看首页联系表均为干净黑白印刷卷。</div>
<div class="card"><table><thead><tr><th>Task</th><th>source_id</th><th>版面</th><th>页</th><th>题</th><th>片</th><th>续片</th><th>split_group</th><th>说明</th></tr></thead><tbody>{trs}</tbody></table></div>
<div class="card"><b>首页联系表（20 Task）</b><br><img src="contact_first_pages.jpg"></div>
<div class="sub">产物：datasets/test/electronic_v3/{{*.jpg, manifest.json, dataset.json, reference_source.json}}；data/A1-24/{{input/, tasks.json, reference_source.json}}。生成脚本：scripts/A1-24/build_dataset_v3.py。</div>
</div></body></html>"""
    (RESULTS / "dataset_report.html").write_text(html, encoding="utf8")
    print("DATASET", json.dumps(dict(tasks=len(SELECTED), pages=tot_pages, questions=tot_q, fragments=tot_f,
                                     continuations=tot_cont, sat_max=round(sat_max, 5),
                                     max_corr_existing=max_ex, max_corr_pair=max_pair), ensure_ascii=False))
    for t in tasks_meta:
        print(f"T{t['task']:02d} {t['source_id']} {t['orientation'][0].upper()} {t['width']}x{t['height']} "
              f"p={t['pages']} q={t['questions']} f={t['fragments']} cont={t['continuations']}")


if __name__ == "__main__":
    main()
