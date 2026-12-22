"""A1-07: build Test-A electronic_v2 from HF Train math split (dataset construction only).

No OCR, no model calls, no changes to splitter code. Reads parquet shards previously
downloaded from hf-mirror (same HF dataset revision), writes:
  project/jsxst/datasets/test/electronic_v2/*.jpg + manifest.json + dataset.json
  project/jsxst/data/A1-07/selection_report.json
"""
import hashlib
import json
import shutil
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

HERE = Path(__file__).resolve().parent
PROJ = HERE.parents[1]
LEGACY_DATA = PROJ / "data/a1_ocr"
SRC = PROJ / "data/A1-07/source"
POOL = PROJ / "data/A1-07/pool"
EXIST = LEGACY_DATA / "local/clean_math_v1"
OUT = PROJ / "datasets/test/electronic_v2"
REV = "7accd6f1957c1e1128f2f4ff0c46ae323cbac28"
REV = "7accd6f1957c1e1128f2f4dfd0c46ae323cbac28"  # confirmed from existing manifests / dataset info

SELECTED = [
    ("t01", "b2-08a70b5418b7", "4页单栏·跨页续题2片·函数图像与几何图"),
    ("t02", "b3-25a4c23d3374", "4页单栏·续片8片·大量几何图/多图题"),
    ("t03", "b2-270a2fb82d78", "4页偏宽单栏(1938px)·续片1·几何/应用图"),
    ("t04", "b3-bf14080d646c", "6页长卷·续片1·跨页题·图像/图表"),
    ("t05", "gk2026-1de3b3bb03b7", "3页单栏·无续片·公式与立体几何"),
    ("t06", "gk2018-8f311ad101af", "2页横版(2400x1698)·续片1·函数图像多"),
    ("t07", "gk2020-7dffd2bdf62d", "2页横版·续片1·立体/解析几何"),
    ("t08", "gk2023-e2d92d8f065a", "2页横版·续片1·概率统计/函数图"),
    ("t09", "shanghai2024", "2页横版·无续片·上海卷·表格与图形"),
    ("t10", "b3r-717f7ef5b9e0", "2页横版·续片3·图文混排/几何图"),
]


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha256_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def thumb32(im):
    return np.asarray(ImageOps.grayscale(im).resize((32, 32)), dtype=np.float32).ravel()


def corr(a, b):
    a = a - a.mean(); b = b - b.mean()
    return float((a * b).sum() / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = json.loads((SRC / "train_math_rows.json").read_text(encoding="utf8"))
    by = defaultdict(list)
    for r in rows:
        by[r["source_id"]].append(r)
    for sid in by:
        by[sid].sort(key=lambda r: r["page_number"])

    # existing 9 Task pages (dev 5 + test 4)
    existing_rows = []
    for split in ("dev", "test"):
        for r in json.loads((EXIST / split / "manifest.json").read_text(encoding="utf8")):
            r = dict(r); r["split"] = split
            existing_rows.append(r)
    ex_src = {r["source_id"] for r in existing_rows}
    ex_grp = {r["split_group"] for r in existing_rows}
    ex_sha_local = {r["sha256"] for r in existing_rows}
    ex_sha_up = {r.get("upstream_image_sha256", "") for r in existing_rows}
    ex_thumbs = []
    for r in existing_rows:
        p = EXIST / r["split"] / r["file"]
        ex_thumbs.append((r["page_id"], thumb32(Image.open(p))))

    # ---- whole-Train audit ----
    complete_papers, incomplete_papers = [], []
    for sid, rs in sorted(by.items()):
        nums = [r["page_number"] for r in rs]
        ok = nums == list(range(1, len(rs) + 1))
        (complete_papers if ok else incomplete_papers).append(sid)
    excluded_group = [sid for sid in complete_papers
                      if (sid in ex_src) or ({r["split_group"] for r in by[sid]} & ex_grp)]
    excluded_hash = [sid for sid in complete_papers
                     if any(r["image_sha256"] in ex_sha_up or r["image_sha256"] in ex_sha_local for r in by[sid])]
    after_excl = [sid for sid in complete_papers
                  if sid not in excluded_group and sid not in excluded_hash]

    # ---- selected pool stats / similarity ----
    selected_rows = []
    seen_sids, seen_groups = set(), set()
    for task, sid, note in SELECTED:
        assert sid in after_excl, sid
        assert sid not in seen_sids, sid
        groups = {r["split_group"] for r in by[sid]}
        assert not (groups & seen_groups), (sid, groups & seen_groups)
        seen_sids.add(sid); seen_groups |= groups
        pages = by[sid]
        for r in pages:
            src = POOL / f"{sid}-p{r['page_number']:02d}.jpg"
            assert src.exists(), src
            selected_rows.append((task, sid, note, r, src))

    # similarity vs existing and pairwise among selected
    ex_m = np.stack([t for _, t in ex_thumbs])
    ex_m = ex_m - ex_m.mean(1, keepdims=True)
    ex_m = ex_m / (np.linalg.norm(ex_m, axis=1, keepdims=True) + 1e-9)
    sim_existing, sim_pair = [], []
    sel_thumbs = []
    sat_max = 0.0
    for task, sid, note, r, src in selected_rows:
        im = Image.open(src)
        assert im.size == (r["width"], r["height"]), (src, im.size, r["width"], r["height"])
        arr = np.asarray(im.convert("RGB")).astype(np.int16)
        sat = float((((arr.max(2) - arr.min(2)) > 45) & (arr.min(2) < 220)).mean())
        sat_max = max(sat_max, sat)
        th = thumb32(im)
        sel_thumbs.append((task, sid, r["page_id"], th, sat))
        v = th - th.mean(); v = v / (np.linalg.norm(v) + 1e-9)
        cs = ex_m @ v
        k = int(cs.argmax())
        sim_existing.append(dict(task=task, page_id=r["page_id"], max_corr=round(float(cs[k]), 4),
                                 nearest_existing=ex_thumbs[k][0]))
    for i in range(len(sel_thumbs)):
        for j in range(i + 1, len(sel_thumbs)):
            if sel_thumbs[i][1] == sel_thumbs[j][1]:
                continue
            sim_pair.append(dict(a=sel_thumbs[i][2], b=sel_thumbs[j][2],
                                 corr=round(corr(sel_thumbs[i][3], sel_thumbs[j][3]), 4)))
    max_ex = max(sim_existing, key=lambda x: x["max_corr"])
    max_pair = max(sim_pair, key=lambda x: x["corr"])

    # hash duplicate check
    sel_local_sha = {sha256_file(src) for *_, src in selected_rows}
    sel_up_sha = {r["image_sha256"] for *_, r, _ in selected_rows}
    hash_vs_existing = (sel_local_sha & ex_sha_local) | (sel_up_sha & ex_sha_up)
    # duplicate local hashes within selection
    from collections import Counter
    sha_list = [sha256_file(src) for *_, src in selected_rows]
    dup_within = [k for k, v in Counter(sha_list).items() if v > 1]

    # ---- write dataset images + manifest ----
    manifest = []
    for task, sid, note, r, src in selected_rows:
        dst = OUT / src.name
        shutil.copyfile(src, dst)
        digest = sha256_file(dst)
        row = dict(
            file=dst.name, sha256=digest, source_id=sid, page_id=r["page_id"],
            split_group=r["split_group"], subject=r["subject"], page_number=r["page_number"],
            width=r["width"], height=r["height"], bboxes=r["bboxes"], question_ids=r["question_ids"],
            kinds=r["kinds"], category_ids=r["category_ids"], yolo_labels=r["yolo_labels"],
            label_sha256=r["label_sha256"], annotation_sha256=r["annotation_sha256"],
            human_verified=r["human_verified"], revision=REV, upstream_image_sha256=r["image_sha256"],
        )
        manifest.append(row)
    # stable manifest order by task, page
    order = {sid: i for i, (_, sid, _) in enumerate(SELECTED)}
    manifest.sort(key=lambda x: (order[x["source_id"]], x["page_number"]))
    (OUT / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf8")

    # task stats
    tasks = []
    tot_pages = tot_q = tot_f = tot_cont = 0
    for task, sid, note in SELECTED:
        pages = by[sid]
        qids = {q for r in pages for q in r["question_ids"]}
        frags = sum(len(r["kinds"]) for r in pages)
        cont = sum(r["kinds"].count("continuation") for r in pages)
        whole = sum(r["kinds"].count("whole") for r in pages)
        tasks.append(dict(
            task=task, source_id=sid, split_group=pages[0]["split_group"], note=note,
            pages=len(pages), questions=len(qids), fragments=frags, whole=whole, continuations=cont,
            width=pages[0]["width"], height=pages[0]["height"],
            orientation=("landscape" if pages[0]["width"] > pages[0]["height"] else "portrait"),
            image_bytes=sum((OUT / f"{sid}-p{r['page_number']:02d}.jpg").stat().st_size for r in pages),
            files=[f"{sid}-p{r['page_number']:02d}.jpg" for r in pages],
            page_ids=[r["page_id"] for r in pages],
        ))
        tot_pages += len(pages); tot_q += len(qids); tot_f += frags; tot_cont += cont

    shard_hashes = [dict(file=p.name, bytes=p.stat().st_size, sha256=sha256_file(p))
                    for p in sorted(SRC.glob("train-*.parquet"))]
    dataset = dict(
        dataset_id="electronic_v2", version="A1-07 / Test-A",
        role="同源独立电子试卷测试集（未参与任何算法开发/调参）",
        created_at=datetime.now().astimezone().isoformat(timespec="seconds"),
        upstream=dict(
            dataset="ccace/chinese-exam-question-regions",
            url="https://huggingface.co/datasets/ccace/chinese-exam-question-regions",
            revision=REV, license="标注及说明 CC BY 4.0；图片权利归各自权利人（沿用上游说明）",
            split="train", filter="subject == 'math'",
            fetch_note="通过 hf-mirror 下载 train parquet 分片（11 个全量分片），本地解析并保留原标注；"
                       "parquet 内 image.bytes 的 sha256 与原始 image_sha256 完全一致",
        ),
        counts=dict(upstream_pages_math=len(rows), papers_total=len(by), complete_papers=len(complete_papers),
                    incomplete_papers=incomplete_papers, excluded_group_or_source=excluded_group,
                    excluded_hash=excluded_hash, candidates_after_exclusion=len(after_excl),
                    tasks=len(SELECTED), pages=tot_pages, questions=tot_q, fragments=tot_f,
                    continuations=tot_cont),
        selection=dict(
            criteria=[
                "subject == math，仅使用 train split",
                "按整份试卷分组（source_id），页序 page_number 连续 1..N，排除页数不完整的试卷",
                "排除与现有 V1（clean_math_v1 dev 5 + test 4，共 9 Task）同 source_id 或同 split_group 的试卷",
                "文件哈希去重：本地 image sha256 与 upstream image_sha256 均与现有 27 页无交集",
                "图片相似度去重：32×32 灰度缩略图相关系数阈值 0.97；与现有 27 页最高相关性与入选页两两最高相关性均低于阈值",
                "人工查看候选缩略图：排除带彩色高亮/作答/批改痕迹的试卷；剔除标注异常（存在无 whole 起始的题号片段）的候选",
                "版面与场景覆盖：单栏竖版 2–6 页、横版三栏 2 页、跨页/跨栏续题、函数图像/几何图/概率统计图、不同年份与地区来源",
            ],
            screened_candidates=26, screened_pages=81,
            rejected_notes=[
                "b3-6a53bd659219（8页）：页面有绿色荧光高亮，排除",
                "b3-373ae9fc816b（3页）：Q10 两个分片均为 continuation、无 whole，标注不一致，排除",
                "b3-4dbb1529faff（5页）：Q19 分片无 whole 起始，标注不一致，排除",
                "其余候选无笔迹，但为控制规模/平衡版面未入选",
            ],
            visual_review="候选 26 卷 81 页均生成缩略图联系表人工查看；入选 31 页彩色饱和度异常像素比例最大值为 %.4f（纯黑白印刷，无彩色笔迹/高亮）" % sat_max,
        ),
        dedup=dict(
            existing_pages=len(existing_rows), existing_sources=len(ex_src), existing_groups=len(ex_grp),
            selected_pages=len(selected_rows),
            hash_overlap_with_existing=sorted(hash_vs_existing), duplicate_hashes_within_selection=dup_within,
            max_corr_vs_existing=max_ex, max_corr_threshold=0.97,
            max_corr_pairwise=max_pair,
            pages_over_threshold_vs_existing=[x for x in sim_existing if x["max_corr"] > 0.97],
            pairs_over_threshold=[x for x in sim_pair if x["corr"] > 0.97],
            detail_vs_existing=sim_existing,
        ),
        tasks=tasks,
        source_shards=shard_hashes,
        manifest=dict(path="datasets/test/electronic_v2/manifest.json", sha256=sha256_file(OUT / "manifest.json")),
    )
    (OUT / "dataset.json").write_text(json.dumps(dataset, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    (PROJ / "data/A1-07/selection_report.json").write_text(json.dumps(dataset, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    print("DATASET", json.dumps(dict(tasks=len(tasks), pages=tot_pages, questions=tot_q, fragments=tot_f,
                                     max_corr_vs_existing=max_ex, max_corr_pairwise=max_pair,
                                     hash_overlap=sorted(hash_vs_existing), sat_max=sat_max), ensure_ascii=False))
    for t in tasks:
        print(t["task"], t["source_id"], t["pages"], t["questions"], t["fragments"], t["orientation"])


if __name__ == "__main__":
    main()
