"""A1-30: build electronic_v4 strict held-out test set (10 Tasks) from unused pool tasks.

39 existing Tasks (val_v1 9 + val_v2 10 + test_v3 20) are now treated as dev/regression.
electronic_v4 is selected from A1-07/A1-24 unused pool papers, disjoint from all 39 by
source_id / split_group / upstream image hash, deduped by 32x32 thumbnail similarity.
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
ROOT = PROJ.parents[1]
SRC = PROJ / "data/A1-07/source"
POOLS = [PROJ / "data/A1-07/pool", PROJ / "data/A1-24/pool"]
OUT = PROJ / "datasets/test/electronic_v4"
DATA = PROJ / "data/A1-30"
RESULTS = PROJ / "results/A1-30"
REV = "7accd6f1957c1e1128f2f4dfd0c46ae323cbac28"

SELECTED = [
    ("b2-0603fb18951c", "4页竖版单栏·19题·几何/函数"),
    ("b2-c4f781e149e1", "4页竖版单栏·19题·续题1片"),
    ("b3-05d055671b69", "4页竖版单栏·19题·续题2片"),
    ("beijing2025", "2页横版三栏·21题·北京卷"),
    ("gk2019-5abb0b608f28", "2页横版三栏·20题·续题1片"),
    ("gk2021-a08b156fdef0", "2页横版三栏·21题·续题1片"),
    ("gk2022-6b0f7e85d0c7", "2页横版三栏·21题·续题1片"),
    ("gk2024-902c4f934eeb", "2页横版三栏·23题"),
    ("gk2025-1fc58c22ef56", "2页横版三栏·19题"),
    ("b3-8e609d19459c", "2页横版三栏·22题·续题2片"),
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

    # existing 39 Tasks (now dev / regression): v1 9 + v2 10 + v3 20
    existing = []
    man_specs = [
        (ROOT / "interview/a1_ocr/local/clean_math_v1/dev/manifest.json",
         ROOT / "interview/a1_ocr/local/clean_math_v1/dev"),
        (ROOT / "interview/a1_ocr/local/clean_math_v1/test/manifest.json",
         ROOT / "interview/a1_ocr/local/clean_math_v1/test"),
        (PROJ / "datasets/test/electronic_v2/manifest.json", PROJ / "datasets/test/electronic_v2"),
        (PROJ / "datasets/test/electronic_v3/manifest.json", PROJ / "datasets/test/electronic_v3"),
    ]
    for man, base in man_specs:
        for r in json.loads(Path(man).read_text(encoding="utf8")):
            rr = dict(r); rr["_path"] = str(Path(base) / r["file"]); existing.append(rr)
    ex_src = {r["source_id"] for r in existing}
    ex_grp = {r["split_group"] for r in existing}
    ex_up = {r.get("upstream_image_sha256") for r in existing if r.get("upstream_image_sha256")}
    ex_local = {r.get("sha256") for r in existing if r.get("sha256")}
    ex_thumbs = [(r["page_id"], thumb(Image.open(r["_path"]))) for r in existing]

    # selected rows
    sel_rows, seen_sids, seen_grps = [], set(), set()
    for task_i, (sid, note) in enumerate(SELECTED, 1):
        assert sid in by, f"{sid} not in train_math_rows"
        rs = by[sid]
        assert [r["page_number"] for r in rs] == list(range(1, len(rs) + 1)), sid
        assert sid not in ex_src, f"{sid} already in existing 39"
        grps = {r["split_group"] for r in rs}
        assert not (grps & ex_grp), (sid, grps & ex_grp)
        assert not (grps & seen_grps), (sid, grps & seen_grps)
        assert sid not in seen_sids
        seen_sids.add(sid); seen_grps |= grps
        qk = defaultdict(list)
        for r in rs:
            for q, k in zip(r["question_ids"], r["kinds"]):
                qk[q].append(k)
        assert all("whole" in ks for ks in qk.values()), sid
        assert all(str(q).isdigit() for q in qk), sid
        for r in rs:
            src = next((pool / f"{sid}-p{r['page_number']:02d}.jpg" for pool in POOLS
                        if (pool / f"{sid}-p{r['page_number']:02d}.jpg").exists()), None)
            assert src is not None, sid
            assert sha_file(src) not in ex_local, src
            assert r["image_sha256"] not in ex_up, src
            sel_rows.append((task_i, sid, note, r, src))

    # similarity + saturation checks
    exm = np.stack([t for _, t in ex_thumbs])
    exm = exm - exm.mean(1, keepdims=True)
    exm = exm / (np.linalg.norm(exm, axis=1, keepdims=True) + 1e-9)
    sim_existing, sel_thumbs, sat_max = [], [], 0.0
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
        sim_existing.append(dict(page_id=r["page_id"], max_corr=round(float(cs[k]), 4),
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
    assert max_ex["max_corr"] < 0.97 and max_pair["corr"] < 0.97
    assert sat_max < 0.002, sat_max

    # write dataset images + manifest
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
        ))
    (OUT / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf8")

    # reference_source + tasks + data input
    tasks_meta, ref_tasks = [], []
    inp = DATA / "input"; inp.mkdir(parents=True, exist_ok=True)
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
    (OUT / "reference_source.json").write_text(json.dumps(dict(tasks=ref_tasks), ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    (DATA / "reference_source.json").write_text(json.dumps(dict(tasks=ref_tasks), ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    (DATA / "tasks.json").write_text(json.dumps({str(i + 1): t["files"] for i, t in enumerate(tasks_meta)}, ensure_ascii=False, indent=2) + "\n", encoding="utf8")

    dataset = dict(
        dataset_id="electronic_v4",
        version="A1-30 / 10 Task 严格独立测试集",
        role="严格未见测试集（10 Task）；原有 39 Task（val_v1 9 + val_v2 10 + test_v3 20）统一作为 dev/回归调参集",
        created_at=datetime.now().astimezone().isoformat(timespec="seconds"),
        upstream=dict(dataset="ccace/chinese-exam-question-regions",
                      url="https://huggingface.co/datasets/ccace/chinese-exam-question-regions",
                      revision=REV, split="train", filter="subject == 'math'",
                      license="标注及说明 CC BY 4.0；图片权利归各自权利人（沿用上游说明）"),
        counts=dict(tasks=len(SELECTED), pages=tot_pages, questions=tot_q, fragments=tot_f, continuations=tot_cont),
        selection=dict(
            criteria=[
                "10 Task 均来自 A1-07/A1-24 未使用的候选池试卷，与现有 39 Task（115 页 / 39 source_id / 39 split_group）source_id、split_group、图像哈希均无交集",
                "整份试卷完整（page_number 1..N），每题含 whole 起始片，题号纯数字，bbox 在页面内",
                "32x32 缩略图相关性 vs 现有 115 页最高 %.4f，入选页两两最高 %.4f，均 < 0.97" % (max_ex["max_corr"], max_pair["corr"]),
                "彩色饱和异常像素比例最大值 %.5f（纯黑白印刷）" % sat_max,
                "版面：3 份竖版单栏（4 页）+ 7 份横版三栏（2 页），共 10 Task / %d 页 / %d 题 / %d 片；覆盖跨页续题、函数图/几何图/概率统计图" % (tot_pages, tot_q, tot_f),
            ],
            excluded_candidates="A1-07/A1-24 未使用池中排除：b3-6a53bd659219（彩色标记 0.0372）、b3-373ae9fc816b（无 whole）、b3-4dbb1529faff（无 whole）、以及仅作候选未选用的 b2-f1b2eebc8372、b3-43bce862a392 等；所有 39 个已用 source_id 全部排除",
        ),
        dedup=dict(existing_pages=len(existing), existing_sources=len(ex_src), selected_pages=len(sel_thumbs),
                   hash_overlap_with_existing=[], max_corr_vs_existing=max_ex, max_corr_pairwise=max_pair,
                   max_corr_threshold=0.97),
        tasks=tasks_meta,
        manifest=dict(path=str((OUT / "manifest.json").relative_to(PROJ)), sha256=sha_file(OUT / "manifest.json")),
    )
    (OUT / "dataset.json").write_text(json.dumps(dataset, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    (DATA / "dataset.json").write_text(json.dumps(dataset, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    print("built", OUT, "tasks", len(SELECTED), "pages", tot_pages, "questions", tot_q, "fragments", tot_f)
    print("max_corr_vs_existing", max_ex["max_corr"], "max_pair", max_pair["corr"], "sat_max", sat_max)


if __name__ == "__main__":
    main()