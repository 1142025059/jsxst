"""A1-57: build electronic_v6 independent 10-Task test set from unused staged candidates.

Existing 59 Tasks (v1 9 + v2 10 + v3 20 + v4 10 + v5 10) are treated as validation;
these 10 Tasks are disjoint by source_id / split_group / image hash, layout-stratified
(5 portrait 4-page + 5 landscape 2-page), and checked for thumbnail similarity < 0.97.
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
STAGE = Path(r"C:\Users\Administrator\AppData\Local\DoubaoWork\User Data\Profile 3\.doubaowork\agent_mode\workspace\.sessions\38461121847731970\agents\m_0cwrmS9VgbA\candidates")
OUT = PROJ / "datasets/test/electronic_v6"
DATA = PROJ / "data/A1-57/base"
REV = "7accd6f1957c1e1128f2f4dfd0c46ae323cbac28"

SELECTED = [
    ("b2-118d6542db86", "4页竖版单栏"),
    ("b2-2c58013b152e", "4页竖版单栏"),
    ("b2-5c7772226d56", "4页竖版单栏"),
    ("gk2026-48b32fe2eb1f", "4页竖版单栏"),
    ("gk2026-c1a6c7f551d2", "4页竖版单栏"),
    ("b3-e701df878d51", "2页横版三栏"),
    ("gk2005-0255b94989d6", "2页横版三栏"),
    ("gk2017-0f283c36559e", "2页横版三栏"),
    ("gk2019-067d4e982158", "2页横版三栏"),
    ("gk2021-0fe0cb5edd91", "2页横版三栏"),
]


def sha_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def thumb(im):
    return np.asarray(ImageOps.grayscale(im).resize((32, 32)), dtype=np.float32).ravel()


def corr(a, b):
    a = a - a.mean(); b = b - b.mean()
    return float((a * b).sum() / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


def jfield(r, k):
    v = r[k]
    return json.loads(v) if isinstance(v, str) else v


def norm_rows(sr):
    out = []
    for r in sr:
        r = dict(r)
        r["page_number"] = int(r["page_number"])
        r["width"] = int(float(r["width"])); r["height"] = int(float(r["height"]))
        r["bboxes"] = jfield(r, "bboxes"); r["question_ids"] = jfield(r, "question_ids")
        r["kinds"] = jfield(r, "kinds"); r["category_ids"] = jfield(r, "category_ids")
        r["human_verified"] = str(r.get("human_verified", "False"))
        out.append(r)
    out.sort(key=lambda r: r["page_number"])
    return out


def main():
    rows = json.loads((SRC / "train_math_rows.json").read_text(encoding="utf8"))
    # existing 59 validation Tasks: v1 9 + v2 10 + v3 20 + v4 10 + v5 10
    existing = []
    man_specs = [
        (ROOT / "interview/a1_ocr/local/clean_math_v1/dev/manifest.json",
         ROOT / "interview/a1_ocr/local/clean_math_v1/dev"),
        (ROOT / "interview/a1_ocr/local/clean_math_v1/test/manifest.json",
         ROOT / "interview/a1_ocr/local/clean_math_v1/test"),
        (PROJ / "datasets/test/electronic_v2/manifest.json", PROJ / "datasets/test/electronic_v2"),
        (PROJ / "datasets/test/electronic_v3/manifest.json", PROJ / "datasets/test/electronic_v3"),
        (PROJ / "datasets/test/electronic_v4/manifest.json", PROJ / "datasets/test/electronic_v4"),
        (PROJ / "datasets/test/electronic_v5/manifest.json", PROJ / "datasets/test/electronic_v5"),
    ]
    for man, base in man_specs:
        for r in json.loads(Path(man).read_text(encoding="utf8")):
            rr = dict(r); rr["_path"] = str(Path(base) / r["file"]); existing.append(rr)
    ex_src = {r["source_id"] for r in existing}
    ex_grp = {str(r["split_group"]) for r in existing}
    ex_up = {r.get("upstream_image_sha256") for r in existing if r.get("upstream_image_sha256")}
    ex_local = {r.get("sha256") for r in existing if r.get("sha256")}
    ex_thumbs = [(r["page_id"], thumb(Image.open(r["_path"]))) for r in existing]

    sel_rows, seen_sids, seen_grps = [], set(), set()
    for task_i, (sid, note) in enumerate(SELECTED, 1):
        d = STAGE / sid
        raw = json.loads((d / "rows.json").read_text(encoding="utf8"))
        stage_rows = norm_rows(raw)
        all_n = sum(1 for r in rows if r["source_id"] == sid)
        assert len(stage_rows) == all_n, (sid, len(stage_rows), all_n)
        assert [r["page_number"] for r in stage_rows] == list(range(1, len(stage_rows) + 1)), sid
        assert sid not in ex_src and sid not in seen_sids, sid
        grps = {str(r["split_group"]) for r in stage_rows}
        assert not (grps & ex_grp) and not (grps & seen_grps), (sid, grps)
        seen_sids.add(sid); seen_grps |= grps
        qk = defaultdict(list)
        for r in stage_rows:
            assert r["bboxes"] and len(r["bboxes"]) == len(r["question_ids"]) == len(r["kinds"]), sid
            for b, q, k in zip(r["bboxes"], r["question_ids"], r["kinds"]):
                qk[str(q)].append(k)
                x1, y1, x2, y2 = b
                assert 0 <= x1 < x2 <= r["width"] and 0 <= y1 < y2 <= r["height"], (sid, b)
        assert all("whole" in ks for ks in qk.values()) and all(q.isdigit() for q in qk), sid
        for r in stage_rows:
            src = d / f"{sid}-p{r['page_number']:02d}.jpg"
            assert src.exists(), src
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
            split_group=str(r["split_group"]), subject=r["subject"], page_number=int(r["page_number"]),
            width=r["width"], height=r["height"], bboxes=r["bboxes"], question_ids=r["question_ids"],
            kinds=r["kinds"], category_ids=r["category_ids"], yolo_labels=r["yolo_labels"],
            label_sha256=r["label_sha256"], annotation_sha256=r["annotation_sha256"],
            human_verified=str(r.get("human_verified", "False")), revision=REV,
            upstream_image_sha256=r["image_sha256"],
        ))
    (OUT / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf8")

    # reference_source + tasks + data input
    tasks_meta, ref_tasks, task_map = [], [], []
    inp = DATA / "input"; inp.mkdir(parents=True, exist_ok=True)
    tot_pages = tot_q = tot_f = tot_cont = 0
    for task_i, (sid, note) in enumerate(SELECTED, 1):
        srs = norm_rows(json.loads((STAGE / sid / "rows.json").read_text(encoding="utf8")))
        files = [f"{sid}-p{r['page_number']:02d}.jpg" for r in srs]
        for fn in files:
            shutil.copyfile(OUT / fn, inp / fn)
        q_order, q_frags = [], defaultdict(list)
        for pi, r in enumerate(srs, 1):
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
        frags = sum(len(r["kinds"]) for r in srs)
        cont = sum(r["kinds"].count("continuation") for r in srs)
        orient = "landscape" if srs[0]["width"] > srs[0]["height"] else "portrait"
        tasks_meta.append(dict(
            task=task_i, source_id=sid, split_group=str(srs[0]["split_group"]), note=note,
            pages=len(srs), questions=len(q_order), fragments=frags,
            continuations=cont, whole=frags - cont,
            width=srs[0]["width"], height=srs[0]["height"], orientation=orient, files=files,
        ))
        task_map.append(dict(task=task_i, dataset="test_v6", orig_task=task_i,
                             name=f"test_v6-T{task_i:02d}", pages=len(srs), source_id=sid))
        tot_pages += len(srs); tot_q += len(q_order); tot_f += frags; tot_cont += cont
    (OUT / "reference_source.json").write_text(json.dumps(dict(tasks=ref_tasks), ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    (DATA / "reference_source.json").write_text(json.dumps(dict(tasks=ref_tasks), ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    (DATA / "tasks.json").write_text(json.dumps({str(i + 1): t["files"] for i, t in enumerate(tasks_meta)}, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    (DATA / "task_map.json").write_text(json.dumps(task_map, ensure_ascii=False, indent=2) + "\n", encoding="utf8")

    dataset = dict(
        dataset_id="electronic_v6",
        version="A1-57 / 10 Task 独立测试集",
        role="独立未见测试集（10 Task）；现有 59 Task（v1 9 + v2 10 + v3 20 + v4 10 + v5 10）全部作为验证/回归集",
        created_at=datetime.now().astimezone().isoformat(timespec="seconds"),
        upstream=dict(dataset="ccace/chinese-exam-question-regions",
                      url="https://huggingface.co/datasets/ccace/chinese-exam-question-regions",
                      revision=REV, split="train", filter="subject == 'math'"),
        counts=dict(tasks=len(SELECTED), pages=tot_pages, questions=tot_q, fragments=tot_f, continuations=tot_cont),
        selection=dict(
            criteria=[
                "10 Task 来自已缓存、未使用的完整候选试卷，与现有 59 Task source_id、split_group、图像哈希均无交集",
                "整份试卷完整（page_number 1..N），每题含 whole 起始片，题号纯数字，bbox 在页面内",
                "按版面分层：5 份竖版 4 页单栏 + 5 份横版 2 页三栏，共 %d 页 / %d 题 / %d 片 / %d 续片" % (tot_pages, tot_q, tot_f, tot_cont),
                "32x32 缩略图相关性 vs 现有 59 Task 最高 %.4f，入选页两两最高 %.4f，均 < 0.97" % (max_ex["max_corr"], max_pair["corr"]),
                "彩色饱和异常像素比例最大值 %.5f（纯黑白印刷）" % sat_max,
            ],
            excluded_candidates="现有 59 个 source_id 全部排除；未选用的合格候选试卷保留为后续备用",
        ),
        dedup=dict(existing_pages=len(existing), existing_sources=len(ex_src), selected_pages=len(sel_thumbs),
                   hash_overlap_with_existing=[], max_corr_vs_existing=max_ex, max_corr_pairwise=max_pair,
                   max_corr_threshold=0.97),
        tasks=tasks_meta,
        manifest=dict(path=str((OUT / "manifest.json").relative_to(PROJ)), sha256=sha_file(OUT / "manifest.json")),
    )
    (OUT / "dataset.json").write_text(json.dumps(dataset, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    (DATA / "dataset.json").write_text(json.dumps(dataset, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    print("built", OUT, "tasks", len(SELECTED), "pages", tot_pages, "questions", tot_q, "fragments", tot_f, "continuations", tot_cont)
    print("max_corr_vs_existing", max_ex["max_corr"], "nearest", max_ex["nearest_existing"], "max_pair", max_pair["corr"], "sat_max", sat_max)
    for t in tasks_meta:
        print(t["task"], t["source_id"], t["orientation"], t["pages"], "pages", t["questions"], "q", t["fragments"], "frags", t["continuations"], "cont")


if __name__ == "__main__":
    main()