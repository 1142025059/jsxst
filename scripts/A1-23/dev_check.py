"""Per-case quick check: run grouping + postprocess for ONE task and report metrics for all its questions."""
import importlib.util, json, shutil, sys
from pathlib import Path
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
PROJ = HERE.parents[1]
D23 = PROJ / "data/A1-23"


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


def group(qs):
    out, cnt = {}, {}
    for q in qs:
        n = str(q["number"]); k = (n, cnt.get(n, 0)); cnt[n] = cnt.get(n, 0) + 1; out[k] = q
    return out


def main():
    task = int(sys.argv[1]); tag = sys.argv[2]
    alltasks = json.loads((D23 / "tasks.json").read_text(encoding="utf8"))
    devdir = D23 / "_dev" / tag
    if devdir.exists():
        shutil.rmtree(devdir)
    devdir.mkdir(parents=True)
    rg = load(HERE / "run_grouping.py", "rg_dev")
    rg.DATA = D23; rg.INPUT = D23 / "input"; rg.CANDS = D23 / "candidates"
    rg.TASKS = {task: alltasks[str(task)]}
    rg.OUT_DIR = devdir / "group"
    sys.argv = ["run_grouping.py", "--live"]
    rg.main()
    pm = load(HERE / "postprocess_multi.py", "pm_dev")
    pm.SRC = D23; pm.INPUT = D23 / "input"; pm.CANDS = D23 / "candidates"
    pm.GROUP = devdir / "group/predictions.json"; pm.OUT = devdir / "post"
    pm.main()
    # evaluate all questions of this task
    pred = json.loads((devdir / "post/predictions.json").read_text(encoding="utf8"))
    ref = json.loads((D23 / "reference_source.json").read_text(encoding="utf8"))
    t = [x for x in pred["tasks"] if x["task"] == task][0]
    g = [x for x in ref["tasks"] if x["task"] == task][0]
    P, G = group(t["questions"]), group(g["questions"])
    imgs = [np.array(Image.open(D23 / "input" / n).convert("L")) < 170 for n in t["images"]]
    res = []
    for k in list(dict.fromkeys(list(G) + list(P))):
        q, r = P.get(k), G.get(k)
        if not q or not r:
            res.append(dict(key=k, status="missing_or_extra")); continue
        rf, pf = r["fragments"], q["fragments"]
        st = []
        if len(rf) != len(pf): st.append("fragment_count_mismatch")
        if [f["page"] for f in rf] != [f["page"] for f in pf]: st.append("page_sequence_mismatch")
        ms = []
        for a, b in zip(rf, pf):
            if a["page"] != b["page"]:
                ms.append(dict(miss=None, extra=None, iou=0)); continue
            m = imgs[a["page"] - 1]; H, W = m.shape
            rb = [int(round(v)) for v in a["bbox"]]; pb = [int(round(v)) for v in b["bbox"]]
            def clip(x): return max(0, x[0]), max(0, x[1]), min(W, x[2]), min(H, x[3])
            R = np.zeros_like(m); rr = clip(rb); R[rr[1]:rr[3], rr[0]:rr[2]] = 1
            Pm = np.zeros_like(m); pp = clip(pb); Pm[pp[1]:pp[3], pp[0]:pp[2]] = 1
            miss = int((m & R & ~Pm).sum()); extra = int((m & Pm & ~R).sum())
            ia = max(0, min(rb[2], pb[2]) - max(rb[0], pb[0])) * max(0, min(rb[3], pb[3]) - max(rb[1], pb[1]))
            ar = (rb[2] - rb[0]) * (rb[3] - rb[1]); ap = (pb[2] - pb[0]) * (pb[3] - pb[1])
            ms.append(dict(page=a["page"], ref=rb, pred=pb, miss=miss, extra=extra, iou=round(ia / max(1, ar + ap - ia), 4)))
        bad = bool(st) or any((x["miss"] or 0) > 30 or (x["extra"] or 0) > 30 for x in ms)
        res.append(dict(key=list(k), status="bad" if bad else "ok", labels=st, metrics=ms))
    (devdir / "check.json").write_text(json.dumps(dict(task=task, results=res), ensure_ascii=False, indent=2), encoding="utf8")
    targets = sys.argv[3:] if len(sys.argv) > 3 else []
    print("\n=== task", task, "summary: ok", sum(1 for r in res if r["status"] == "ok"), "/", len(res))
    for r in res:
        if r["status"] != "ok" or (targets and r["key"][0] in targets) or True:
            if r["status"] != "ok" or (targets and r["key"][0] in targets):
                print("  ", r["key"], r["status"], r.get("labels"), [(x.get("miss"), x.get("extra"), x.get("iou"), x.get("ref"), x.get("pred")) for x in r.get("metrics", [])])


if __name__ == "__main__":
    main()
