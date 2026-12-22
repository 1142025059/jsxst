"""A1-60: freeze existing 69 Tasks and select 30 non-overlapping new Tasks (metadata selection)."""
import json, collections
from pathlib import Path
ROOT = Path(r"C:\workspace\interview\____offerGiveMe\project\jsxst")
BASE = ROOT.parents[1]
MANIFESTS = [BASE/"interview/a1_ocr/local/clean_math_v1/dev/manifest.json", BASE/"interview/a1_ocr/local/clean_math_v1/test/manifest.json"] + [ROOT/f"datasets/test/electronic_v{i}/manifest.json" for i in range(2, 7)]
def jf(v):
    return json.loads(v) if isinstance(v, str) else v
def jload(p):
    return json.loads(Path(p).read_text(encoding="utf8"))
def main():
    ex_sids, ex_groups = set(), set()
    for man in MANIFESTS:
        for r in jload(man):
            ex_sids.add(r["source_id"]); ex_groups.add(str(r.get("split_group", "")))
    rows = jload(ROOT/"data/A1-07/source/train_math_rows.json")
    by = collections.defaultdict(list)
    for r in rows: by[r["source_id"]].append(r)
    elig = []
    for sid, rs in sorted(by.items()):
        if sid in ex_sids: continue
        rs = sorted(rs, key=lambda r: int(r["page_number"]))
        if [int(r["page_number"]) for r in rs] != list(range(1, len(rs)+1)): continue
        qk = collections.defaultdict(list); valid = True
        for r in rs:
            b, q, k = jf(r["bboxes"]), jf(r["question_ids"]), jf(r["kinds"])
            if not b or not len(b) == len(q) == len(k): valid = False; break
            for bb, qq, kk in zip(b, q, k):
                qk[str(qq)].append(kk)
                x1, y1, x2, y2 = bb
                if not (0 <= x1 < x2 <= float(r["width"]) and 0 <= y1 < y2 <= float(r["height"])): valid = False
        if not valid or not qk or not all("whole" in ks for ks in qk.values()) or not all(q.isdigit() for q in qk): continue
        sg = str(rs[0].get("split_group", ""))
        if not sg or sg in ex_groups: continue
        w, h = float(rs[0]["width"]), float(rs[0]["height"])
        elig.append(dict(source_id=sid, split_group=sg, pages=len(rs), questions=len(qk),
                          fragments=sum(len(jf(r["kinds"])) for r in rs),
                          continuations=sum(jf(r["kinds"]).count("continuation") for r in rs),
                          width=int(w), height=int(h), orientation="landscape" if w > h else "portrait"))
    sel, used_groups, used_sids = [], set(), set()
    for want_o, want_p, n in [("portrait", 4, 10), ("landscape", 2, 20)]:
        got = 0
        for e in elig:
            if e["orientation"] != want_o or e["pages"] != want_p: continue
            if e["split_group"] in used_groups or e["source_id"] in used_sids: continue
            e = dict(e, task=len(sel)+1, note=f"{want_p}页" + ("竖版单栏" if want_o == "portrait" else "横版三栏"))
            sel.append(e); used_groups.add(e["split_group"]); used_sids.add(e["source_id"]); got += 1
            if got == n: break
        assert got == n, (want_o, want_p, got)
    assert len(sel) == 30 and not (used_sids & ex_sids) and not (used_groups & ex_groups)
    count = lambda k: sum(x[k] for x in sel)
    out = dict(experiment="A1-60", version="fix 69 existing Tasks + select 30 new non-overlapping Tasks",
               existing_69=dict(tasks=69, pages=197, questions=1427, fragments=1519, continuations=92,
                                portrait=29, landscape=40),
               new_30=dict(tasks=30, pages=count("pages"), questions=count("questions"),
                           fragments=count("fragments"), continuations=count("continuations"),
                           portrait=sum(x["orientation"] == "portrait" for x in sel),
                           landscape=sum(x["orientation"] == "landscape" for x in sel)),
               overlap_with_existing_69=dict(source_ids=[], split_groups=[]), tasks=sel)
    (ROOT/"data/A1-60/new30_tasks.json").write_text(json.dumps(out, ensure_ascii=False, indent=2)+"\n", encoding="utf8")
    print("NEW30", json.dumps(out["new_30"], ensure_ascii=False))
    print("EXISTING69", json.dumps(out["existing_69"], ensure_ascii=False))
if __name__ == "__main__": main()
