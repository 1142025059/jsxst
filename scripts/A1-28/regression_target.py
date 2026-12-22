"""Targeted regression before full 39-Task regression.

Selects the tasks/questions most likely to be broken by the two fixes:
  - rule fix (postprocess_expand.py: foreign figure block owned by another question no longer rescued)
  - grouping prompt fix (prompt_v3_1.txt: printed formula vs fill-in answer)
Re-runs VLM grouping (prompt v3_1) + postprocess only for selected tasks, then
judge-v2 on the selected risk questions that are flagged by strict0.
"""
import importlib.util
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJ = HERE.parents[1]
W = PROJ / "data/A1-28"
OUT = W / "target_regression_v31"
SELECTED_TASKS = [8, 10, 12, 16, 17, 21, 24, 27, 36, 37]
# questions singled out by offline risk scans / prior fix experience
MANUAL_RISK = {
    "T8-Q5-0", "T36-Q14-0", "T12-Q8-0", "T16-Q4-0", "T16-Q5-0",
    "T10-Q5-0", "T24-Q18-0", "T37-Q13-0", "T27-Q12-0", "T17-Q8-0", "T21-Q13-0",
    # rule-diff affected in selected tasks (from postfix_rule_only pixel diff)
    "T12-Q9-0", "T12-Q10-0", "T12-Q12-0", "T16-Q6-0", "T17-Q7-0", "T17-Q9-0",
    "T24-Q11-0", "T27-Q13-0", "T27-Q14-0", "T36-Q7-0", "T10-Q10-0", "T10-Q19-0",
}


def load_mod(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def load(p):
    return json.loads(Path(p).read_text(encoding="utf8"))


def occ_map(qs):
    out, cnt = {}, {}
    for q in qs:
        n = str(q["number"])
        c = cnt.get(n, 0)
        cnt[n] = c + 1
        out[(n, c)] = q
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    tasks_map = load(W / "tasks.json")
    old_grp_doc = load(W / "group_prompt_v3/predictions.json")
    old_grp_tasks = {t["task"]: t for t in old_grp_doc["tasks"]}
    ref_doc = load(W / "reference_source.json")
    ref_tasks = {t["task"]: t for t in ref_doc["tasks"]}

    rg = load_mod("rg_treg", PROJ / "scripts/A1-23/run_grouping.py")
    rg.PROMPT_FILE = HERE / "prompt_v3_1.txt"
    rg.SCHEMA_FILE = PROJ / "scripts/A1-23/schema.json"
    rg.INPUT = W / "input"
    rg.CANDS = W / "candidates"
    rg.OUT_DIR = OUT / "group"
    (OUT / "group/raw").mkdir(parents=True, exist_ok=True)
    key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if not key:
        raise SystemExit("DEEPSEEK_API_KEY not set")

    tasks_out = []
    raw_doc = {}
    for ti in SELECTED_TASKS:
        images = tasks_map[str(ti)]
        blocks = load(W / f"candidates/t{ti}/blocks.json")["blocks"]
        block_ids = {b["id"] for b in blocks}
        annotated = [W / f"candidates/t{ti}/page{pi}_annot.jpg" for pi in range(1, len(images) + 1)]
        base_prompt = rg.build_prompt(ti, blocks, images)
        attempts, grouping, err_final, used = [], None, None, base_prompt
        t0 = time.perf_counter()
        for attempt in range(1, 3):
            res, text = rg.call_api(used, annotated, key)
            parsed, errs, missing = rg.parse_grouping(text, block_ids) if text else (None, [res.get("error") or "empty"], None)
            attempts.append(dict(attempt=attempt, status=res.get("status"), seconds=res.get("seconds"),
                                 usage=res.get("usage") or {}, errors=errs, missing=missing,
                                 content_len=len(text or "")))
            raw_doc[f"t{ti}-attempt{attempt}"] = dict(task=ti, prompt=used, response=res,
                                                     validation_errors=errs, missing_blocks=missing)
            if not errs and parsed:
                grouping, err_final = parsed, None
                break
            err_final = "; ".join(errs[:8]) if errs else "parse failed"
            used = base_prompt + "\n\n上一次输出未通过校验：" + err_final + "。请重新只输出符合 JSON Schema 的完整分组结果。"
            time.sleep(1.0)
        if grouping is None:
            raise SystemExit(f"T{ti} grouping failed: {err_final}")
        qs = rg.build_predictions(ti, images, blocks, grouping)
        tasks_out.append(dict(task=ti, images=images, questions=qs, grouping=grouping,
                              attempts=attempts, seconds=round(time.perf_counter() - t0, 3),
                              block_count=len(blocks), error=None))
        (OUT / f"group/raw/t{ti}.json").write_text(json.dumps(raw_doc, ensure_ascii=False, indent=2), encoding="utf8")
        print(f"group T{ti}: q={len(qs)} attempts={len(attempts)} missing={attempts[-1].get('missing')} err={err_final}", flush=True)

    group_doc = dict(experiment="A1-28-target-regression", variant="prompt_v3_1_subset", tasks=tasks_out)
    (OUT / "group/predictions.json").write_text(json.dumps(group_doc, ensure_ascii=False, indent=2), encoding="utf8")

    # compare grouping changes vs old prompt
    changed = set()
    change_log = []
    for t in tasks_out:
        ti = t["task"]
        old = old_grp_tasks[ti]["grouping"]
        new = t["grouping"]
        oq = occ_map(old["questions"]); nq = occ_map(new["questions"])
        for k in sorted(set(oq) | set(nq), key=lambda x: (int(x[0]), x[1])):
            qid = f"T{ti}-Q{k[0]}-{k[1]}"
            o_ids = sorted(oq.get(k, {}).get("block_ids", []))
            n_ids = sorted(nq.get(k, {}).get("block_ids", []))
            if o_ids != n_ids:
                removed = sorted(set(o_ids) - set(n_ids)); added = sorted(set(n_ids) - set(o_ids))
                changed.add(qid)
                change_log.append(dict(qid=qid, old=o_ids, new=n_ids, removed=removed, added=added))
        oi = sorted(old.get("ignored_blocks") or []); ni = sorted(new.get("ignored_blocks") or [])
        if oi != ni:
            change_log.append(dict(qid=f"T{ti}-IGNORED", old=oi, new=ni))

    pp = load_mod("pp_treg", HERE / "postprocess_expand.py")
    pp.SRC = W; pp.INPUT = W / "input"; pp.CANDS = W / "candidates"
    pp.GROUP = OUT / "group/predictions.json"; pp.OUT = OUT / "post"
    pp.main()

    bfv2 = load_mod("bf_treg", HERE / "bfv2.py")
    cc = load_mod("cc_treg", HERE / "crop_compose.py")
    bfv2.BASE_DIR = W; bfv2.TASKS_FILE = W / "tasks.json"; bfv2.INPUT_DIR = W / "input"
    bfv2.CANDS_DIR = W / "candidates"; bfv2.POST_DIR = OUT / "post"
    bfv2.GROUP_FILE = OUT / "group/predictions.json"; bfv2.REF_FILE = W / "reference_source.json"
    bfv2.OUT_DIR = OUT; bfv2.EVID_DIR = OUT / "evidence"
    bfv2.compose_fragments = cc.compose_fragments
    bfv2.main()

    flags = load(OUT / "flags.json")["flags"]
    flag_by_qid = {}
    for fl in flags:
        qid = f"T{fl['task']}-Q{fl['key'][0]}-{fl['key'][1]}"
        flag_by_qid[qid] = fl
    risk = MANUAL_RISK | changed
    rows = []
    to_judge = []
    for qid in sorted(risk):
        fl = flag_by_qid.get(qid)
        if fl is None:
            rows.append(dict(case_id=qid, source="rule_pass", verdict="pass", category="strict0_exact", confidence="rule", reason="strict-0 像素完全一致（无 flag）"))
        else:
            evid = OUT / "evidence" / qid
            if not (evid / "2_pred.jpg").exists():
                rows.append(dict(case_id=qid, source="evidence_missing", verdict="fail", category="missing_element", confidence="high", reason="无预测裁图证据"))
            else:
                to_judge.append((qid, fl))
    print(f"risk={len(risk)} rule_pass={len(rows)} to_judge={len(to_judge)} changed_by_prompt={len(changed)}", flush=True)

    rj = load_mod("rj_treg", HERE / "run_judge_v2.py")
    prompt_judge = (HERE / "prompt_judge_v2.txt").read_text(encoding="utf8")
    (OUT / "raw").mkdir(exist_ok=True)

    def judge_one(qid, fl):
        imgs = [OUT / "evidence" / qid / n for n in ("1_ref.jpg", "2_pred.jpg", "3_overview.jpg", "4_zoom.jpg")]
        last_err = None
        for attempt in range(1, 3):
            res, content = rj.call_api(prompt_judge, imgs, key)
            obj, err = rj.parse_verdict(content) if content else (None, res.get("error") or "empty")
            if obj is not None:
                raw = dict(case_id=qid, prompt=prompt_judge, response=res, parsed=obj, parse_error=None, attempt=attempt)
                (OUT / "raw" / f"{qid}.json").write_text(json.dumps(raw, ensure_ascii=False, indent=2), encoding="utf8")
                return dict(case_id=qid, source="judge_v2", verdict=obj["verdict"], category=obj["category"],
                            confidence=obj["confidence"], reason=obj["reason"], flag_reasons=fl.get("reasons"))
            last_err = err
            time.sleep(1.0)
        return dict(case_id=qid, source="judge_v2", verdict="fail", category="parse_error", confidence=None,
                    reason=f"judge parse error: {last_err}", flag_reasons=fl.get("reasons"))

    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = [ex.submit(judge_one, qid, fl) for qid, fl in to_judge]
        for fu in as_completed(futs):
            row = fu.result(); rows.append(row)
            print(row["case_id"], "->", row["verdict"], row["category"], row.get("confidence"), flush=True)

    rows.sort(key=lambda r: (int(r["case_id"].split("-")[0][1:]), int(r["case_id"].split("-Q")[1].split("-")[0])))
    summary = dict(experiment="A1-28-target-regression", created_at=datetime.now().astimezone().isoformat(timespec="seconds"),
                   selected_tasks=SELECTED_TASKS, prompt_file=str(HERE / "prompt_v3_1.txt"),
                   prompt_sha=rg.sha256_file(HERE / "prompt_v3_1.txt"),
                   changed_by_prompt=sorted(changed), grouping_changes=change_log,
                   risk_questions=sorted(risk), rows=rows,
                   total=dict(risk=len(rows),
                              pass_=sum(1 for r in rows if r["verdict"] == "pass"),
                              fail_=sum(1 for r in rows if r["verdict"] != "pass"),
                              rule_pass=sum(1 for r in rows if r["source"] == "rule_pass"),
                              judged=len(to_judge)))
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf8")
    print("TARGET_SUMMARY", json.dumps(summary["total"], ensure_ascii=False))
    print("FAILS", json.dumps([r for r in rows if r["verdict"] != "pass"], ensure_ascii=False))


if __name__ == "__main__":
    main()