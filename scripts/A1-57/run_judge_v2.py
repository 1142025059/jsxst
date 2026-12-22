"""A1-26: VLM-as-judge v2 (business criterion: minor extra/noise allowed if it does not affect solving).

Input per flagged question: prompt_judge.txt + (1) reference crop, (2) predicted crop,
(3) overview with ref/pred boxes + extra/miss highlights, (4) diff zoom.
Outputs data/A1-36/judge/predictions.json (+ raw/*.json), frozen copies, and summary.
"""
import argparse
import base64
import hashlib
import http.client
import json
import re
import time
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJ = HERE.parents[1]
OUT = PROJ / "data/A1-36/judge"
EVID = OUT / "evidence"
FLAGS = PROJ / "data/A1-36/flags.json"
PROMPT_FILE = HERE / "prompt_judge_v2.txt"
SCHEMA_FILE = PROJ / "scripts/A1-22/schema_judge.json"
HOST = "api.deepseek.com"
PATH = "/chat/completions"
MODEL = "deepseek-flash"
TEMPERATURE = 0
MAX_TOKENS = 700


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def call_api(prompt, images, key):
    content = [dict(type="text", text=prompt)]
    for p in images:
        url = "data:image/jpeg;base64," + base64.b64encode(Path(p).read_bytes()).decode("ascii")
        content.append(dict(type="image_url", image_url=dict(url=url)))
    body = dict(model=MODEL, messages=[dict(role="user", content=content)],
                temperature=TEMPERATURE, max_tokens=MAX_TOKENS, stream=False,
                response_format={"type": "json_object"}, thinking={"type": "disabled"})
    meta = json.loads(json.dumps(body))
    for part in meta["messages"][0]["content"]:
        if part.get("type") == "image_url":
            part["image_url"]["url"] = "<omitted>"
    res = dict(request_meta=dict(model=MODEL, host=HOST, path=PATH, body=meta))
    conn = http.client.HTTPSConnection(HOST, timeout=180)
    t0 = time.perf_counter()
    try:
        conn.request("POST", PATH, json.dumps(body, ensure_ascii=False).encode("utf8"),
                     {"Content-Type": "application/json", "Authorization": "Bearer " + key})
        r = conn.getresponse()
        raw = r.read().decode("utf8", "replace")
        res["status"] = r.status
        res["seconds"] = round(time.perf_counter() - t0, 3)
        if key and key in raw:
            raise RuntimeError("reflected credential")
        if r.status != 200:
            res["error"] = "http_failure"
            try:
                err = json.loads(raw).get("error") or {}
                if isinstance(err, dict):
                    msg = str(err.get("message") or "")
                    if "sk-" not in msg:
                        res["error_message"] = msg[:300]
            except Exception:
                pass
            return res, None
        data = json.loads(raw)
        res["reported_model"] = data.get("model")
        res["usage"] = data.get("usage")
        try:
            ch = data["choices"][0]
            res["finish"] = ch.get("finish_reason")
            res["content"] = ch["message"]["content"]
            return res, ch["message"]["content"]
        except Exception:
            res["error"] = "unexpected_response_shape"
            return res, None
    except Exception as e:
        res["seconds"] = round(time.perf_counter() - t0, 3)
        res["error"] = type(e).__name__
        return res, None
    finally:
        conn.close()


def parse_verdict(content):
    t = (content or "").strip()
    t = re.sub(r"^```(?:json)?\s*", "", t)
    t = re.sub(r"\s*```$", "", t)
    try:
        obj = json.loads(t)
    except Exception:
        i, j = t.find("{"), t.rfind("}")
        if i < 0 or j <= i:
            return None, "not_json"
        try:
            obj = json.loads(t[i:j + 1])
        except Exception as e:
            return None, f"json_err:{str(e)[:60]}"
    if not isinstance(obj, dict):
        return None, "not_object"
    need = {"verdict", "category", "confidence", "reason"}
    if set(obj.keys()) != need:
        # tolerate a model omitting confidence when verdict/category/reason are valid
        if set(obj.keys()) == need - {"confidence"}:
            obj["confidence"] = "medium"
        else:
            return None, f"keys_mismatch:{sorted(obj.keys())}"
    if obj["verdict"] not in ("pass", "fail"):
        return None, "bad_verdict"
    if obj["category"] not in ("truncation", "foreign_content", "missing_element", "antialias", "extra_margin_or_noise", "other"):
        return None, "bad_category"
    if obj["confidence"] not in ("high", "medium", "low"):
        return None, "bad_confidence"
    if not isinstance(obj["reason"], str) or len(obj["reason"]) > 120:
        return None, "bad_reason"
    return obj, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--live", action="store_true")
    args = ap.parse_args()
    if not args.live:
        raise SystemExit("pass --live")
    if (OUT / "predictions.json").exists():
        raise FileExistsError(OUT / "predictions.json")
    import os
    key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if not key:
        raise SystemExit("DEEPSEEK_API_KEY not set")
    flags = json.loads(FLAGS.read_text(encoding="utf8"))["flags"]
    prompt = PROMPT_FILE.read_text(encoding="utf8")
    schema = json.loads(SCHEMA_FILE.read_text(encoding="utf8"))
    raw_dir = OUT / "raw"; raw_dir.mkdir(parents=True, exist_ok=True)
    (HERE / "frozen/judge").mkdir(parents=True, exist_ok=True)
    frozen = {"run_judge.py": HERE / "run_judge_v2.py", "prompt_judge.txt": PROMPT_FILE, "schema_judge.json": SCHEMA_FILE}
    for name, src in frozen.items():
        dst = HERE / "frozen/judge" / name
        dst.write_bytes(src.read_bytes())
    from concurrent.futures import ThreadPoolExecutor, as_completed
    import threading
    lock = threading.Lock()
    total_usage = {}
    t_all = time.perf_counter()

    def process(fl):
        ti = fl["task"]; num, occ = fl["key"]
        qid = f"T{ti}-Q{num}-{occ}"
        ed = EVID / qid
        imgs = [ed / n for n in ("1_ref.jpg", "2_pred.jpg", "3_overview.jpg", "4_zoom.jpg")]
        if not all(p.exists() for p in imgs):
            reason = "预测中缺少该题（VLM 分组未输出该题号）" if fl.get("note") == "no_pred_question" else "无预测裁图证据"
            row = dict(case_id=qid, task=ti, number=num, occurrence=occ,
                       rule=dict(reasons=fl.get("reasons"), miss_px=None, extra_px=None,
                                 ref_bbox=None, pred_bbox=None),
                       verdict="fail", category="missing_element", confidence="high",
                       reason=reason, parse_error="no_prediction_or_evidence", seconds=0.0, usage={},
                       status=None, finish=None)
            print(qid, "no evidence -> fail missing_element", flush=True)
            return row
        res, content = call_api(prompt, imgs, key)
        obj, err = parse_verdict(content) if content else (None, res.get("error") or "empty")
        usage = res.get("usage") or {}
        with lock:
            for k, v in usage.items():
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    total_usage[k] = total_usage.get(k, 0) + v
        raw = dict(case_id=qid, task=ti, number=num, occurrence=occ, prompt=prompt,
                   images=[dict(name=p.name, sha256=sha(p), bytes=p.stat().st_size) for p in imgs],
                   response=res, parsed=obj, parse_error=err)
        (raw_dir / f"{qid}.json").write_text(json.dumps(raw, ensure_ascii=False, indent=2), encoding="utf8")
        fr = max([x for x in fl.get("fragments", []) if "miss_px" in x] or [{}], key=lambda x: x.get("miss_px", 0) + x.get("extra_px", 0))
        print(qid, "rule miss", fr.get("miss_px"), "extra", fr.get("extra_px"), "->",
              (obj or {}).get("verdict"), (obj or {}).get("category"), (obj or {}).get("confidence"),
              "err", err, "s", res.get("seconds"), flush=True)
        return dict(case_id=qid, task=ti, number=num, occurrence=occ,
                    rule=dict(reasons=fl.get("reasons"), miss_px=fr.get("miss_px"), extra_px=fr.get("extra_px"),
                              ref_bbox=fr.get("ref_bbox"), pred_bbox=fr.get("pred_bbox")),
                    verdict=(obj or {}).get("verdict"), category=(obj or {}).get("category"),
                    confidence=(obj or {}).get("confidence"), reason=(obj or {}).get("reason"),
                    parse_error=err, seconds=res.get("seconds"), usage=usage, status=res.get("status"),
                    finish=res.get("finish"))

    order = {f"T{fl['task']}-Q{fl['key'][0]}-{fl['key'][1]}": i for i, fl in enumerate(flags)}
    rows = []
    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = [ex.submit(process, fl) for fl in flags]
        for fu in as_completed(futs):
            try:
                rows.append(fu.result())
            except Exception as e:
                print("worker error", type(e).__name__, e, flush=True)
    rows.sort(key=lambda r: order.get(r["case_id"], 0))
    doc = dict(experiment="A1-28", variant="judge_business_v2_deepseek_flash",
               created_at=datetime.now().astimezone().isoformat(timespec="seconds"),
               model=MODEL, temperature=TEMPERATURE, max_tokens=MAX_TOKENS,
               prompt_sha256=sha(PROMPT_FILE), schema_sha256=sha(SCHEMA_FILE),
               n_flags=len(flags), rows=rows,
               total=dict(calls=len(rows), seconds=round(time.perf_counter() - t_all, 3),
                          flags=len(flags),
                          pass_=(sum(1 for r in rows if r["verdict"] == "pass")),
                          fail_=(sum(1 for r in rows if r["verdict"] == "fail")),
                          parse_errors=sum(1 for r in rows if r["parse_error"]),
                          usage=total_usage))
    (OUT / "predictions.json").write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf8")
    print("TOTAL", json.dumps(doc["total"], ensure_ascii=False))


if __name__ == "__main__":
    main()
