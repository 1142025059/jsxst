"""Retry A1-29 judge rows whose first response failed JSON parsing (keys_mismatch only)."""
import importlib.util, json, os
from datetime import datetime
from pathlib import Path
HERE = Path(__file__).resolve().parent
PROJ = HERE.parents[1]
W = PROJ / "data/A1-31"
spec = importlib.util.spec_from_file_location("rj28", HERE / "run_judge_v2.py")
rj = importlib.util.module_from_spec(spec); spec.loader.exec_module(rj)
key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
jp = W / "judge/predictions.json"
doc = json.loads(jp.read_text(encoding="utf8"))
prompt = (HERE / "prompt_judge_v2.txt").read_text(encoding="utf8")
ev = W / "judge/evidence"
for row in doc["rows"]:
    pe = row.get("parse_error") or ""
    if not pe.startswith("keys_mismatch"):
        continue
    cid = row["case_id"]
    imgs = [ev / cid / n for n in ("1_ref.jpg", "2_pred.jpg", "3_overview.jpg", "4_zoom.jpg")]
    res, content = rj.call_api(prompt, imgs, key)
    obj, err = rj.parse_verdict(content) if content else (None, res.get("error") or "empty")
    rp = W / "judge/raw" / f"{cid}.json"
    raw = json.loads(rp.read_text(encoding="utf8"))
    raw["retry_response"] = res; raw["retry_parsed"] = obj; raw["retry_parse_error"] = err
    rp.write_text(json.dumps(raw, ensure_ascii=False, indent=2), encoding="utf8")
    row["retry"] = dict(seconds=res.get("seconds"), parse_error=err)
    if obj:
        row["verdict"] = obj["verdict"]; row["category"] = obj["category"]
        row["confidence"] = obj["confidence"]; row["reason"] = obj["reason"]
        row["parse_error"] = None
    print(cid, "->", obj or err, flush=True)
rows = doc["rows"]
doc["total"]["pass_"] = sum(1 for r in rows if r["verdict"] == "pass")
doc["total"]["fail_"] = sum(1 for r in rows if r["verdict"] == "fail")
doc["total"]["parse_errors"] = sum(1 for r in rows if r.get("parse_error"))
doc["retried_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
jp.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf8")
print("TOTAL", doc["total"])


