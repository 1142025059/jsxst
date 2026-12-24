#!/usr/bin/env python3
"""Run Task11..Task20 in parallel against local jsxst service with visual reflection on."""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.request import Request, urlopen

BASE = "http://127.0.0.1:8001"
# Task11..Task20 are service task ids 21..30 (uploaded from raw_data/Task11.pdf..Task20.pdf)
TASK_IDS = {t: 10 + t for t in range(11, 21)}


def post_json(url: str, payload: dict, timeout: int = 900):
    data = json.dumps(payload, ensure_ascii=False).encode("utf8")
    req = Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    with urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf8"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--scale", type=float, default=1.5)
    ap.add_argument("--workers", type=int, default=10)
    args = ap.parse_args()
    cfg = {"skip_review": True, "skip_repair": True,
           "visual_reflect": True, "visual_reflect_scale": args.scale}
    t0 = time.perf_counter()

    def one(tno):
        tid = TASK_IDS[tno]
        ts = time.perf_counter()
        detail = post_json(f"{BASE}/api/tasks/{tid}/runs",
                           {"strategy": "agent_vision", "config": cfg})
        return {"task_no": tno, "task_id": tid, "detail": detail,
                "wall_s": round(time.perf_counter() - ts, 3)}

    runs = {}
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(one, t): t for t in TASK_IDS}
        for fut in as_completed(futs):
            rec = fut.result()
            runs[rec["task_no"]] = rec
    out = {"mode": "visual_reflect_v2_t11_t20", "config": cfg,
           "wall_s": round(time.perf_counter() - t0, 3),
           "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
           "runs": [runs[t] for t in sorted(runs)]}
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf8")
    for r in out["runs"]:
        d = r["detail"]
        print(f"T{r['task_no']} task={r['task_id']} run={d.get('id')} status={d.get('status')} "
              f"wall={r['wall_s']}s run_ms={d.get('duration_ms')} calls={d.get('llm_calls')} "
              f"cost={d.get('cost_cny')} q={d.get('question_count')} err={d.get('error')}")
    print(f"batch wall={out['wall_s']}s -> {args.out}")


if __name__ == "__main__":
    main()