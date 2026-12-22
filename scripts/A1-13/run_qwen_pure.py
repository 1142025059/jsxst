"""A1-13: pure-VLM direct cut test for Qwen models, same A1-10 v1_norm1000 prompt/schema."""
import argparse
import json
import re
import sys
import time
from datetime import datetime
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
PROJ = HERE.parents[1]
sys.path.insert(0, str(HERE))
from qwen_client import chat_images, extract_chat_text  # noqa: E402

INPUT = PROJ / "data/A1-11/input"
OUTBASE = PROJ / "data/A1-13"
PROMPT = PROJ / "scripts/A1-10/prompts/v1_norm1000.txt"
SCHEMA = PROJ / "scripts/A1-10/schemas/v1_norm1000.json"
TASKS = {1: ["t1-page1.jpg"], 2: ["t2-page1.jpg", "t2-page2.jpg"], 3: ["t3-page1.jpg"]}


def strip_fences(text):
    if not isinstance(text, str):
        return ""
    t = text.strip()
    if t.startswith("```"):
        lines = t.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        t = "\n".join(lines).strip()
    if not t.startswith("{"):
        i, j = t.find("{"), t.rfind("}")
        if i >= 0 and j > i:
            t = t[i:j + 1]
    return t


def fix_json_escapes(s):
    return re.sub(r'(?<!\\)\\(?!["\\/bfnrtu])', r'\\\\', s)


def parse_pred(content, images_sizes):
    t = strip_fences(content)
    obj = None
    for cand in (t, fix_json_escapes(t)):
        try:
            obj = json.loads(cand)
            break
        except Exception:
            continue
    if not isinstance(obj, dict) or not isinstance(obj.get("questions"), list):
        return None, "parse/shape error"
    out = []
    for qi, q in enumerate(obj["questions"], 1):
        try:
            num = str(q["number"])
            frags = []
            for f in q["fragments"]:
                pg = int(f["page"]); x0, y0, x1, y1 = [float(v) for v in f["bbox"]]
                W, H = images_sizes[pg - 1]
                bx = [x0 / 1000 * W, y0 / 1000 * H, x1 / 1000 * W, y1 / 1000 * H]
                bx = [round(v) for v in bx]
                bx[0], bx[2] = sorted((bx[0], bx[2])); bx[1], bx[3] = sorted((bx[1], bx[3]))
                frags.append(dict(page=pg, bbox=bx))
            out.append(dict(id=qi, number=num, fragments=frags))
        except Exception:
            continue
    return out, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--live", action="store_true")
    args = ap.parse_args()
    if not args.live:
        raise SystemExit("pass --live")
    out_dir = OUTBASE / args.tag
    if (out_dir / "predictions.json").exists():
        raise FileExistsError(out_dir)
    (out_dir / "raw").mkdir(parents=True, exist_ok=True)
    schema_text = json.dumps(json.loads(SCHEMA.read_text(encoding="utf8")), ensure_ascii=False, separators=(",", ":"))
    template = PROMPT.read_text(encoding="utf8")
    tasks_out, timing = [], []
    total_usage = {}; calls = 0; t_all = time.perf_counter()
    for ti, imgs in TASKS.items():
        paths = [INPUT / n for n in imgs]
        sizes = [Image.open(p).size for p in paths]
        pages_note = "本 Task 图片顺序：" + "；".join(f"第{i+1}页={n}" for i, n in enumerate(imgs)) + "。"
        prompt = template.replace("{{N}}", str(len(imgs))).replace("{{PAGES}}", pages_note).replace("{{SCHEMA}}", schema_text)
        t0 = time.perf_counter(); err = None; res = None; content = ""
        try:
            res = chat_images(args.model, paths, prompt, max_tokens=4096)
            calls += 1
            content = extract_chat_text(res)
            data = res.get("data") or {}
            usage = data.get("usage") or {}
            for k, v in usage.items():
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    total_usage[k] = total_usage.get(k, 0) + v
            qs, err = parse_pred(content, sizes)
            (out_dir / "raw" / f"t{ti}.json").write_text(json.dumps(dict(
                model=args.model, prompt=prompt, content=content,
                status=res["status"], seconds=res["seconds"], usage=usage,
                finish=(data.get("choices") or [{}])[0].get("finish_reason"),
                reasoning=((data.get("choices") or [{}])[0].get("message", {}).get("reasoning_content", "") or "")[:2000]
            ), ensure_ascii=False, indent=2), encoding="utf8")
            qs = qs or []
        except Exception as e:
            err = f"{type(e).__name__}: {e}"; qs = []; calls += 1
        wall = round(time.perf_counter() - t0, 3)
        tasks_out.append(dict(task=ti, images=imgs, questions=qs, seconds=wall, error=err))
        timing.append(dict(task=ti, seconds=wall, error=err, predicted_questions=len(qs),
                           predicted_fragments=sum(len(q["fragments"]) for q in qs)))
        print(args.tag, args.model, "task", ti, "q", len(qs), "err", err, flush=True)
    doc = dict(experiment="A1-13", variant=args.tag, model=args.model,
               created_at=datetime.now().astimezone().isoformat(timespec="seconds"),
               method="pure VLM direct cut (same prompt/schema as A1-10 v1_norm1000)",
               tasks=tasks_out, total=dict(tasks=len(tasks_out), calls=calls,
                                           predicted_questions=sum(len(t["questions"]) for t in tasks_out),
                                           predicted_fragments=sum(len(q["fragments"]) for t in tasks_out for q in t["questions"]),
                                           seconds=round(time.perf_counter() - t_all, 3), usage=total_usage))
    (out_dir / "predictions.json").write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf8")
    (out_dir / "timing.json").write_text(json.dumps(dict(total=doc["total"], tasks=timing), ensure_ascii=False, indent=2), encoding="utf8")
    print("TOTAL", json.dumps(doc["total"], ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
