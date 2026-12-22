"""Build A1-31 49-Task regression workspace by reusing frozen OCR/candidates from A1-29 (39) + A1-30 (10)."""
import json, shutil
from pathlib import Path

P = Path(__file__).resolve().parents[2]
W = P / "data/A1-31"
W.mkdir(parents=True, exist_ok=True)
for sub in ("input", "candidates", "ocr_qwen35"):
    (W / sub).mkdir(parents=True, exist_ok=True)

# 1) tasks + inputs
tasks = {}
for src_name, offset in (("A1-29", 0), ("A1-30", 39)):
    S = P / "data" / src_name
    t = json.loads((S / "tasks.json").read_text(encoding="utf8"))
    for k, files in t.items():
        ti = int(k) + offset
        tasks[str(ti)] = files
        for fn in files:
            dst = W / "input" / fn
            if not dst.exists():
                shutil.copy2(S / "input" / fn, dst)
(W / "tasks.json").write_text(json.dumps(tasks, ensure_ascii=False, indent=2), encoding="utf8")
print("tasks", len(tasks), "pages", sum(len(v) for v in tasks.values()))

# 2) candidates + ocr
for src_name, offset in (("A1-29", 0), ("A1-30", 39)):
    S = P / "data" / src_name
    for d in sorted((S / "candidates").iterdir()):
        if not d.is_dir() or not d.name.startswith("t"):
            continue
        ti = int(d.name[1:]) + offset
        dst = W / "candidates" / f"t{ti}"
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(d, dst)
    for f in (S / "ocr_qwen35").glob("t*_p*_loc.json"):
        parts = f.name.split("_")
        ti = int(parts[0][1:]) + offset
        dst = W / "ocr_qwen35" / f"t{ti}_{'_'.join(parts[1:])}"
        shutil.copy2(f, dst)

# 3) reference_source + task_map
refs = []
tms = []
for src_name, offset in (("A1-29", 0), ("A1-30", 39)):
    S = P / "data" / src_name
    r = json.loads((S / "reference_source.json").read_text(encoding="utf8"))
    for t in r["tasks"]:
        nt = dict(t)
        nt["task"] = int(t["task"]) + offset
        refs.append(nt)
    tm = json.loads((S / "task_map.json").read_text(encoding="utf8"))
    for x in tm:
        nx = dict(x)
        nx["task"] = int(x["task"]) + offset
        tms.append(nx)
(W / "reference_source.json").write_text(json.dumps({"tasks": refs}, ensure_ascii=False, indent=2), encoding="utf8")
(W / "task_map.json").write_text(json.dumps(tms, ensure_ascii=False, indent=2), encoding="utf8")

# 4) candidate overview combine
ov = []
for src_name, offset in (("A1-29", 0), ("A1-30", 39)):
    S = P / "data" / src_name
    d = json.loads((S / "candidates/overview.json").read_text(encoding="utf8"))
    for x in d:
        nx = dict(x)
        nx["task"] = int(x["task"]) + offset
        ov.append(nx)
(W / "candidates/overview.json").write_text(json.dumps(ov, ensure_ascii=False, indent=2), encoding="utf8")
print("refs", len(refs), "task_map", len(tms), "overview", len(ov))