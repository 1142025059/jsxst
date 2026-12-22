import importlib.util, json, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
PROJ = HERE.parents[1]
W = PROJ / "data/A1-30"
spec = importlib.util.spec_from_file_location("bc_a125", PROJ / "scripts/A1-25/build_candidates_nomerge.py")
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
m.INPUT = W / "input"
m.OUTBASE = W
m.TASKS = {int(k): v for k, v in json.loads((W / "tasks.json").read_text(encoding="utf8")).items()}
sys.argv = ["build_candidates", "--engine", "qwen3.5-ocr", "--tag", "candidates"]
m.main()