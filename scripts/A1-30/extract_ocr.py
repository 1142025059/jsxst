import importlib.util, json, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
PROJ = HERE.parents[1]
W = PROJ / "data/A1-30"
spec = importlib.util.spec_from_file_location("ocr_a122", PROJ / "scripts/A1-22/extract_qwen35_ocr.py")
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
m.INPUT = W / "input"; m.OUT = W / "ocr_qwen35"
m.TASKS = {int(k): v for k, v in json.loads((W / "tasks.json").read_text(encoding="utf8")).items()}
sys.argv = ["extract_ocr", "all"]
m.main()