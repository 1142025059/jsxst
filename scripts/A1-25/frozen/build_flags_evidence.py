"""A1-25 flags + judge evidence: wrapper around A1-24/build_flags_evidence_v2.py.

Same strict-0 flag rule and evidence layout (1_ref / 2_pred / 3_overview / 4_zoom);
only the reference composition (1_ref.jpg) uses A1-25 compact fragment stacking so it
matches the delivered crop layout. Path globals can be overridden by the runner.
"""
import importlib.util
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJ = HERE.parents[1]


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


bf24 = load_module(PROJ / "scripts/A1-24/build_flags_evidence_v2.py", "bf24_for_a125")
cc25 = load_module(HERE / "crop_compose.py", "cc25_for_flags")
bf24.compose_fragments = cc25.compose_fragments

BASE_DIR = bf24.BASE_DIR
TASKS_FILE = bf24.TASKS_FILE
INPUT_DIR = bf24.INPUT_DIR
CANDS_DIR = bf24.CANDS_DIR
POST_DIR = bf24.POST_DIR
GROUP_FILE = bf24.GROUP_FILE
REF_FILE = bf24.REF_FILE
OUT_DIR = bf24.OUT_DIR
EVID_DIR = bf24.EVID_DIR


def main():
    for k, v in dict(BASE_DIR=BASE_DIR, TASKS_FILE=TASKS_FILE, INPUT_DIR=INPUT_DIR, CANDS_DIR=CANDS_DIR,
                     POST_DIR=POST_DIR, GROUP_FILE=GROUP_FILE, REF_FILE=REF_FILE, OUT_DIR=OUT_DIR,
                     EVID_DIR=EVID_DIR).items():
        setattr(bf24, k, v)
    bf24.compose_fragments = cc25.compose_fragments
    bf24.main()


if __name__ == "__main__":
    main()