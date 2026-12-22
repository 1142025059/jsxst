"""A1-25 post-process: A1-23 postprocess_multi logic + A1-25 compact fragment stacking.

Algorithm is identical to A1-23/postprocess_multi.py (merge big boxes per question run,
blank illegal ink white, no geometry split); only `compose_fragments` is replaced by
A1-25/crop_compose.py so multi-fragment questions are stacked directly (no absolute-page
coordinate blank gap). Path globals (SRC/INPUT/CANDS/GROUP/OUT) can be overridden by the
runner before calling main().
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


pm23 = load_module(PROJ / "scripts/A1-23/postprocess_multi.py", "pm23_for_a125")
cc25 = load_module(HERE / "crop_compose.py", "cc25")
pm23.compose_fragments = cc25.compose_fragments

SRC = pm23.SRC
INPUT = pm23.INPUT
CANDS = pm23.CANDS
GROUP = pm23.GROUP
OUT = pm23.OUT


def main():
    pm23.SRC = SRC
    pm23.INPUT = INPUT
    pm23.CANDS = CANDS
    pm23.GROUP = GROUP
    pm23.OUT = OUT
    pm23.compose_fragments = cc25.compose_fragments
    pm23.main()


if __name__ == "__main__":
    main()