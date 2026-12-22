"""The 180 layouts, the six objects and instructions, and the success test.

Everything here is model-agnostic and fixed by the protocol (docs/PROTOCOL.md).
"""
import glob
import os
import pathlib

import numpy as np

ROOT = pathlib.Path(os.environ.get("SPURDIAG_ROOT", pathlib.Path(__file__).resolve().parents[1]))
SUITE = "libero_position_binding_v6"
BDDL_DIR = ROOT / "data" / "bddl" / SUITE
INIT_DIR = ROOT / "data" / "init_files" / SUITE

MAX_STEPS = 400          # 800 for X-VLA (its official client), set by the adapter
NUM_STEPS_WAIT = 10      # no-op steps at the start of every episode, as in LIBERO
SEED = 7
DUMMY_ACTION = [0.0] * 6 + [-1.0]

OBJECTS = ["milk_1", "bbq_sauce_1", "chocolate_pudding_1",
           "orange_juice_1", "butter_1", "tomato_sauce_1"]
NAME = {"milk_1": "milk", "bbq_sauce_1": "bbq sauce",
        "chocolate_pudding_1": "chocolate pudding", "orange_juice_1": "orange juice",
        "butter_1": "butter", "tomato_sauce_1": "tomato sauce"}
SHORT = {"milk_1": "mil", "bbq_sauce_1": "bbq", "chocolate_pudding_1": "cho",
         "tomato_sauce_1": "tom", "orange_juice_1": "ora", "butter_1": "but"}

# slot centres in the table frame (metres), Appendix A of the paper
SLOTS = np.array([(-0.119, -0.239), (0.050, -0.100), (-0.149, 0.058),
                  (0.102, -0.198), (0.148, 0.030), (-0.199, -0.080)], np.float32)


def instruction_for(target):
    """The instruction used for every model; model-specific templates are applied by the adapter."""
    return f"Pick the {NAME[target]} and place it in the basket"


def layouts():
    """Sorted list of the 180 BDDL files."""
    files = sorted(glob.glob(str(BDDL_DIR / "*.bddl")))
    assert len(files) == 180, f"expected 180 bddl files in {BDDL_DIR}, found {len(files)}"
    return files


def layout_name(bddl):
    return pathlib.Path(bddl).stem


def init_states(bddl):
    """All initial states stored for a layout; the protocol uses index 0."""
    import torch
    return np.asarray(torch.load(str(INIT_DIR / f"{layout_name(bddl)}.pruned_init"), weights_only=False))


def parse_scene_spec(spec):
    """'0,5,7' or '0-17' or '0-17,40' -> list of layout indices."""
    out = []
    for part in str(spec).replace(" ", "").split(","):
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-")
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def basket_box(sim):
    """Axis-aligned bounds of the basket interior region (the LIBERO contain site)."""
    sname = next(s for s in sim.model.site_names if "basket" in s and "contain" in s)
    sid = sim.model.site_name2id(sname)
    pos = np.array(sim.data.site_xpos[sid], np.float32)
    mat = np.array(sim.data.site_xmat[sid], np.float32).reshape(3, 3)
    size = np.array(sim.model.site_size[sid], np.float32)
    total = np.abs(mat @ size)
    lb = pos - total
    lb[2] -= 0.01
    return lb, pos + total


def in_box(p, lb, ub):
    return bool(np.all(np.asarray(p) > lb) and np.all(np.asarray(p) < ub))


def target_in_home_slot(bddl, target):
    """True if the instructed object sits in the slot that LIBERO-Object always gives it."""
    return SHORT[target] == layout_name(bddl).split("_")[1]
