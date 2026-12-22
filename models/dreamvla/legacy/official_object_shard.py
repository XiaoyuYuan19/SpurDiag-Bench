#!/usr/bin/env python3
"""exp47 — DreamVLA official LIBERO-Object. Backbone untouched; only two text patches on the source:

  1. `utils/eval_utils_libero.py` hard-codes PYOPENGL_PLATFORM/MUJOCO_GL = "osmesa" at top level;
     Roihu is ARM and has no osmesa -> replace with "egl".
  2. `print_and_save()` only prints, never writes to disk -> make it also write a json.

Official protocol kept as is: num_eval_episodes=20 x 10 tasks = 200 episodes, DDP sharded, criterion is the official `done`.
env: OUT_JSON_DIR; all other parameters via the command line (same as the official eval_object.sh).
"""
import os
import sys
import types
from pathlib import Path

import torch

# torch>=2.6 defaults torch.load weights_only to True; the DreamVLA .pth files (officially released
# libero_obj_94.pth / mae_pretrain_vit_base.pth) are plain pickles and raise UnpicklingError.
# These are weights we downloaded from the official release ourselves, so disabling the check is fine.
_torch_load = torch.load
torch.load = lambda *a, **k: _torch_load(*a, **{**k, "weights_only": False})

DV = Path(os.environ["DREAMVLA_ROOT"])
OUT = Path(os.environ["OUT_JSON_DIR"])
OUT.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(DV))
import utils  # noqa: E402  make sure the utils package is in sys.modules first

src = DV / "utils" / "eval_utils_libero.py"
text = src.read_text()

n_before = text.count("osmesa")   # one double-quoted, one single-quoted
if n_before != 2:
    raise SystemExit(f"expected 2 osmesa literals in {src}, found {n_before}")
text = text.replace("osmesa", "egl")

anchor = '        print(f"{avg_success * 100:.1f}%")\n'
if anchor not in text:
    raise SystemExit(f"print_and_save anchor missing in {src}")
text = text.replace(anchor, anchor +
                    "        import json as _json\n"
                    f"        _d = {str(OUT)!r}\n"
                    "        _json.dump({'task_id': j, 'task_name': task_name,\n"
                    "                    'n_episodes': num_eval_episodes,\n"
                    "                    'n_success': int(round(avg_success * num_eval_episodes)),\n"
                    "                    'SR': float(avg_success)},\n"
                    "                   open(_d + f'/task_{j}.json', 'w'), indent=1)\n"
                    "        print('WROTE', _d + f'/task_{j}.json')\n", 1)

mod = types.ModuleType("utils.eval_utils_libero")
mod.__file__ = str(src)
sys.modules["utils.eval_utils_libero"] = mod
setattr(utils, "eval_utils_libero", mod)
exec(compile(text, str(src), "exec"), mod.__dict__)

ev = DV / "eval_libero.py"
g = {"__name__": "__main__", "__file__": str(ev), "__package__": None}
exec(compile(ev.read_text(), str(ev), "exec"), g)
