"""exp64 arms = the five *_base arms of exp51 arms17.py, imported verbatim (same checkpoints, same
UNNORM / GRIP_MODE). Same CLI as arms17.py:
  python3 arms64.py <tag>  -> shell variables;   python3 arms64.py --list -> tags"""
import sys
sys.path.insert(0, "/scratch/project_2019711/xyuan/SpurDiag-Bench/experiments/51_rerun180")
from arms17 import ARMS as _A17

TAGS = ["UniVLA_base", "MemoryVLA_base", "VLAJEPA_base", "OpenVLA_base", "XVLA_base"]
ARMS = {t: _A17[t] for t in TAGS}
MAXSTEPS = {"X-VLA": 800}          # exp51 per-model horizon (agg51.py); others 400

# #62 b: the 7 extra base arms live in arms64_ext_*.py (one file per porting group), each defining
# NEW = {tag: (model, arm, env)} and optionally MAXSTEPS_NEW = {model: steps}; merged here unchanged.
import glob as _g, importlib.util as _u, os as _o
for _f in sorted(_g.glob(_o.path.join(_o.path.dirname(_o.path.abspath(__file__)), "arms64_ext_*.py"))):
    _s = _u.spec_from_file_location(_o.path.basename(_f)[:-3], _f); _m = _u.module_from_spec(_s); _s.loader.exec_module(_m)
    ARMS.update(_m.NEW); MAXSTEPS.update(getattr(_m, "MAXSTEPS_NEW", {}))

if __name__ == "__main__":
    if sys.argv[1] == "--list":
        print(" ".join(ARMS)); sys.exit()
    model, arm, env = ARMS[sys.argv[1]]
    print(f"MODEL='{model}'; ARM='{arm}'")
    for k, v in env.items():
        print(f"{k}='{v}'")
