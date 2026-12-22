#!/usr/bin/env python3
"""exp47 #16 — DreamVLA 官方 LIBERO-Object。不改 backbone，只在源码文本上打两处补丁：

  1. `utils/eval_utils_libero.py` 顶层写死 PYOPENGL_PLATFORM/MUJOCO_GL = "osmesa"，
     Roihu 是 ARM，没有 osmesa → 换成 "egl"。
  2. `print_and_save()` 只 print，不落盘 → 让它顺手写一份 json。

官方口径原样保留：num_eval_episodes=20 x 10 task = 200 条，DDP 分片，判据是官方的 `done`。
env: OUT_JSON_DIR，其余参数走命令行（和官方 eval_object.sh 一致）。
"""
import os
import sys
import types
from pathlib import Path

import torch

# torch>=2.6 把 torch.load 的 weights_only 默认成了 True，DreamVLA 的 .pth（官方自己发布的
# libero_obj_94.pth / mae_pretrain_vit_base.pth）是普通 pickle，会直接 UnpicklingError。
# 这些是我们自己从官方下的权重，放开即可。
_torch_load = torch.load
torch.load = lambda *a, **k: _torch_load(*a, **{**k, "weights_only": False})

DV = Path(os.environ["DREAMVLA_ROOT"])
OUT = Path(os.environ["OUT_JSON_DIR"])
OUT.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(DV))
import utils  # noqa: E402  确保 utils 包先在 sys.modules 里

src = DV / "utils" / "eval_utils_libero.py"
text = src.read_text()

n_before = text.count("osmesa")   # 一处双引号一处单引号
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
