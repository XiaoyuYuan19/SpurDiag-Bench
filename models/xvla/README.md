# X-VLA

| | |
|---|---|
| Upstream | https://github.com/2toinf/X-VLA |
| Pinned commit | `6bc2513` |
| Released checkpoint | `2toINF/X-VLA-Libero` |
| Interface | HTTP server (`python -m deploy`) + client |
| Paper client (unchanged) | `legacy/basket_grid_xvla_traj.py` |
| Launcher used for the paper runs | `legacy/basket_grid_xvla_traj.py` |
| Fine-tuned by us | yes (`finetune/README.md`) |

## Install

```bash
git clone https://github.com/2toinf/X-VLA $SPURDIAG_BACKBONES/xvla
cd $SPURDIAG_BACKBONES/xvla && git checkout 6bc2513
# apply our patches (see patches/ for what they change)
git apply ../../models/xvla/patches/xvla.working_tree.patch
# create the model's own virtual environment following its README, then install
# LIBERO from the openpi third_party checkout (see docs/BACKBONES.md).
```

## Evaluate on the 180 layouts

```bash
source env.sh
bash models/xvla/eval.sh            # calls legacy/basket_grid_xvla_traj.py
```

## Notes

Absolute end-effector control and an 800-step horizon, as in the official LIBERO client; the episode ends at the first success. `convert_lerobot_to_xvla.py` converts the demonstrations to X-VLA's format; `patch_frzact.py` adds the frozen-head option to `train.py`.
