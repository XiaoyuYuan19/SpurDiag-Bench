# DreamVLA

| | |
|---|---|
| Upstream | https://github.com/Zhangwenyao1/DreamVLA |
| Pinned commit | `2318020` |
| Released checkpoint | `WenyaoZhang/DreamVLA`, file `libero_obj_94.pth` |
| Interface | in-process |
| Paper client (unchanged) | `legacy/basket_grid_dreamvla.py` |
| Launcher used for the paper runs | `legacy/run_sr180.sbatch` |
| Fine-tuned by us | no |

## Install

```bash
git clone https://github.com/Zhangwenyao1/DreamVLA $SPURDIAG_BACKBONES/dreamvla
cd $SPURDIAG_BACKBONES/dreamvla && git checkout 2318020
# apply our patches (see patches/ for what they change)
git apply ../../models/dreamvla/patches/DreamVLA.working_tree.patch
# create the model's own virtual environment following its README, then install
# LIBERO from the openpi third_party checkout (see docs/BACKBONES.md).
```

## Evaluate on the 180 layouts

```bash
source env.sh
bash models/dreamvla/eval.sh            # calls legacy/run_sr180.sbatch
```

## Notes

`ENSEMBLING_TEMP=0.01` as in the official evaluation. The patch touches `utils/data_utils.py` only.
