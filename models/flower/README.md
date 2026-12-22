# FLOWER

| | |
|---|---|
| Upstream | https://github.com/intuitive-robots/flower_vla_calvin |
| Pinned commit | `acb32ee` |
| Released checkpoint | `mbreuss/flower_libero_object` |
| Interface | in-process |
| Paper client (unchanged) | `legacy/basket_grid_flower.py` |
| Launcher used for the paper runs | `legacy/run_sr180.sbatch` |
| Fine-tuned by us | no |

## Install

```bash
git clone https://github.com/intuitive-robots/flower_vla_calvin $SPURDIAG_BACKBONES/flower
cd $SPURDIAG_BACKBONES/flower && git checkout acb32ee
# apply our patches (see patches/ for what they change)
git apply ../../models/flower/patches/flower.working_tree.patch
# create the model's own virtual environment following its README, then install
# LIBERO from the openpi third_party checkout (see docs/BACKBONES.md).
```

## Evaluate on the 180 layouts

```bash
source env.sh
bash models/flower/eval.sh            # calls legacy/run_sr180.sbatch
```

## Notes

The only local change is a build fix in the vendored `pyhash` package.
