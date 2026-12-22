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
bash models/flower/eval.sh                   # all 180 layouts -> results/flower/base/
SCENES=0-17 OUT=results/flower/shard0 bash models/flower/eval.sh   # one shard
python -m spurdiag.aggregate results/flower/base
```

`adapter.py` implements `spurdiag.policy.Policy` with the model's official observation
preprocessing, prompt handling, chunking and un-normalization; `eval.sh` sets the
environment (and starts the policy server where the model has one) and calls
`python -m spurdiag.runner --model flower`.

## Notes

The only local change is a build fix in the vendored `pyhash` package.
