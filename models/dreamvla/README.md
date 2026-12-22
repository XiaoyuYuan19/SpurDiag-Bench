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
bash models/dreamvla/eval.sh                   # all 180 layouts -> results/dreamvla/base/
SCENES=0-17 OUT=results/dreamvla/shard0 bash models/dreamvla/eval.sh   # one shard
python -m spurdiag.aggregate results/dreamvla/base
```

`adapter.py` implements `spurdiag.policy.Policy` with the model's official observation
preprocessing, prompt handling, chunking and un-normalization; `eval.sh` sets the
environment (and starts the policy server where the model has one) and calls
`python -m spurdiag.runner --model dreamvla`.

## Notes

`ENSEMBLING_TEMP=0.01` as in the official evaluation. `official_adapter/` is the paper's model-side wrapper (official imports, CLIP text encoding, MAE ViT, overlapping-chunk ensemble, observation translation); `adapter.py` plugs it into the runner. The patch touches `utils/data_utils.py` only.
