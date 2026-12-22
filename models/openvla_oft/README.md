# OpenVLA-OFT

| | |
|---|---|
| Upstream | https://github.com/moojink/openvla-oft |
| Pinned commit | `e4287e9` |
| Released checkpoint | `moojink/openvla-7b-oft-finetuned-libero-object` |
| Interface | in-process |
| Paper client (unchanged) | `legacy/basket_grid_oft.py` |
| Launcher used for the paper runs | `legacy/run_sr180.sbatch` |
| Fine-tuned by us | yes (`finetune/README.md`) |

## Install

```bash
git clone https://github.com/moojink/openvla-oft $SPURDIAG_BACKBONES/openvla_oft
cd $SPURDIAG_BACKBONES/openvla_oft && git checkout e4287e9
# apply our patches (see patches/ for what they change)
git apply ../../models/openvla_oft/patches/openvla-oft.working_tree.patch
# create the model's own virtual environment following its README, then install
# LIBERO from the openpi third_party checkout (see docs/BACKBONES.md).
```

## Evaluate on the 180 layouts

```bash
source env.sh
bash models/openvla_oft/eval.sh                   # all 180 layouts -> results/openvla_oft/base/
SCENES=0-17 OUT=results/openvla_oft/shard0 bash models/openvla_oft/eval.sh   # one shard
python -m spurdiag.aggregate results/openvla_oft/base
```

`adapter.py` implements `spurdiag.policy.Policy` with the model's official observation
preprocessing, prompt handling, chunking and un-normalization; `eval.sh` sets the
environment (and starts the policy server where the model has one) and calls
`python -m spurdiag.runner --model openvla_oft`.

## Notes

Needs the transformers fork required by the official OpenVLA-OFT code (bidirectional attention for parallel decoding); `TF_FORK=1` in the launcher. `openvla_oft.patch` (from the paper runs) and the working-tree patch register the RLDS dataset and add the frozen-action-head option (`FREEZE_ACTION_HEAD.md`).
