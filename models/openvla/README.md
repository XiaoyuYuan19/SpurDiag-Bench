# OpenVLA

| | |
|---|---|
| Upstream | https://github.com/openvla/openvla |
| Pinned commit | `c8f03f4` |
| Released checkpoint | `openvla/openvla-7b-finetuned-libero-object` |
| Interface | in-process (the client loads the model) |
| Paper client (unchanged) | `legacy/basket_grid_openvla_traj.py` |
| Launcher used for the paper runs | `legacy/basket_grid_openvla_traj.py` |
| Fine-tuned by us | yes (`finetune/README.md`) |

## Install

```bash
git clone https://github.com/openvla/openvla $SPURDIAG_BACKBONES/openvla
cd $SPURDIAG_BACKBONES/openvla && git checkout c8f03f4
# apply our patches (see patches/ for what they change)
git apply ../../models/openvla/patches/openvla.working_tree.patch
# create the model's own virtual environment following its README, then install
# LIBERO from the openpi third_party checkout (see docs/BACKBONES.md).
```

## Evaluate on the 180 layouts

```bash
source env.sh
bash models/openvla/eval.sh                   # all 180 layouts -> results/openvla/base/
SCENES=0-17 OUT=results/openvla/shard0 bash models/openvla/eval.sh   # one shard
python -m spurdiag.aggregate results/openvla/base
```

`adapter.py` implements `spurdiag.policy.Policy` with the model's official observation
preprocessing, prompt handling, chunking and un-normalization; `eval.sh` sets the
environment (and starts the policy server where the model has one) and calls
`python -m spurdiag.runner --model openvla`.

## Notes

No detachable action head: only the unfrozen-head arm exists. The patch registers the `spurdiag_basket_no_noops` RLDS dataset in `configs.py` / `mixtures.py` / `transforms.py`.
