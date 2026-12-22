# UniVLA

| | |
|---|---|
| Upstream | https://github.com/OpenDriveLab/UniVLA |
| Pinned commit | `0ab9e9d` |
| Released checkpoint | `qwbu/univla-7b-224-sft-libero`, subfolder `univla-libero-object` (+ `action_decoder.pt`) |
| Interface | in-process |
| Paper client (unchanged) | `legacy/basket_grid_univla_traj.py` |
| Launcher used for the paper runs | `legacy/run_beval_180.sh` |
| Fine-tuned by us | yes (`finetune/README.md`) |

## Install

```bash
git clone https://github.com/OpenDriveLab/UniVLA $SPURDIAG_BACKBONES/univla
cd $SPURDIAG_BACKBONES/univla && git checkout 0ab9e9d
# apply our patches (see patches/ for what they change)
git apply ../../models/univla/patches/univla.working_tree.patch
# create the model's own virtual environment following its README, then install
# LIBERO from the openpi third_party checkout (see docs/BACKBONES.md).
```

## Evaluate on the 180 layouts

```bash
source env.sh
bash models/univla/eval.sh                   # all 180 layouts -> results/univla/base/
SCENES=0-17 OUT=results/univla/shard0 bash models/univla/eval.sh   # one shard
python -m spurdiag.aggregate results/univla/base
```

`adapter.py` implements `spurdiag.policy.Policy` with the model's official observation
preprocessing, prompt handling, chunking and un-normalization; `eval.sh` sets the
environment (and starts the policy server where the model has one) and calls
`python -m spurdiag.runner --model univla`.

## Notes

Frozen-head arm freezes the latent action decoder; the training script asserts zero trainable parameters in it. Use `UNIVLA_ATTN=sdpa`.
