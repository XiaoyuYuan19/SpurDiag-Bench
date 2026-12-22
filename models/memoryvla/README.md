# MemoryVLA

| | |
|---|---|
| Upstream | https://github.com/shihao1895/MemoryVLA |
| Pinned commit | `d732ea9` |
| Released checkpoint | `shihao1895/memvla-libero-object` |
| Interface | HTTP server (`deploy.py`) + client |
| Paper client (unchanged) | `legacy/basket_grid_memvla.py` |
| Launcher used for the paper runs | `legacy/run_beval180.sh` |
| Fine-tuned by us | yes (`finetune/README.md`) |

## Install

```bash
git clone https://github.com/shihao1895/MemoryVLA $SPURDIAG_BACKBONES/memoryvla
cd $SPURDIAG_BACKBONES/memoryvla && git checkout d732ea9
# apply our patches (see patches/ for what they change)
git apply ../../models/memoryvla/patches/memvla.working_tree.patch
# create the model's own virtual environment following its README, then install
# LIBERO from the openpi third_party checkout (see docs/BACKBONES.md).
```

## Evaluate on the 180 layouts

```bash
source env.sh
bash models/memoryvla/eval.sh                   # all 180 layouts -> results/memoryvla/base/
SCENES=0-17 OUT=results/memoryvla/shard0 bash models/memoryvla/eval.sh   # one shard
python -m spurdiag.aggregate results/memoryvla/base
```

`adapter.py` implements `spurdiag.policy.Policy` with the model's official observation
preprocessing, prompt handling, chunking and un-normalization; `eval.sh` sets the
environment (and starts the policy server where the model has one) and calls
`python -m spurdiag.runner --model memoryvla`.

## Notes

Server flags from the official LIBERO eval: `--adaptive_ensemble_alpha 0.1 --cfg_scale 1.5 --action_chunking --action_chunking_window 8`. Un-normalization key `libero_object_no_noops` for the released checkpoint, `spurdiag_basket_no_noops` for ours.
