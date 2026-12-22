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
bash models/memoryvla/eval.sh            # calls legacy/run_beval180.sh
```

## Notes

Server flags from the official LIBERO eval: `--adaptive_ensemble_alpha 0.1 --cfg_scale 1.5 --action_chunking --action_chunking_window 8`. Un-normalization key `libero_object_no_noops` for the released checkpoint, `spurdiag_basket_no_noops` for ours.
