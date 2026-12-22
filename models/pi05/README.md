# π0.5

| | |
|---|---|
| Upstream | https://github.com/Physical-Intelligence/openpi |
| Pinned commit | `15a9616` |
| Released checkpoint | openpi `pi05_libero` |
| Interface | websocket server (openpi policy server) + client |
| Paper client (unchanged) | `legacy/basket_grid_pi05.py` |
| Launcher used for the paper runs | `legacy/run_eval_180.sh` |
| Fine-tuned by us | yes (`finetune/README.md`) |

## Install

```bash
git clone https://github.com/Physical-Intelligence/openpi $SPURDIAG_BACKBONES/pi05
cd $SPURDIAG_BACKBONES/pi05 && git checkout 15a9616
# apply our patches (see patches/ for what they change)
git apply ../../models/pi05/patches/openpi.working_tree.patch
# create the model's own virtual environment following its README, then install
# LIBERO from the openpi third_party checkout (see docs/BACKBONES.md).
```

## Evaluate on the 180 layouts

```bash
source env.sh
bash models/pi05/eval.sh            # calls legacy/run_eval_180.sh
```

## Notes

Fine-tuning config: `legacy/openpi_training_config.py` (LoRA r=16, frozen action expert and frozen Gemma base, 6k steps).
