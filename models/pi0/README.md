# π0

| | |
|---|---|
| Upstream | https://github.com/Physical-Intelligence/openpi |
| Pinned commit | `15a9616` |
| Released checkpoint | openpi `pi0_libero` (gs://openpi-assets/checkpoints/pi0_libero) |
| Interface | websocket server (`serve_pi0.py`, openpi policy server) + client |
| Paper client (unchanged) | `legacy/basket_grid_pi0_traj.py` |
| Launcher used for the paper runs | `legacy/run_eval_180_mask.sh` |
| Fine-tuned by us | yes (`finetune/README.md`) |

## Install

```bash
git clone https://github.com/Physical-Intelligence/openpi $SPURDIAG_BACKBONES/pi0
cd $SPURDIAG_BACKBONES/pi0 && git checkout 15a9616
# apply our patches (see patches/ for what they change)
git apply ../../models/pi0/patches/openpi.working_tree.patch
# create the model's own virtual environment following its README, then install
# LIBERO from the openpi third_party checkout (see docs/BACKBONES.md).
```

## Evaluate on the 180 layouts

```bash
source env.sh
bash models/pi0/eval.sh            # calls legacy/run_eval_180_mask.sh
```

## Notes

The eval client is `basket_grid_pi0_traj_maskrot.py` in the paper runs (rotation components of the action are masked for the D_var dump only; the executed action is unchanged). The openpi patch adds the `pi0_libero_basket_*` training configs and the frozen-action-expert filter.
