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
bash models/pi0/eval.sh                   # all 180 layouts -> results/pi0/base/
SCENES=0-17 OUT=results/pi0/shard0 bash models/pi0/eval.sh   # one shard
python -m spurdiag.aggregate results/pi0/base
```

`adapter.py` implements `spurdiag.policy.Policy` with the model's official observation
preprocessing, prompt handling, chunking and un-normalization; `eval.sh` sets the
environment (and starts the policy server where the model has one) and calls
`python -m spurdiag.runner --model pi0`.

## Notes

Two environments: the policy server runs in openpi's main `.venv`, the client in `examples/libero/.venv` (LIBERO + robosuite). The eval client is `basket_grid_pi0_traj_maskrot.py` in the paper runs (rotation components of the action are masked for the D_var dump only; the executed action is unchanged). The openpi patch adds the `pi0_libero_basket_*` training configs and the frozen-action-expert filter.
