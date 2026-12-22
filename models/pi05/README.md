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
bash models/pi05/eval.sh                   # all 180 layouts -> results/pi05/base/
SCENES=0-17 OUT=results/pi05/shard0 bash models/pi05/eval.sh   # one shard
python -m spurdiag.aggregate results/pi05/base
```

`adapter.py` implements `spurdiag.policy.Policy` with the model's official observation
preprocessing, prompt handling, chunking and un-normalization; `eval.sh` sets the
environment (and starts the policy server where the model has one) and calls
`python -m spurdiag.runner --model pi05`.

## Notes

Two environments: the policy server runs in openpi's main `.venv`, the client in `examples/libero/.venv` (LIBERO + robosuite). Fine-tuning config: `legacy/openpi_training_config.py` (LoRA r=16, frozen action expert and frozen Gemma base, 6k steps).
