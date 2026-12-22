# VLA-JEPA

| | |
|---|---|
| Upstream | https://github.com/ginwind/VLA-JEPA |
| Pinned commit | `ec8c70f` |
| Released checkpoint | `ginwind/VLA-JEPA`, file `LIBERO/VLA-JEPA-LIBERO.pt` |
| Interface | policy server (`deployment/model_server/server_policy.py`) + client |
| Paper client (unchanged) | `legacy/grid_eval_jepa_traj.py` |
| Launcher used for the paper runs | `legacy/run_grid_jepa.sh` |
| Fine-tuned by us | yes (`finetune/README.md`) |

## Install

```bash
git clone https://github.com/ginwind/VLA-JEPA $SPURDIAG_BACKBONES/vla_jepa
cd $SPURDIAG_BACKBONES/vla_jepa && git checkout ec8c70f
# apply our patches (see patches/ for what they change)
git apply ../../models/vla_jepa/patches/0001-exp29-add-pyav-decode-branch-default-video_backend-p.patch
git apply ../../models/vla_jepa/patches/vla_jepa.working_tree.patch
# create the model's own virtual environment following its README, then install
# LIBERO from the openpi third_party checkout (see docs/BACKBONES.md).
```

## Evaluate on the 180 layouts

```bash
source env.sh
bash models/vla_jepa/eval.sh                   # all 180 layouts -> results/vla_jepa/base/
SCENES=0-17 OUT=results/vla_jepa/shard0 bash models/vla_jepa/eval.sh   # one shard
python -m spurdiag.aggregate results/vla_jepa/base
```

`adapter.py` implements `spurdiag.policy.Policy` with the model's official observation
preprocessing, prompt handling, chunking and un-normalization; `eval.sh` sets the
environment (and starts the policy server where the model has one) and calls
`python -m spurdiag.runner --model vla_jepa`.

## Notes

Apply `patches/0001-*.patch` (PyAV decode branch; needed where decord has no AV1 support) on top of the pinned commit, then the working-tree patch. The released checkpoint expects the observation image flipped (`GRIP_MODE=flip`); our fine-tuned checkpoints use `GRIP_MODE=norm`. Fine-tuning configs: `legacy/basket_frzact_v2.yaml`, `legacy/basket_oracle_v2.yaml`.
