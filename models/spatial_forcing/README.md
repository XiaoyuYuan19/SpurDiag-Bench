# Spatial-Forcing

| | |
|---|---|
| Upstream | https://github.com/moojink/openvla-oft |
| Pinned commit | `e4287e9` |
| Released checkpoint | `haofuly/spatial-forcing-7b-finetuned-libero-object` |
| Interface | in-process, through the OpenVLA-OFT client with `OFT_MODEL=spatialforcing` |
| Paper client (unchanged) | `legacy/../openvla_oft/legacy/basket_grid_oft.py` |
| Launcher used for the paper runs | `legacy/run_sr180.sbatch` |
| Fine-tuned by us | no |

## Install

```bash
git clone https://github.com/moojink/openvla-oft $SPURDIAG_BACKBONES/spatial_forcing
cd $SPURDIAG_BACKBONES/spatial_forcing && git checkout e4287e9
# apply our patches (see patches/ for what they change)
git apply ../../models/spatial_forcing/patches/openvla-oft.working_tree.patch
# create the model's own virtual environment following its README, then install
# LIBERO from the openpi third_party checkout (see docs/BACKBONES.md).
```

## Evaluate on the 180 layouts

```bash
source env.sh
bash models/spatial_forcing/eval.sh                   # all 180 layouts -> results/spatial_forcing/base/
SCENES=0-17 OUT=results/spatial_forcing/shard0 bash models/spatial_forcing/eval.sh   # one shard
python -m spurdiag.aggregate results/spatial_forcing/base
```

`adapter.py` implements `spurdiag.policy.Policy` with the model's official observation
preprocessing, prompt handling, chunking and un-normalization; `eval.sh` sets the
environment (and starts the policy server where the model has one) and calls
`python -m spurdiag.runner --model spatial_forcing`.

## Notes

Same code path and transformers fork as OpenVLA-OFT. Evaluated only from the released checkpoint.
