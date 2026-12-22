# RynnVLA-002

| | |
|---|---|
| Upstream | https://github.com/alibaba-damo-academy/RynnVLA-002 |
| Pinned commit | `e548ccc` |
| Released checkpoint | `Alibaba-DAMO-Academy/RynnVLA-002`, subfolder `VLA_model_256/libero_object`; tokenizer `Alpha-VLLM/Lumina-mGPT-7B-768` |
| Interface | in-process |
| Paper client (unchanged) | `legacy/basket_grid_rynnvla.py` |
| Launcher used for the paper runs | `legacy/run_sr180.sbatch` |
| Fine-tuned by us | no |

## Install

```bash
git clone https://github.com/alibaba-damo-academy/RynnVLA-002 $SPURDIAG_BACKBONES/rynnvla
cd $SPURDIAG_BACKBONES/rynnvla && git checkout e548ccc
# create the model's own virtual environment following its README, then install
# LIBERO from the openpi third_party checkout (see docs/BACKBONES.md).
```

## Evaluate on the 180 layouts

```bash
source env.sh
bash models/rynnvla/eval.sh                   # all 180 layouts -> results/rynnvla/base/
SCENES=0-17 OUT=results/rynnvla/shard0 bash models/rynnvla/eval.sh   # one shard
python -m spurdiag.aggregate results/rynnvla/base
```

`adapter.py` implements `spurdiag.policy.Policy` with the model's official observation
preprocessing, prompt handling, chunking and un-normalization; `eval.sh` sets the
environment (and starts the policy server where the model has one) and calls
`python -m spurdiag.runner --model rynnvla`.

## Notes

Config `legacy/his_2_third_view_wrist_w_state_5_256_nopretokenize.yaml`. No local modification of the upstream code.
