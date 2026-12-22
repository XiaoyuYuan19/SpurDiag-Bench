# SpurDiag-Bench

Diagnosing where vision-language-action (VLA) models lose grounding.

SpurDiag-Bench keeps the six objects, the six table slots, the scene and the skill of
LIBERO-Object, and changes only which object sits in which slot. Twelve VLAs that reach
85–100% on official LIBERO-Object score 10.6–21.9% on it, close to the 16.7% of a policy
that ignores where the target is. The benchmark then locates the failure: linear probes,
representational geometry and activation substitution show that the wrong target is
chosen before the action head.

Paper: *SpurDiag-Bench* (ICLR 2027). Citation at the end of this file.

## What is in this repository

| Path | Contents |
|---|---|
| `data/bddl/`, `data/init_files/` | The 180 layouts of the benchmark (BDDL + initial states), plus the spatial OOD, far-level and rotation scenes |
| `spurdiag/` | Model-agnostic code: layouts, the episode runner, the policy interface, metrics (SR, failure decomposition, D_var, SR_sel) and aggregation |
| `models/<name>/` | One adapter per VLA (12 models): how to install the official code, which checkpoint to use, the patches we apply, how to run the 180×6 evaluation, and the fine-tuning configuration where we fine-tuned |
| `data_pipeline/` | The scripted demonstration collector and the converters to LeRobot, RLDS/TFDS and DreamVLA formats |
| `docs/PROTOCOL.md` | The evaluation protocol, identical to Appendix A of the paper |
| `docs/RESULTS.md` | The numbers reported in the paper, for checking a reproduction |
| `docs/ADDING_A_MODEL.md` | How to evaluate a new VLA |
| `docs/BACKBONES.md` | Pinned commits of the twelve official repositories and the patches we apply |

The official model repositories are **not** vendored. Each `models/<name>/README.md` gives
the upstream URL, the commit we used, the checkpoint, and the patch to apply.

## Quick start

```bash
git clone https://github.com/XiaoyuYuan19/SpurDiag-Bench
cd SpurDiag-Bench
cp env.sh.template env.sh        # set the roots of the official repos and the data home
source env.sh

# 1. install one model following its README, e.g. models/pi05/README.md
# 2. run its 180x6 evaluation
bash models/pi05/eval.sh                      # writes results/pi05/base/*.json
# 3. aggregate
python -m spurdiag.aggregate results/pi05/base   # prints SR and the failure decomposition
```

The 180 layouts × 6 instructions give 1080 episodes per model. On one GPU an episode
takes 10–60 s depending on the model.

## The twelve models

OpenVLA, OpenVLA-OFT, UniVLA, X-VLA, FLOWER, π0, π0.5, MemoryVLA, DreamVLA,
Spatial-Forcing, RynnVLA-002, VLA-JEPA. See `docs/RESULTS.md` for their scores and
`docs/BACKBONES.md` for the pinned versions.

## Fine-tuned checkpoints

The frozen-head and unfrozen-head checkpoints of Sec. 5 of the paper are released on
Hugging Face. The download path of each one is in `models/<name>/finetune/README.md`.

## Metrics

```bash
bash models/<name>/eval.sh                       # SR only
python -m spurdiag.runner --model <name> --out results/<name>/base \
    --record-positions --record-actions          # also the inputs of the metrics below
python -m spurdiag.aggregate results/<name>/base
```

`--record-positions` stores the per-step object and end-effector positions, from which
`aggregate` reports the failure decomposition (wrong target / not grasped / not placed)
and SR_sel. `--record-actions` stores the executed actions, from which it reports D_var
(`--absolute-actions` for X-VLA). Definitions: `docs/PROTOCOL.md` and the paper's
Appendices F and G.

## Status

First public release. `models/<name>/legacy/` holds the exact scripts that produced the
paper's numbers; `adapter.py` + `spurdiag/runner.py` run the same model code through one
shared episode loop. `docs/RELEASE_TODO.md` lists what has been verified on a fresh
clone and what has not.

## License

Apache-2.0. The official model repositories keep their own licenses.

## Citation

```bibtex
@inproceedings{spurdiag2027,
  title     = {SpurDiag-Bench: Diagnosing Spurious Correlations in Vision-Language-Action Models},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2027}
}
```
