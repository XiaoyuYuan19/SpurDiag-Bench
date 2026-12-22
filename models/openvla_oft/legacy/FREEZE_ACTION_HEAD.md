# OFT frzact: freeze L1 action head

Official `vla-scripts/finetune.py` has no freeze flag. Triton backbone copy
(`backbone/openvla-oft`, gitignored) got a minimal add:

- `FinetuneConfig.freeze_action_head: bool = False`
- If True: after creating the L1 head, load `action_head--*_checkpoint.pt`
  from `--vla_path` (released OFT-object = `action_head--150000_checkpoint.pt`),
  `requires_grad=False`, omit from AdamW.
- DDP `find_unused_parameters=True` on the frozen head.

Re-apply after recloning OFT: search `freeze_action_head` in
`backbone/openvla-oft/vla-scripts/finetune.py`. If missing, copy the same
three edits from this file / `run_basket_frzact_mig71.sbatch` header.

Oracle job `19975488` uses the unpatched path (new L1 head, trained).
Do not restart it. Frzact is the frozen-head arm, independent run-dir.

## 2026-08-31: also freeze proprio projector

`freeze_action_head=True` now also loads `proprio_projector--*_checkpoint.pt`
from `--vla_path`, sets `requires_grad=False`, and omits it from AdamW.
Previous frzact (`runs/basket_frzact`, 29k) only froze L1 — proprio was
random-inited and trained. Do not resume that run. New arm:
`NOTE=basket_frzact_adprop` from released Object PT.


## 2026-08-31: reverse control = freeze LoRA, train L1 only

`--freeze_lora True` (do not combine with `--freeze_action_head`):

- wrap VLA with DDP **first**, then freeze all VLA/LoRA params
  (DDP refuses a module with zero trainable params; 960100 died on that)
- load PT `proprio_projector--150000` and freeze
- load PT `action_head--150000` and **keep trainable**

sbatch: `NOTE=basket_l1only FREEZE_LORA=True FREEZE_AD=False NGPU=4`.
Re-apply after recloning: search `freeze_lora` in
`backbone/openvla-oft/vla-scripts/finetune.py`.

**Result (compact 14):** l1only@1000 videos look like PT (grasp one slot, not
fly-off). L1 weights moved (max_abs≈0.12). adprop@1000 (freeze L1, train LoRA)
flew forward off the table with L1/proprio bit-identical to PT. LoRA on the
56 action-query tokens is the poison; basket L1 loss is not.

Jobs **959655** / **960146** scancelled after the 1000-step videos.
Do not resume old 29k.

## Next (not implemented): freeze last LLM layers, LoRA middle only

Not frzact. Freeze the Llama layers that **write** the 56 action-query hidden
states (`8×7` placeholders → last-layer hiddens → L1). LoRA only earlier
layers (where VL bind is more likely). Optional: keep L1 frozen from PT.


## 2026-08-31: freeze last N LLM layers, LoRA middle only

`--freeze_last_n_llm_layers N` (sbatch `FREEZE_LAST_N=N`). Not frzact.

After wrapping official `target_modules=all-linear` LoRA, freeze every trainable
param whose name matches `language_model.*.layers.{i}.` for
`i >= n_layers-N` (Llama-2 7B: 32 layers, N=4 → freeze 28..31). Those layers
write `hidden_states[-1]` at the 56 action-query positions L1 reads.
LoRA B is zero-init, so frozen last-layer LoRA = identity = PT last layers.

Typical diagnosis arm (clean vs adprop): freeze L1+proprio from PT, LoRA only
on earlier layers + vision:

```
NOTE=basket_frzlast4 FREEZE_AD=True FREEZE_LORA=False FREEZE_LAST_N=4 NGPU=4 \
  MAX_STEPS=8000 SAVE_FREQ=1000 \
  sbatch --job-name=oft-frzlast --gres=gpu:gh200:4 --cpus-per-task=64 --mem=868344M \
    run_basket_roihu.sbatch
```

Do not combine with `--freeze_lora`. Do not resume 29k / adprop / l1only.
Re-apply after recloning: search `freeze_last_n_llm_layers` in
`backbone/openvla-oft/vla-scripts/finetune.py`.


## 2026-09-01 compact 17: last-4 still flies; first-gun 7b wrap failed

`FREEZE_LAST_N=4` on Object PT (jobs 960262 frzact / 960270 oracle, 8000 steps) still
fly-off per user videos. Freezing layers 28–31 is not enough.

From `openvla-7b` there is **no** trained L1 → playbook frzact is impossible.
`--freeze_action_head` without `action_head--*.pt` now freezes the random-init
head (first-gun ablation only). Do not use that as playbook frzact.

First-gun oracle wrap `experiments/38_openvla_oft_official_basket/openvla7b_oft_wrap/`
(safetensors symlinked; small files copied so we do not mutate shared
`hf_cache/.../openvla-7b`, which exp35 still uses). Job **972556 FAILED**: wrap
kept discrete `configuration_prismatic.py` (no `OpenVLAConfig`); OFT only
copied `modeling_prismatic.py`. Next: copy OFT
`backbone/openvla-oft/prismatic/extern/hf/configuration_prismatic.py` into the wrap.
Random-L1 frzact **972557** scancelled. Do not git add the wrap.
