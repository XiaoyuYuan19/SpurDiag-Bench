# OpenVLA-OFT official-recipe basket (Triton annex)

Same 4 playbook steps + 7 metrics as JEPA/UniVLA/MemoryVLA/OpenVLA/pi0.
OFT has an L1 action head → **oracle + frzact**. Vanilla OpenVLA (exp35) had no head.

Host: Triton `xyuan/SpurDiag-Bench` (Roihu is the main copy). Layout: `docs/TRITON_ANNEX.md`.
Git branch: **`triton-oft`**. Slurm account for H200 ellis partition: **`ellis_users`** (not `cs`).

## Arms

| | what |
|---|---|
| **base** | `moojink/openvla-7b-oft-finetuned-libero-object`, zero-shot basket |
| **oracle** | from that PT, official OFT recipe, data = 4× `spurdiag_basket_no_noops` 1.1.0 |
| **frzact** | same recipe, **freeze L1 action head**, train upstream |

Official Object recipe (`LIBERO.md`; Spatial command with `dataset_name` swapped):

- from `openvla/openvla-7b`
- `--use_l1_regression True --use_diffusion False --use_film False`
- `--num_images_in_input 2 --use_proprio True --image_aug True --lora_rank 32`
- `--batch_size 8` × **8 GPU** = eff 64 (paper: 8×A100/H100)
- `--learning_rate 5e-4 --num_steps_before_decay 100000 --max_steps 150005 --save_freq 10000`
- eval: `--center_crop True`, our gate = **10 tasks × 1** (not 50)

Basket FT: **same hyperparams, swap data only**. `save_freq` stay 10000 (disk). Two run-dirs.

## Steps

1. **eval fidelity** — released OFT-object on stock `libero_object` 10×1, vs README (~97% Object; 10×1 will be noisy).
2. **train fidelity** — `openvla-7b` → official OFT on `libero_object_no_noops` 150k, then 10×1 vs step 1.
3. **basket oracle + frzact** — from released OFT-object, data `spurdiag_basket_no_noops` 1.1.0 (1897).
4. **180×6 `_in_box`** + first-frame probes + D on issued actions.

7 metrics: SR, R²_seen, R²_unseen, E_lang, E_pos, D_ref, D_var.
D = 4× train vs eval (2026-08-24). ID smaller-better, hole OOD larger-better. Base not ranked.

## Data (verified on Triton 2026-08-26)

```
datasets/tfds/libero_object_no_noops/          # 2.6G, step 2
datasets/tfds/spurdiag_basket_no_noops/1.1.0   # 13G, 128 shards, 1897 eps = 4×
data/bddl/libero_position_binding_v6/          # 180 eval
data/init_files/                               # 180
```

`register_oxe.sh` already applied (payload from Roihu OpenVLA). OFT official `libero_object` `state_obs_keys` has no middle `None` — compare before basket train, do not silently revert.

Env: `setup_env.sh` **has been run** (x86). Login skipped flash-attn. Pins: numpy 1.26.4, tensorflow-metadata 1.14.0, wandb 0.17.9, mujoco 3.2.3, gym 0.25.2, libero `editable_mode=compat`.

## Status 2026-08-27 compact 3

| step | result |
|---|---|
| 1. released OFT-object 10×1 | **9/10 = 90%** job `19967983`. Fail = bbq sauce. |
| 2. fidelity smoke | MIG `19970199` 8000-step 10×1 = **10/10** (job `19975326`, gpu-debug EGL). Official 8×H200 `19968380` **cancelled** (user: repro verified, free GPUs). |
| 3. basket **oracle** (full FT) | **`19975488` RUNNING** gpu49, 4×71G unique-parent accum=2, from OFT-object PT, data `spurdiag_basket_no_noops`. `runs/basket_oracle/`. Started 2026-08-27T23:28, 8h cap (~07:28). ~2.13 s/step. finetune.py inits a **new** L1 head (does not load 150k). |
| 3. basket **frzact** | **not submitted**. Script `run_basket_frzact_mig71.sbatch`. Loads+freezes `action_head--150000_checkpoint.pt`. Independent `runs/basket_frzact/`. Do **not** scancel oracle. Submit after compact; gpu49 currently held by oracle. |

oxe basket `state_obs_keys` aligned to official OFT LIBERO `["EEF_state","gripper_state"]` (6+2=8). `register_oxe.sh` updated. Backbone `configs.py` is gitignored — do not re-run old register that had a middle `None`.

Do **not** pip. Do **not** use `gpuarm*`. MIG 71G cannot EGL eval (use `gpu-debug` + `MUJOCO_GL=egl` like `run_eval_10x1_mig8000.sbatch`).

Ckpts (local snapshots, do not re-download):

- OFT-object: `hf_cache/hub/models--moojink--openvla-7b-oft-finetuned-libero-object/snapshots/4c89574e1c538b6c102f43f0526d60a9d3650148`
- openvla-7b: `hf_cache/hub/models--openvla--openvla-7b/snapshots/47a0ec7fc4ec123775a391911046cf33cf9ed83f` (B300 job copied OFT `modeling_prismatic.py` into this snapshot — intended by `finetune.py`)

## Scripts

| file | use |
|---|---|
| `setup_env.sh` | x86 env (login OK except flash-attn) |
| `run_eval_10x1.sbatch` | step 1 eval (local snapshot path; no HF offline) |
| `run_fidelity_object.sbatch` | step 2 **8×H200** official |
| `run_fidelity_object_b300.sbatch` | B300 probe; **FAILED**; do not resubmit |
| `run_fidelity_object_mig71.sbatch` | gpu49 unique-parent MIG object probe (cancelled after 10/10) |
| `run_eval_10x1_mig8000.sbatch` | 10×1 of a local `--N_chkpt`; gpu-debug + EGL |
| `run_basket_oracle.sbatch` | official 8×141G basket oracle template (cancelled; wrong partition vs gpu49) |
| `run_basket_oracle_mig71.sbatch` | **running** gpu49 basket oracle |
| `run_basket_frzact_mig71.sbatch` | **next**: gpu49 basket frzact; freeze PT L1 head |
| `FREEZE_ACTION_HEAD.md` | how freeze was added to gitignored `finetune.py` |
| `run_gate1_10x1.sbatch` | leftover combined setup+eval; **do not submit** |

## Compact: next

1. **Do not scancel `19975488`** (basket oracle on gpu49).
2. **Submit frzact:** `sbatch experiments/38_openvla_oft_official_basket/run_basket_frzact_mig71.sbatch` when gpu49 has unique-parent slices (after oracle, or `--dependency=afterany:19975488`). Confirm `grep freeze_action_head backbone/openvla-oft/vla-scripts/finetune.py`.
3. After both have ~1.5–8k steps: 10×1 on stock `libero_object` is **not** the basket metric. Basket eval is 180×6 `_in_box`. Optional smoke: 10-scene basket if a small protocol exists; otherwise wait for 180×6.
4. Roihu pi0 10k still parked.
